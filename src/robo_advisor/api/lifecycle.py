"""해시로 고정한 모델·관측·설명·백테스트·리서치 자료의 시작 시 로드."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import re
from pathlib import Path
from threading import Lock
from typing import Protocol
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from robo_advisor.api.cache import ResearchCache, ResearchJobs
from robo_advisor.api.schemas import BacktestResponse
from robo_advisor.api.services import NotFoundError, Services, ShapExplainer
from robo_advisor.config import get_settings
from robo_advisor.schemas.common import AssetWeight, PortfolioWeights
from robo_advisor.schemas.risk import RiskTag

_DIGEST = r"^[a-f0-9]{64}$"


class PreloadSettings(BaseSettings):
    """API_ 환경변수로 지정한다. 설정하지 않은 서비스는 503 상태를 유지한다.

    policy_manifest는 assets/lookback과 write_frame 관측·선택적 risk_tags descriptor,
    research_manifest는 documents.jsonl descriptor를 담는다. 각 파일은 원본 해시를
    검증한 뒤 사용한다. 백테스트는 해시된 metrics.json 또는 #119 summary 형식이다.
    """

    model_config = SettingsConfigDict(
        env_prefix="API_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )
    require_frozen_serving: bool = False
    require_research: bool = False
    research_issuer_routing: bool = False
    checkpoint_path: Path | None = None
    checkpoint_sha256: str | None = Field(default=None, pattern=_DIGEST)
    policy_manifest: Path | None = None
    policy_manifest_sha256: str | None = Field(default=None, pattern=_DIGEST)
    # 파생 결과만 서빙하는 실행: 체크포인트·관측 대신 사전 계산한 결정 표를 읽는다.
    policy_decisions: Path | None = None
    policy_decisions_sha256: str | None = Field(default=None, pattern=_DIGEST)
    shap_dir: Path | None = None
    shap_manifest_sha256: str | None = Field(default=None, pattern=_DIGEST)
    # 파생 결과 서빙: 관측 없이 SHAP 기여도·정책 평균만 담은 묶음(derived_serving --shap).
    shap_derived: Path | None = None
    shap_derived_sha256: str | None = Field(default=None, pattern=_DIGEST)
    backtest_dir: Path | None = None
    backtest_manifest_sha256: str | None = Field(default=None, pattern=_DIGEST)
    backtest_summary_sha256: str | None = Field(default=None, pattern=_DIGEST)
    research_manifest: Path | None = None
    research_manifest_sha256: str | None = Field(default=None, pattern=_DIGEST)
    research_cache_dir: Path | None = None
    research_workers: int = Field(default=2, ge=1, le=32)
    research_max_jobs: int = Field(default=128, ge=1, le=10000)
    research_cache_entries: int = Field(default=128, ge=1, le=10000)
    dashboard_manifest: Path | None = None
    dashboard_manifest_sha256: str | None = Field(default=None, pattern=_DIGEST)
    # 계정 DB. sqlite:///경로 또는 Railway Postgres의 DATABASE_URL.
    database_url: str | None = Field(default=None, repr=False)
    # 대화(POST /chat)용 LLM 게이트웨이. API_ 접두사 없이 연구용과 같은 LLM_* 변수를 읽는다.
    llm_provider: str | None = Field(default=None, validation_alias="LLM_PROVIDER")
    llm_model: str | None = Field(default=None, validation_alias="LLM_MODEL")
    llm_api_key: SecretStr | None = Field(default=None, validation_alias="LLM_API_KEY", repr=False)
    llm_base_url: str | None = Field(default=None, validation_alias="LLM_BASE_URL")


def _manifest(path, expected):
    if path is None or expected is None:
        raise ValueError("artifact path and trusted manifest SHA256 are required")
    path = Path(path).expanduser()
    if any(candidate.is_symlink() for candidate in (path, *path.parents)):
        raise ValueError("artifact cannot traverse symlinks")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("artifact manifest SHA256 mismatch")

    def invalid(_):
        raise ValueError("nonfinite manifest JSON")

    return json.loads(payload, parse_constant=invalid)


def _payload(root, name, descriptor):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe artifact path")
    path = root / relative
    if any(
        candidate.is_symlink() for candidate in (path, *path.parents)
    ) or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("unsafe artifact path")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != descriptor["sha256"]:
        raise ValueError("artifact payload SHA256 mismatch")
    return path, content


def _checkpoint_id(settings):
    if settings.checkpoint_path is None or settings.checkpoint_sha256 is None:
        raise ValueError("checkpoint path and SHA256 are required")
    from robo_advisor.explain.shap_values import model_fingerprint

    if any(
        path.is_symlink() for path in (settings.checkpoint_path, *settings.checkpoint_path.parents)
    ):
        raise ValueError("checkpoint cannot be a symlink")
    digest = model_fingerprint(settings.checkpoint_path)
    if digest != settings.checkpoint_sha256:
        raise ValueError("checkpoint SHA256 mismatch")
    return digest


class PolicyOptimizer:
    """사전 검증된 실제 관측 한 행으로만 추론한다. 상태를 재구성하거나 학습하지 않는다."""

    def __init__(self, wrapper, observations, model_id, risk_tags=()):
        index = observations.index
        if (
            not isinstance(index, pd.DatetimeIndex)
            or index.tz is None
            or index.hasnans
            or not index.is_unique
            or not index.is_monotonic_increasing
        ):
            raise ValueError("policy observations require ordered unique aware timestamps")
        wrapper.layout.as_batch(observations)
        self.wrapper, self.observations = wrapper, observations.copy(deep=True)
        self.model_id, self.risk_tags = model_id, tuple(risk_tags)
        from robo_advisor.api.observability import visible_risk_tags

        for timestamp, row in self.observations.iterrows():
            scores = {
                tag.asset: tag.risk_score for tag in visible_risk_tags(self.risk_tags, timestamp)
            }
            if any(
                not np.isclose(
                    row[f"risk_score__{asset}"], scores.get(asset, 0.0), rtol=1e-6, atol=1e-8
                )
                for asset in wrapper.layout.assets
            ):
                raise ValueError("risk observation does not match source tag traces")
        self._lock = Lock()

    def latest_as_of(self, now):
        stamp = pd.Timestamp(now)
        if stamp.tzinfo is None:
            raise NotFoundError("reference time must be timezone-aware")
        available = self.observations.index[self.observations.index <= stamp]
        if available.empty:
            raise NotFoundError("no preloaded observation at or before requested time")
        return available.max().to_pydatetime()

    def optimize(self, as_of):
        stamp = pd.Timestamp(as_of)
        if stamp.tzinfo is None or stamp not in self.observations.index:
            raise NotFoundError("no preloaded observation at requested timestamp")
        with self._lock:
            weights = self.wrapper.predict_target_weights(self.observations.loc[[stamp]])[0]
        return PortfolioWeights(
            asset_weights=tuple(
                AssetWeight(asset=asset, weight=float(weight))
                for asset, weight in zip(self.wrapper.layout.assets, weights[:-1])
            ),
            cash_weight=float(weights[-1]),
        )


class DecisionTableOptimizer:
    """학습 PC에서 미리 계산한 평가 시각별 비중만 조회한다. 모델·관측을 갖지 않는다."""

    def __init__(self, table, assets, model_id, decision_kind=None):
        index = table.index
        if (
            not isinstance(index, pd.DatetimeIndex)
            or index.tz is None
            or index.hasnans
            or not index.is_unique
            or not index.is_monotonic_increasing
        ):
            raise ValueError("decision table requires ordered unique aware timestamps")
        if list(table.columns) != [*assets, "CASH"]:
            raise ValueError("decision table columns differ from the declared assets")
        self._weights = {
            stamp: PortfolioWeights(
                asset_weights=tuple(
                    AssetWeight(asset=asset, weight=float(row[asset])) for asset in assets
                ),
                cash_weight=float(row["CASH"]),
            )
            for stamp, row in table.iterrows()
        }
        if decision_kind not in (None, "historical_research"):
            raise ValueError("invalid decision table kind")
        self.index, self.model_id = index, model_id
        self.decision_kind = decision_kind

    def latest_as_of(self, now):
        stamp = pd.Timestamp(now)
        if stamp.tzinfo is None:
            raise NotFoundError("reference time must be timezone-aware")
        available = self.index[self.index <= stamp]
        if available.empty:
            raise NotFoundError("no precomputed decision at or before requested time")
        return available.max().to_pydatetime()

    def optimize(self, as_of):
        stamp = pd.Timestamp(as_of)
        if stamp.tzinfo is None or stamp not in self._weights:
            raise NotFoundError("no precomputed decision at requested timestamp")
        return self._weights[stamp]


def _load_decision_table(settings):
    manifest = _manifest(settings.policy_decisions, settings.policy_decisions_sha256)
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "derived_policy_decisions":
        raise ValueError("invalid policy decision manifest")
    root = settings.policy_decisions.expanduser().parent
    _, content = _payload(root, manifest["decisions"]["path"], manifest["decisions"])
    table = pd.read_csv(io.BytesIO(content))
    table.index = pd.DatetimeIndex(pd.to_datetime(table.pop("as_of"), utc=True))
    return DecisionTableOptimizer(
        table, list(manifest["assets"]), manifest["model_id"], manifest.get("decision_kind")
    )


def _load_optimizer(settings):
    if settings.policy_decisions is not None:
        if settings.checkpoint_path is not None or settings.policy_manifest is not None:
            raise ValueError("choose either a decision table or a checkpoint, not both")
        return _load_decision_table(settings)
    from stable_baselines3 import PPO
    from robo_advisor.data.snapshot import read_frame
    from robo_advisor.explain.policy import ObservationLayout, PPOPolicyWrapper

    model_id = _checkpoint_id(settings)
    manifest = _manifest(settings.policy_manifest, settings.policy_manifest_sha256)
    if manifest["model_id"] != model_id:
        raise ValueError("policy observation model_id mismatch")
    root = settings.policy_manifest.expanduser().parent
    descriptor = manifest["observations"]
    path, _ = _payload(root, descriptor["path"], descriptor)
    observations = read_frame(path, descriptor)
    tags = ()
    if "risk_tags" in manifest:
        descriptor = manifest["risk_tags"]
        path, _ = _payload(root, descriptor["path"], descriptor)
        tags = tuple(
            RiskTag.model_validate(row) for row in read_frame(path, descriptor).to_dict("records")
        )
    layout = ObservationLayout(manifest["assets"], manifest["lookback"])
    if any(tag.asset not in layout.assets for tag in tags):
        raise ValueError("risk tag asset is absent from policy layout")
    checkpoint = settings.checkpoint_path.read_bytes()
    if hashlib.sha256(checkpoint).hexdigest() != model_id:
        raise ValueError("checkpoint changed during preload")
    wrapper = PPOPolicyWrapper(PPO.load(io.BytesIO(checkpoint), device="cpu"), layout)
    return PolicyOptimizer(wrapper, observations, model_id, tags)


class DerivedShapExplainer:
    """사전 계산한 기여도만 조회한다. 관측값이 없으므로 응답의 feature value는 null이다."""

    def __init__(self, values, base_values, predictions, feature_groups, model_id, unit):
        self._values, self._base = values, base_values
        self._predictions, self._groups = predictions, list(feature_groups)
        self.model_id = model_id
        self._unit = unit

    def explain(self, asset, as_of):
        if asset not in self._values:
            raise NotFoundError("unknown explained output")
        stamp = pd.Timestamp(as_of)
        if stamp.tzinfo is None:
            raise NotFoundError("timestamp must be timezone-aware")
        stamp = stamp.tz_convert("UTC")
        frame = self._values[asset]
        if stamp not in frame.index:
            raise NotFoundError("no precomputed explanation at requested timestamp")
        contributions = frame.loc[stamp].copy()
        groups = pd.Series(contributions.to_numpy(), index=self._groups)
        return {
            "output": asset,
            "timestamp": stamp.isoformat(),
            "unit": self._unit,
            "base_value": float(self._base.loc[stamp, asset]),
            "prediction": float(self._predictions.loc[stamp, asset]),
            "contributions": contributions,
            "group_contributions": groups.groupby(level=0, sort=False).sum(),
            "observation": None,
        }


def _load_derived_shap(settings):
    manifest = _manifest(settings.shap_derived, settings.shap_derived_sha256)
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "derived_shap_attributions":
        raise ValueError("invalid derived SHAP manifest")
    root = settings.shap_derived.expanduser().parent
    features, groups = manifest["feature_names"], manifest["feature_groups"]
    if len(features) != len(groups):
        raise ValueError("feature groups must align with features")

    def frame(name):
        _, content = _payload(root, name, manifest["files"][name])
        table = pd.read_csv(io.BytesIO(content))
        table.index = pd.DatetimeIndex(pd.to_datetime(table.pop("timestamp"), utc=True))
        if not table.index.is_unique or not table.index.is_monotonic_increasing:
            raise ValueError("derived SHAP rows must be ordered and unique")
        return table

    predictions = frame("predictions.csv")
    outputs = manifest["outputs"]
    unit = manifest.get("unit", "raw_policy_mean_logit")
    if unit not in ("raw_policy_mean_logit", "target_weight"):
        raise ValueError("invalid derived SHAP unit")
    if list(predictions.columns) != outputs:
        raise ValueError("derived SHAP predictions differ from declared outputs")
    if "base_values.csv" in manifest["files"]:
        base = frame("base_values.csv")
        if list(base.columns) != outputs or not base.index.equals(predictions.index):
            raise ValueError("derived SHAP base rows do not align with predictions")
    else:
        base = pd.DataFrame(
            {output: float(manifest["base_values"][output]) for output in outputs},
            index=predictions.index,
        )
    values = {}
    for output in outputs:
        values[output] = frame(f"contributions__{output}.csv")
        if list(values[output].columns) != features or not values[output].index.equals(
            predictions.index
        ):
            raise ValueError("derived SHAP table does not match its manifest")
        total = values[output].sum(axis=1, skipna=False) + base[output]
        if not np.allclose(total, predictions[output], atol=1e-4):
            raise ValueError("derived SHAP values are not additive")
    return DerivedShapExplainer(values, base, predictions, groups, manifest["model_id"], unit)


def _load_explainer(settings):
    if settings.shap_derived is not None:
        if settings.shap_dir is not None:
            raise ValueError("choose either derived SHAP or a full SHAP result, not both")
        return _load_derived_shap(settings)
    from robo_advisor.explain.shap_values import load_shap_result

    if settings.shap_dir is None or settings.shap_manifest_sha256 is None:
        raise ValueError("SHAP directory and manifest SHA256 are required")
    model_id = _checkpoint_id(settings)
    manifest = _manifest(settings.shap_dir / "manifest.json", settings.shap_manifest_sha256)
    for name, descriptor in manifest["files"].items():
        _payload(settings.shap_dir, name, descriptor)
    result = load_shap_result(
        settings.shap_dir, expected_manifest_sha256=settings.shap_manifest_sha256
    )
    if result.metadata["model_id"] != model_id:
        raise ValueError("SHAP model_id mismatch")
    return ShapExplainer(result, model_id)


class BacktestLoader(Protocol):
    def load(self, directory, expected_manifest_sha256, expected_summary_sha256=None):
        """완료된 저장 지표를 검증하고 get(strategy, window) 저장소를 반환한다."""


class DirectoryBacktests:
    def __init__(self, records, model_id=None):
        self.model_id = model_id
        self._records = {}
        for record in records:
            record = BacktestResponse.model_validate(record)
            key = (record.strategy, record.window)
            if key in self._records or record.start >= record.end:
                raise ValueError("ambiguous backtest key or invalid time interval")
            if any(
                value is not None and not np.isfinite(value) for value in record.metrics.values()
            ):
                raise ValueError("backtest metrics must be finite or null")
            self._records[key] = record
        if not self._records:
            raise ValueError("no completed backtest records")

    def get(self, strategy, window):
        try:
            return self._records[(strategy, window)].model_dump()
        except KeyError:
            raise NotFoundError("backtest result not found") from None


class DirectoryBacktestLoader:
    """해시된 metrics.json 또는 #119의 완료된 summary.csv/run_manifest를 읽는다.

    #119 manifest에는 summary 바이트 해시가 없으므로 별도 pin이 필수다.
    seed·dataset·variant 때문에 동일 API 키가 겹치면 집계하거나 임의 선택하지 않는다.
    """

    def load(self, directory, expected_manifest_sha256, expected_summary_sha256=None):
        root = Path(directory).expanduser()
        manifest = _manifest(root / "run_manifest.json", expected_manifest_sha256)
        if "files" in manifest:
            _, content = _payload(root, "metrics.json", manifest["files"]["metrics.json"])
            return DirectoryBacktests(json.loads(content)["records"], manifest.get("model_id"))
        if expected_summary_sha256 is None or manifest["status"] not in {
            "completed",
            "completed_with_failures",
        }:
            raise ValueError("completed retrain manifest and summary SHA256 are required")
        _, content = _payload(root, "summary.csv", {"sha256": expected_summary_sha256})
        rows, records = pd.read_csv(io.BytesIO(content)), []
        jobs = {job["run_id"]: job for job in manifest["jobs"]}
        for row in rows.to_dict("records"):
            job = jobs[row["run_id"]]
            if (
                job["status"] != "completed"
                or job["dataset"] != row["dataset"]
                or job["window"] != row["window"]
            ):
                raise ValueError("summary contains an incomplete or mismatched job")
            window = next(
                item
                for item in manifest["windows"][row["dataset"]]
                if item["window"] == row["window"]
            )
            for strategy in ("ppo", "equal_weight"):
                metrics = {
                    name[len(strategy) + 1 :]: None if pd.isna(value) else value
                    for name, value in row.items()
                    if name.startswith(strategy + "_")
                }
                records.append(
                    {
                        "strategy": strategy,
                        "window": str(row["window"]),
                        "start": window["test_start"],
                        "end": window["test_end"],
                        "metrics": metrics,
                    }
                )
        return DirectoryBacktests(records)


def _load_backtests(settings):
    if settings.backtest_dir is None:
        raise ValueError("backtest directory is required")
    return DirectoryBacktestLoader().load(
        settings.backtest_dir, settings.backtest_manifest_sha256, settings.backtest_summary_sha256
    )


def _serving_model_id(settings):
    """리서치 결과에 붙일 서빙 모델 ID. 가중치가 없는 파생 서빙(#156)은 결정 표의 model_id를 쓴다(#209)."""
    if settings.checkpoint_path is not None:
        return _checkpoint_id(settings)
    if settings.policy_decisions is not None:
        manifest = _manifest(settings.policy_decisions, settings.policy_decisions_sha256)
        if manifest.get("kind") != "derived_policy_decisions":
            raise ValueError("policy decisions manifest has an unexpected kind")
        return manifest["model_id"]
    raise ValueError("research requires a serving checkpoint or derived policy decisions")


def _load_research(settings):
    if settings.research_manifest is None or settings.research_manifest_sha256 is None:
        raise ValueError("research manifest and SHA256 are required")
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from robo_advisor.research.contracts import ResearchOptions
    from robo_advisor.research.graph import run_research
    from robo_advisor.research.ingestion import load_documents
    from robo_advisor.research.issuer_evidence import IssuerEvidence, synthesize_issuer
    from robo_advisor.research.llm import HttpResearchLLM
    from robo_advisor.research.vector_store import ResearchVectorStore

    model_id = _serving_model_id(settings)
    manifest = _manifest(settings.research_manifest, settings.research_manifest_sha256)
    descriptor = manifest["documents"]
    path, _ = _payload(
        settings.research_manifest.expanduser().parent, descriptor["path"], descriptor
    )
    llm_settings = get_settings()
    llm = HttpResearchLLM(llm_settings)
    store = ResearchVectorStore(
        client=chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False)),
        collection_name=f"api-{uuid4().hex}",
    )
    documents = load_documents(path)
    store.index(documents)
    issuer_index = IssuerEvidence(documents)
    tagged_assets = {asset for document in documents for asset in document.related_assets}

    compact_options = ResearchOptions(max_retries=1, n_results=5)

    def run_agent(question, as_of):
        """빠른 compact 경로를 먼저 돌리고, 실패하거나 원문 발췌로만 끝나면 정밀 경로로 한 번 더 돌린다."""
        from robo_advisor.api.cache import report_research_stage

        quick = run_compact(question, as_of)
        if quick.status == "completed" and quick.result_kind == "agent_report":
            return quick
        report_research_stage("refining")
        try:
            careful = run_research(question, as_of, store=store, llm=llm)
        except Exception:
            return quick
        if careful.status == "completed" and careful.result_kind == "agent_report":
            return careful
        return quick if quick.status == "completed" else careful

    def run_compact(question, as_of):
        tickers = re.findall(r"(?<![A-Z0-9_])[A-Z][A-Z0-9_]{1,15}(?![A-Z0-9_])", question.upper())
        matches = tagged_assets.intersection(tickers)
        return run_research(
            question,
            as_of,
            store=store,
            llm=llm,
            options=compact_options,
            compact=True,
            asset=next(iter(matches)) if len(matches) == 1 else None,
            issuer_documents=issuer_index.find(question, as_of),
        )

    def run(question, as_of, *, detailed=False):
        if not settings.research_issuer_routing:
            return run_agent(question, as_of)
        return synthesize_issuer(
            question,
            as_of,
            index=issuer_index,
            llm=llm,
            fallback=run_agent,
            detailed=detailed,
            secrets=(llm_settings.llm_api_key.get_secret_value(),),
        )

    cache = ResearchCache(
        settings.research_cache_dir,
        max_entries=settings.research_cache_entries,
        secrets=(llm_settings.llm_api_key.get_secret_value(),),
    )
    routing = settings.research_issuer_routing
    artifact_version = hashlib.sha256(
        f"{settings.research_manifest_sha256}:compact-v3-retry:issuer-{routing}".encode()
    ).hexdigest()
    return ResearchJobs(
        run,
        cache,
        model_id=model_id,
        artifact_version=artifact_version,
        detailed_runner=lambda question, as_of: run(question, as_of, detailed=True),
        max_workers=settings.research_workers,
        max_jobs=settings.research_max_jobs,
        documents=documents,
    )


# 서비스별 필수 설정. 모두 비어 있으면 로드를 시도하지 않고 not_configured로 보고한다.
_REQUIRED_SETTINGS = {
    "optimizer": ("checkpoint_path", "policy_manifest", "policy_decisions"),
    "explainer": ("shap_dir", "shap_derived"),
    "research": ("research_manifest",),
    "backtests": ("backtest_dir",),
    "dashboard": ("dashboard_manifest",),
    "accounts": ("database_url",),
    "chat": ("llm_api_key",),
}


def _unconfigured(settings, name):
    return all(getattr(settings, field) is None for field in _REQUIRED_SETTINGS[name])


@dataclass(frozen=True)
class Preloaded:
    services: Services
    reasons: dict[str, str]
    require_frozen_serving: bool = False
    require_research: bool = False


def preload_services(settings=None, *, loaders=None):
    """각 서비스를 독립적으로 로드한다. 경로·원문 예외·비밀값은 health에 노출하지 않는다."""
    try:
        settings = settings or PreloadSettings()
    except ValueError:
        return Preloaded(
            Services(),
            {name: "invalid_preload_configuration" for name in Services().loaded()},
            require_frozen_serving=True,
        )
    defaults = {
        "optimizer": _load_optimizer,
        "explainer": _load_explainer,
        "research": _load_research,
        "backtests": _load_backtests,
        "dashboard": _load_dashboard,
        "accounts": _load_accounts,
        "chat": _load_chat,
    }
    if loaders:
        if not set(loaders).issubset(defaults):
            raise ValueError("unknown service loader")
        defaults.update(loaders)
    injected = set(loaders or ())
    services, reasons = {}, {}
    for name, loader in defaults.items():
        if name not in injected and _unconfigured(settings, name):
            services[name], reasons[name] = None, "not_configured"
            continue
        try:
            services[name] = loader(settings)
            if services[name] is None:
                reasons[name] = "not_configured"
        except Exception as error:
            services[name] = None
            reasons[name] = f"load_failed:{type(error).__name__}"
    return Preloaded(
        Services(**services), reasons, settings.require_frozen_serving, settings.require_research
    )


def make_lifespan(injected=None, *, settings=None, loaders=None):
    @asynccontextmanager
    async def lifespan(app):
        if injected is None:
            loaded = preload_services(settings, loaders=loaders)
            app.state.services, app.state.service_reasons = loaded.services, loaded.reasons
            app.state.require_frozen_serving = loaded.require_frozen_serving
            app.state.require_research = loaded.require_research
        try:
            yield
        finally:
            if injected is None:
                owned_services = app.state.services
                for owned in (
                    owned_services.research,
                    owned_services.accounts,
                    owned_services.chat,
                ):
                    if owned is not None and hasattr(owned, "close"):
                        owned.close()

    return lifespan


def _load_dashboard(settings):
    from robo_advisor.api.dashboard_artifacts import DashboardArtifacts

    return DashboardArtifacts.load(settings.dashboard_manifest, settings.dashboard_manifest_sha256)


def _load_accounts(settings):
    from robo_advisor.api.accounts import AccountStore

    return AccountStore(settings.database_url)


def _load_chat(settings):
    from robo_advisor.api.chat import AdvisorChat

    return AdvisorChat(settings)
