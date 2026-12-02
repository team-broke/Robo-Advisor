"""공개 원천에서 next-open 연구 입력(체결 테이프·달력·계보·원천 감사·평가 정책·학습 설정·recipe)을 만든다(#187).

원천 파일은 저장소 밖 로컬 폴더(권한 700)에만 두고 재배포하지 않는다. 이 스크립트는 원천을 읽어
`convert_next_open`이 받는 변환 명세 묶음을 윈도우별로 쓴다. 규칙은 기존 W2 테이프에서 확인한 것과 같다.

원천(``--raw``)
- ``<자산>.csv``: Yahoo 일별 OHLCV(``auto_adjust=False``). 미국 ETF 10종과 KTB10Y(148070.KS)의 원가격
- ``KODEX_200TR_naver.csv``, ``KTB10Y_naver.csv``: 네이버 금융 일봉. KODEX 200TR은 그대로 쓰고,
  KTB10Y는 Yahoo에 없거나 OHLC가 맞지 않는 날만 분배금 조정을 되돌려(같은 분배 구간의 Yahoo/네이버 비율
  중앙값, 5원 호가 단위 반올림) 채운다.
- ``DEXKOUS.csv``: FRED H.10 원/달러(정오 뉴욕 기준). 발표일은 다음 주 월요일(연방 공휴일이면 다음 날) 16:15 뉴욕.

규칙
- KRX 세션: 09:00–15:30 서울. 연초 첫 거래일은 10:00 개장, 수능일은 10:00–16:30.
- 미국 세션: 09:30–16:00 뉴욕. 추수감사절 다음 날·12월 24일·7월 3일은 13:00 마감.
- 시가 표시는 개장 +15분, 종가 사용 가능 시각은 KRX +30분·미국 +120분(모두 가정).
- 결정 시각: KRX 세션 날짜 중 같은 날짜에 미국 세션이 있는 날의 15:30 서울(수능일 포함).
  테이프 첫 세션은 문맥으로만 쓴다.
- 기존 W2 테이프와 겹치는 기간은 ``--verify``로 항목별 일치 수를 센다(가격은 상대오차 1e-12 이내도 따로).

    python scripts/build_next_open_tape.py --raw ~/w2long-inputs/raw \\
        --output ~/w2long-inputs/build \\
        --approval-ref https://github.com/team-broke/Robo-Advisor/issues/187 \\
        --w2-training-config ~/w2-inputs/source/training-config.json \\
        --verify ~/w2-inputs/source/execution-tape.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from robo_advisor.data.research_source_use import DERIVED_SERVING_POLICY, POLICY_SCOPES
from robo_advisor.features.dataset import TEAM12_ASSETS
from robo_advisor.ops.ppo_preflight import json_bytes, sha256
from robo_advisor.rl.market_execution import ENVIRONMENT_VERSION

SEOUL, NEW_YORK, UTC = ZoneInfo("Asia/Seoul"), ZoneInfo("America/New_York"), ZoneInfo("UTC")
DOMESTIC = ("KODEX_200TR", "KTB10Y")
YAHOO = {
    **{asset: asset for asset in TEAM12_ASSETS if asset not in DOMESTIC},
    "KODEX_200TR": "278530.KS",
    "KTB10Y": "148070.KS",
}
NAVER = {"KODEX_200TR": "278530", "KTB10Y": "148070"}
KRX_ETF_TICK = 5  # 원. KTB10Y 가격대의 ETF 호가 단위
SEGMENT_JUMP = 0.002  # Yahoo/네이버 비율이 이만큼 바뀌면 새 분배 구간으로 본다
# 대학수학능력시험일(KRX 10:00 개장·16:30 마감). 2017년은 지진으로 11-23로 연기됐다.
CSAT = {
    date(2017, 11, 23),
    date(2018, 11, 15),
    date(2019, 11, 14),
    date(2020, 12, 3),
    date(2021, 11, 18),
    date(2022, 11, 17),
    date(2023, 11, 16),
    date(2024, 11, 14),
    date(2025, 11, 13),
}
ASSUMPTIONS = {
    "asset_closes": "KRX scheduled close +30 min; US scheduled close +120 min",
    "asset_open_marks": "scheduled open +15 min for marking; fill is the historical regular open",
    "fx": "16:15 America/New_York on matching release dates; next midnight ET on conflicting dates",
    "price_basis": (
        "Provider history reports split-adjusted Close; preserved Open and Close are from the same "
        "OHLCV feed. Exclude cash distributions. Match KRX raw prices in the locally corroborated "
        "basis with no reported domestic splits. Historical vintages remain unverified."
    ),
}
LIMITATIONS = [
    "Noncommercial academic research service only; ETF source-use permissions not confirmed.",
    "Do not redistribute price/tape artifacts, training inputs or model weights. Only derived "
    "outputs (target weights, aggregate metrics, return curves, SHAP attributions, risk tag "
    "summaries) may be served publicly.",
    "Historical open/close release clocks, FX release time, and reference calendar are assumed.",
    "Price-only research scenario, excludes cash distributions; historical vintages unverified.",
    "KTB10Y rows missing or OHLC-invalid in Yahoo are reconstructed from Naver by undoing its "
    "distribution adjustment within the same distribution segment.",
]
# 윈도우: 시작을 2018-02-01에 고정한 확장형(#187). 끝은 배타적이다.
WINDOWS = {
    # 하락장(2022)을 Test로 두어 ANOVA 검정 3의 하락 국면 표본을 확보한다(#215). 학습은 약 3년이다.
    "W0": ("2018-02-01", "2021-01-01", "2022-01-01", "2023-01-01"),
    "W1": ("2018-02-01", "2023-01-01", "2024-01-01", "2025-01-01"),
    "W2": ("2018-02-01", "2024-01-01", "2025-01-01", "2026-01-01"),
}


def _iso(stamp: datetime) -> str:
    return stamp.astimezone(UTC).isoformat()


def _at(day: date, clock: time, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, clock, tzinfo=zone)


def _csv(path: Path) -> pd.DataFrame:
    # 기본 실수 파서는 플랫폼마다 마지막 비트가 달라 테이프 해시가 바뀐다.
    frame = pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip")
    frame.index = pd.Index([stamp.date() for stamp in frame.index])
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def _ohlc_valid(row) -> bool:
    low, high = row["Low"], row["High"]
    return all(pd.notna(row[c]) for c in ("Open", "High", "Low", "Close")) and (
        low <= row["Open"] <= high and low <= row["Close"] <= high
    )


def ktb10y_prices(yahoo: pd.DataFrame, naver: pd.DataFrame, sessions: list[date]):
    """Yahoo 원가격을 쓰고, 없거나 OHLC가 맞지 않는 날만 네이버 값을 원가격으로 되돌려 채운다."""
    both = yahoo.index.intersection(naver.index)
    valid = [d for d in both if _ohlc_valid(yahoo.loc[d])]
    factor = yahoo.loc[valid, "Close"] / naver.loc[valid, "Close"]
    # 분배락일마다 비율이 0.2% 넘게 바뀐다. 같은 구간 안의 차이는 양쪽 반올림 오차뿐이라 중앙값을 쓴다.
    segment = (factor.diff().abs() > SEGMENT_JUMP).cumsum()
    ratio = factor.groupby(segment).median()
    rows, rebuilt = {}, []
    for day in sessions:
        if day in yahoo.index and _ohlc_valid(yahoo.loc[day]):
            rows[day] = (float(yahoo.at[day, "Open"]), float(yahoo.at[day, "Close"]))
            continue
        if day not in naver.index:
            raise ValueError(f"KTB10Y has no source row on {day}")
        before = segment[segment.index < day]
        after = segment[segment.index > day]
        if before.empty or after.empty or before.iloc[-1] != after.iloc[0]:
            raise ValueError(f"KTB10Y distribution segment is ambiguous on {day}")
        scale = ratio[before.iloc[-1]]
        rows[day] = tuple(
            float(round(naver.at[day, c] * scale / KRX_ETF_TICK) * KRX_ETF_TICK)
            for c in ("Open", "Close")
        )
        rebuilt.append(day.isoformat())
    return rows, rebuilt


def us_sessions(days) -> list[tuple[date, datetime, datetime]]:
    out = []
    for day in days:
        early = (day.month, day.day) in {(12, 24), (7, 3)} or _after_thanksgiving(day)
        close = time(13, 0) if early else time(16, 0)
        out.append((day, _at(day, time(9, 30), NEW_YORK), _at(day, close, NEW_YORK)))
    return out


def _after_thanksgiving(day: date) -> bool:
    if day.month != 11 or day.weekday() != 4:
        return False
    thursday = day - timedelta(days=1)
    return 22 <= thursday.day <= 28


def krx_sessions(days) -> list[tuple[date, datetime, datetime]]:
    out, previous = [], None
    for day in days:
        # 테이프가 연중에 시작하면 그 첫 세션은 연초 첫 거래일이 아니다.
        first_of_year = previous.year != day.year if previous else day.month == 1 and day.day <= 4
        previous = day
        opening = time(10, 0) if first_of_year or day in CSAT else time(9, 0)
        closing = time(16, 30) if day in CSAT else time(15, 30)
        out.append((day, _at(day, opening, SEOUL), _at(day, closing, SEOUL)))
    return out


def decisions(krx, us_days) -> list[datetime]:
    """15:30 서울. 수능일처럼 늦게 끝나는 날도 결정 시각은 같다. 테이프 첫 세션은 문맥으로만 쓴다."""
    us_days = set(us_days)
    return [_at(day, time(15, 30), SEOUL) for day, _, _ in krx[1:] if day in us_days]


def fx_rows(dexkous: pd.Series) -> list[dict]:
    holidays = {
        stamp.date()
        for stamp in USFederalHolidayCalendar().holidays(
            str(dexkous.index.min()), str(dexkous.index.max() + timedelta(days=14))
        )
    }
    rows = []
    for day, value in dexkous.items():
        release = day + timedelta(days=7 - day.weekday())
        while release in holidays:
            release += timedelta(days=1)
        rows.append(
            {
                "assumed_usable_at": _iso(_at(release, time(16, 15), NEW_YORK)),
                "available_at": None,
                "reference_at": _iso(_at(day, time(12, 0), NEW_YORK)),
                "release_id": release.strftime("%Y%m%d"),
                "value": float(value),
            }
        )
    return rows


def _quote_block(rows):
    return {"price_basis": "split_adjusted_price_only", "timing_status": "assumed", "rows": rows}


def build_tape(raw: Path, start: date, end: date):
    yahoo = {asset: _csv(raw / f"{asset}.csv") for asset in TEAM12_ASSETS}
    naver = {asset: _csv(raw / f"{asset}_naver.csv") for asset in DOMESTIC}
    krx_days = [d for d in naver["KODEX_200TR"].index if start <= d < end]
    us_days = [d for d in yahoo["SPY"].index if start <= d < end]
    krx, us = krx_sessions(krx_days), us_sessions(us_days)
    ktb, rebuilt = ktb10y_prices(yahoo["KTB10Y"], naver["KTB10Y"], krx_days)
    assets = {}
    for asset in TEAM12_ASSETS:
        domestic = asset in DOMESTIC
        sessions = krx if domestic else us
        frame = naver[asset] if asset == "KODEX_200TR" else yahoo[asset]
        if asset == "KTB10Y":
            prices = ktb
        else:
            prices = {
                day: (float(frame.at[day, "Open"]), float(frame.at[day, "Close"]))
                for day in frame.index
            }
        assets[asset] = quote_asset(asset, prices, sessions, domestic=domestic)
    return assemble_tape(assets, krx, us, raw / "DEXKOUS.csv", start, end), rebuilt


def quote_asset(asset, prices, sessions, *, domestic):
    close_delay = timedelta(minutes=30 if domestic else 120)
    opens, closes = [], []
    for day, opening, closing in sessions:
        if day not in prices:
            raise ValueError(f"{asset} has no source row on {day}")
        open_value, close_value = prices[day]
        opens.append(
            {
                "assumed_usable_at": _iso(opening + timedelta(minutes=15)),
                "reference_at": _iso(opening),
                "value": open_value,
            }
        )
        closes.append(
            {
                "assumed_usable_at": _iso(closing + close_delay),
                "reference_at": _iso(closing),
                "value": close_value,
            }
        )
    return {
        "currency": "KRW" if domestic else "USD",
        "market": "KRX" if domestic else "US",
        "opens": _quote_block(opens),
        "closes": _quote_block(closes),
    }


def assemble_tape(assets, krx, us, fx_path, start, end):
    fx = pd.read_csv(fx_path, float_precision="round_trip")
    fx.columns = ["date", "value"]
    fx["value"] = pd.to_numeric(fx["value"], errors="coerce")
    fx = fx.dropna()
    dexkous = pd.Series(
        fx["value"].to_numpy(), index=[d.date() for d in pd.to_datetime(fx["date"])]
    )
    dexkous = dexkous[(dexkous.index >= start - timedelta(days=60)) & (dexkous.index < end)]
    first_marks = max(krx[0][2] + timedelta(minutes=30), us[0][2] + timedelta(minutes=120))
    common_decisions = decisions(krx, [day for day, _, _ in us])
    return {
        "asset_order": list(assets),
        "assets": assets,
        "decisions": [_iso(at) for at in common_decisions if at >= first_marks],
        "fx": {"rows": fx_rows(dexkous), "timing_status": "assumed"},
        "fx_direction": "KRW_per_USD",
        "fx_max_age_days": 14,
        "sessions": {
            "KRX": [{"close_at": _iso(c), "open_at": _iso(o)} for _, o, c in krx],
            "US": [{"close_at": _iso(c), "open_at": _iso(o)} for _, o, c in us],
        },
        "version": ENVIRONMENT_VERSION,
    }


def _near(ours: dict, theirs: dict) -> bool:
    if ours.keys() != theirs.keys():
        return False
    for key, value in ours.items():
        other = theirs[key]
        if isinstance(value, float) and isinstance(other, float):
            if abs(value - other) > 1e-12 * max(abs(value), abs(other)):
                return False
        elif value != other:
            return False
    return True


def verify(tape: dict, reference: dict) -> dict:
    """겹치는 기간에서 기존 테이프와 값이 같은지 항목별로 센다."""

    def overlap(ours, theirs, key):
        theirs = {row[key]: row for row in theirs}
        start, end = min(theirs), max(theirs)
        mine = {row[key]: row for row in ours if start <= row[key] <= end}
        same = sum(1 for k, row in mine.items() if theirs.get(k) == row)
        # 가격은 저장 경로에 따라 마지막 비트가 다를 수 있어 상대오차 1e-12 이내도 따로 센다.
        close = sum(1 for k, row in mine.items() if k in theirs and _near(row, theirs[k]))
        return {
            "reference": len(theirs),
            "built_in_range": len(mine),
            "identical": same,
            "within_1e-12": close,
        }

    report = {
        "sessions": {
            m: overlap(tape["sessions"][m], reference["sessions"][m], "open_at")
            for m in ("KRX", "US")
        },
        "fx": overlap(tape["fx"]["rows"], reference["fx"]["rows"], "reference_at"),
    }
    ref_decisions = set(reference["decisions"])
    start, end = min(ref_decisions), max(ref_decisions)
    mine = {d for d in tape["decisions"] if start <= d <= end}
    report["decisions"] = {
        "reference": len(ref_decisions),
        "built_in_range": len(mine),
        "identical": len(mine & ref_decisions),
    }
    report["assets"] = {
        asset: {
            side: overlap(
                tape["assets"][asset][side]["rows"],
                reference["assets"][asset][side]["rows"],
                "reference_at",
            )
            for side in ("opens", "closes")
        }
        for asset in tape["asset_order"]
        if asset in reference["assets"]
    }
    return report


def _write(directory: Path, name: str, content: bytes) -> dict:
    (directory / name).write_bytes(content)
    return {"path": name, "sha256": sha256(content)}


@dataclass(frozen=True)
class WindowRecipe:
    directory: str
    window_id: str
    bounds: tuple[str, str, str, str]
    dataset_id: str
    calendar_source: str
    policy_version: str
    source_policy: str
    assumptions: dict
    limitations: list[str]


def write_window(output, window, tape_bytes, tape, lineage_bytes, sources, approval_ref, w2_config):
    recipe = WindowRecipe(
        directory=window,
        window_id=window,
        bounds=WINDOWS[window],
        dataset_id=f"team12-w{window[-1]}-2018-h10-next-open-price-only-v1",
        calendar_source=(
            "Built from KRX sessions closing 15:30 Asia/Seoul on US trading days (#187)"
        ),
        policy_version=f"w{window[-1]}-2018-h10-1530-next-open-price-only-v1",
        source_policy=DERIVED_SERVING_POLICY,
        assumptions=ASSUMPTIONS,
        limitations=LIMITATIONS,
    )
    return write_window_recipe(
        output, recipe, tape_bytes, tape, lineage_bytes, sources, approval_ref, w2_config
    )


def write_window_recipe(
    output, window, tape_bytes, tape, lineage_bytes, sources, approval_ref, w2_config
):
    train_start, validation_start, test_start, end = (
        pd.Timestamp(f"{day}T00:00:00+09:00") for day in window.bounds
    )
    directory = output / window.directory
    directory.mkdir(parents=True, exist_ok=False)
    decisions_ = pd.DatetimeIndex([pd.Timestamp(d) for d in tape["decisions"]])
    in_range = decisions_[(decisions_ >= train_start) & (decisions_ < end)]
    calendar = {
        "schema_version": 1,
        "source": window.calendar_source,
        "status": "unverified",
        "start": train_start.isoformat(),
        "end": end.isoformat(),
        "evaluation_at": [_iso(d.to_pydatetime()) for d in in_range],
    }
    calendar_ref = _write(directory, "calendar.json", json_bytes(calendar))
    files = {
        "lineage": _write(directory, "lineage.json", lineage_bytes),
        "execution_tape": _write(directory, "execution-tape.json", tape_bytes),
        "calendar": calendar_ref,
    }
    audit = {
        "source_lineage_sha256": sha256(lineage_bytes),
        "status": "unverified",
        "training_approved": False,
        "source_use": {
            "policy": window.source_policy,
            **POLICY_SCOPES[window.source_policy],
            "status": "unverified",
            "sources": sources,
        },
    }
    files["source_audit"] = _write(directory, "audit.json", json_bytes(audit))
    assumed = sorted(
        [f"{a}.{side}" for a in tape["asset_order"] for side in ("close", "open")] + ["FX"]
    )
    policy = {
        "schema_version": 1,
        "version": window.policy_version,
        "status": "approved",
        "approval_ref": approval_ref,
        "execution_model": ENVIRONMENT_VERSION,
        "calendar_sha256": calendar_ref["sha256"],
        "fx_max_age_days": 14,
        "assumed_sources": assumed,
        "assumptions": window.assumptions,
        "limitations": window.limitations,
    }
    files["evaluation_policy"] = _write(directory, "evaluation-policy.json", json_bytes(policy))
    last_validation = in_range[in_range < test_start][-1]
    config = json.loads(json.dumps(w2_config))
    config["data"] = {
        "dataset_dir": "native",
        "train_start": train_start.isoformat(),
        "train_end": last_validation.tz_convert("Asia/Seoul").isoformat(),
    }
    config["validation"]["start"] = validation_start.isoformat()
    files["training_config"] = _write(directory, "training-config.json", json_bytes(config))
    periods = [
        {"name": "train", "start": train_start.isoformat(), "end": validation_start.isoformat()},
        {
            "name": "validation",
            "start": validation_start.isoformat(),
            "end": test_start.isoformat(),
        },
        {"name": "test", "start": test_start.isoformat(), "end": end.isoformat()},
    ]
    recipe = {
        "dataset_id": window.dataset_id,
        "window_id": window.window_id,
        "periods": periods,
        **files,
    }
    _write(directory, "recipe.json", json_bytes(recipe))
    return directory / "recipe.json"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approval-ref", required=True)
    parser.add_argument("--w2-training-config", type=Path, required=True)
    parser.add_argument("--verify", type=Path, help="겹치는 기간을 대조할 기존 W2 체결 테이프")
    parser.add_argument("--start", default="2017-11-21")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument(
        "--windows", nargs="+", choices=list(WINDOWS), default=list(WINDOWS), help="만들 창"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    tape, rebuilt = build_tape(
        args.raw, date.fromisoformat(args.start), date.fromisoformat(args.end)
    )
    report = verify(tape, json.loads(args.verify.read_bytes())) if args.verify else None
    raw_files = {p.name: p for p in sorted(args.raw.glob("*.csv"))}
    sources = {}
    for asset in TEAM12_ASSETS:
        name = f"{asset}_naver.csv" if asset == "KODEX_200TR" else f"{asset}.csv"
        ref = (
            f"https://fchart.stock.naver.com/sise.nhn?symbol={NAVER[asset]}"
            if asset == "KODEX_200TR"
            else f"https://finance.yahoo.com/quote/{YAHOO[asset]}/history"
        )
        sources[asset] = {
            "acquisition_sha256": hashlib.sha256(raw_files[name].read_bytes()).hexdigest(),
            "source_ref": ref,
            "status": "unverified",
        }
    sources["FX"] = {
        "acquisition_sha256": hashlib.sha256(raw_files["DEXKOUS.csv"].read_bytes()).hexdigest(),
        "source_ref": "https://fred.stlouisfed.org/series/DEXKOUS",
        "status": "unverified",
    }
    builder = Path(__file__).read_bytes()
    lineage = {
        "asset_order": list(TEAM12_ASSETS),
        "dataset_kind": "experimental_real",
        "training_approved": False,
        "builder": "scripts/build_next_open_tape.py",
        "builder_sha256": hashlib.sha256(builder).hexdigest(),
        "first_warmup_at": tape["decisions"][0],
        "assumptions": ASSUMPTIONS,
        "limitations": LIMITATIONS,
        "source_files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in raw_files.items()
        },
        "ktb10y_reconstructed_dates": rebuilt,
        "verification_against_w2": report,
    }
    args.output.mkdir(parents=True)
    tape_bytes = json_bytes(tape)
    lineage_bytes = json_bytes(lineage)
    w2_config = json.loads(args.w2_training_config.read_bytes())
    recipes = {
        window: str(
            write_window(
                args.output,
                window,
                tape_bytes,
                tape,
                lineage_bytes,
                sources,
                args.approval_ref,
                w2_config,
            )
        )
        for window in args.windows
    }
    print(
        json.dumps(
            {"recipes": recipes, "ktb10y_reconstructed": len(rebuilt), "verification": report},
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
