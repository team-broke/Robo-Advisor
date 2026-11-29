"""Prepared archives preserve research boundaries and never emit learner inputs."""

from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from robo_advisor.features.audit import read_audited_research_archive
from robo_advisor.features.dataset import DatasetInputError, DatasetWindow, TEAM12_ASSETS
from robo_advisor.features.dataset_io import (
    FeatureDatasetIOError,
    read_feature_dataset,
    read_prepared_research_dataset,
)
from robo_advisor.features.ppo_input import convert_ppo_inputs
from robo_advisor.features import research_dataset
from robo_advisor.features.scaling import TrainOnlyStandardScaler
from tests.test_feature_audit import _save, _toy


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    digest, fx_digest = "a" * 64, "b" * 64
    fx = SimpleNamespace(
        metadata={"source": "alfred", "symbol": "DEXKOUS", "unit": "KRW_per_USD"},
        data=pd.DataFrame({"rate": [1200.0]}, index=pd.DatetimeIndex(["2020-01-01"])),
        status="unverified",
    )
    snapshot = SimpleNamespace(
        path=tmp_path / "source",
        manifest={"snapshot_id": "test-only"},
        manifest_sha256=digest,
        datasets={
            **{asset: SimpleNamespace(status="unverified") for asset in TEAM12_ASSETS},
            "FX_ALFRED_DEXKOUS": fx,
        },
    )
    monkeypatch.setattr(research_dataset, "_snapshot", lambda *_: snapshot)

    def prepare(name, *, future_factor=1.0, mutation=None, pin=None):
        frames, lineage, _ = _toy(future_factor=future_factor)
        rows = frames["rows"]
        rows["FX__rate"] = 1200.0
        rows["FX__observation_date"] = pd.Series(
            pd.Timestamp("2020-01-01"), index=rows.index, dtype="datetime64[ns]"
        )
        rows["FX__reference_at"] = rows["evaluation_at"] - pd.Timedelta(hours=4)
        rows["FX__actual_available_at"] = pd.Series(
            pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]"
        )
        rows["FX__assumed_usable_at"] = rows["evaluation_at"]
        lineage.update(
            validation_status="unverified",
            provenance={
                "evidence_sha": {"selected_source_snapshot": digest, "independent_FX": fx_digest},
                "FX": {
                    "dataset_id": "FX_ALFRED_DEXKOUS",
                    "source_file_sha256": fx_digest,
                    "max_observation_age_days": 14,
                    "unit": "KRW_per_USD",
                },
            },
        )
        if mutation == "gaps":
            _add_gaps(frames, lineage)
        elif mutation == "future":
            rows.loc[rows.index[50], "FX__actual_available_at"] = rows["evaluation_at"].iloc[
                50
            ] + pd.Timedelta(seconds=1)
        elif mutation == "price":
            rows.loc[rows.index[50], "FX__rate"] = 1300.0
        elif mutation == "snapshot":
            lineage["provenance"]["evidence_sha"]["selected_source_snapshot"] = "c" * 64
        archive, archive_digest = _save(tmp_path / name, frames, lineage)
        index = rows.index
        window = DatasetWindow(
            "W1", index[0], index[90], index[120], index[-1] + pd.Timedelta(days=1)
        )
        output = research_dataset.prepare_research_dataset(
            archive,
            tmp_path / "derived",
            expected_lineage_sha256=archive_digest if pin is None else pin,
            source_snapshot=snapshot.path,
            expected_manifest_sha256=digest,
            windows=[window],
            dataset_id=name,
        )
        output_digest = sha256((output / "lineage.json").read_bytes()).hexdigest()
        return output, read_prepared_research_dataset(output, expected_lineage_sha256=output_digest)

    return prepare


def test_prepared_artifact_round_trip_and_native_converter_refusal(preparation, tmp_path):
    output, checked = preparation("test-archive")
    frames, lineage = checked["frames"], checked["lineage"]
    assert lineage["training_approved"] is False
    assert lineage["validation"]["status"] == "unverified"
    assert len(frames["features"].columns) == 72
    assert "SPY__macd_histogram" in frames["features"]
    rows = frames["rows"]
    assert rows.index.equals(frames["features"].index)
    assert frames["features"].loc[rows["warmup"]].isna().all().all()
    assert rows["FX__actual_available_at"].isna().all()
    assert rows["evaluation_at"].dt.tz_convert("Asia/Seoul").dt.hour.eq(16).all()
    splits = frames["windows/W1/splits"]
    last = splits.groupby("split").tail(1).index
    assert frames["windows/W1/rewards"].loc[last].isna().all().all()
    assert lineage["windows"]["W1"]["scaler"]["fit_rows"] == 57
    with pytest.raises(FeatureDatasetIOError):
        read_feature_dataset(output)
    with pytest.raises(FeatureDatasetIOError):
        convert_ppo_inputs(output, tmp_path / "native")
    assert not (tmp_path / "native").exists()


@pytest.mark.leakage
def test_validation_and_test_cannot_change_training_scaler(preparation):
    _, base = preparation("base")
    _, changed = preparation("changed", future_factor=1.5)
    assert (
        base["lineage"]["windows"]["W1"]["scaler"] == changed["lineage"]["windows"]["W1"]["scaler"]
    )
    key = "windows/W1/features"
    train = base["frames"]["windows/W1/splits"]["split"].eq("train")
    pd.testing.assert_frame_equal(base["frames"][key].loc[train], changed["frames"][key].loc[train])


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("future", "FX violates observation/publication order"),
        ("price", "FX rate does not match"),
        ("snapshot", "snapshot SHA-256 disagree"),
    ],
)
def test_inconsistent_source_evidence_is_rejected(preparation, tmp_path, mutation, message):
    with pytest.raises(DatasetInputError, match=message):
        preparation("bad", mutation=mutation)
    assert not (tmp_path / "derived").exists()


def test_wrong_external_lineage_pin_is_rejected(preparation, tmp_path):
    with pytest.raises(ValueError, match="lineage SHA-256 mismatch"):
        preparation("bad", pin="0" * 64)
    assert not (tmp_path / "derived").exists()


def _add_gaps(frames, lineage):
    rows = frames["rows"]
    boundaries = (60, 125)
    ends = tuple(end - 1 for end in boundaries) + (len(rows) - 1,)
    for start, end, segment in zip((0,) + boundaries, ends, (10, 30, 90)):
        days = rows.index[start : end + 1]
        rows.loc[days, "segment_id"] = segment
        rows.loc[days, "segment_row"] = range(len(days))
        rows.loc[days[:33], "feature_eligible"] = False
        rows.loc[days[-1], "reward_known"] = False
        if start:
            rows.loc[days[0], "return_start_date"] = rows.index[start - 2]
    active = rows.index[rows["feature_eligible"]]
    frames["features"] = frames["features"].loc[active]
    frames["rewards"] = frames["rewards"].loc[active].where(rows["reward_known"], axis=0)
    key = "windows/wf-1"
    labels = frames[f"{key}/splits"].loc[active]
    scaler = TrainOnlyStandardScaler().fit(frames["features"].loc[labels["split"].eq("train")])
    lineage["windows"][0]["scaler"] = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    frames[f"{key}/splits"] = labels
    frames[f"{key}/features"] = scaler.transform(frames["features"])
    frames[f"{key}/rewards"] = frames["rewards"].where(
        labels["split"].eq(labels["split"].shift(-1)), axis=0
    )


@pytest.mark.leakage
def test_multiple_archive_segments_reset_warmup_rewards_and_mvo_history(preparation):
    _, checked = preparation("with-gaps", mutation="gaps")
    frames = checked["frames"]
    rows = frames["rows"]
    assert rows.groupby("segment_id").size().tolist() == [60, 65, 55]
    assert rows.groupby("segment_id")["warmup"].sum().tolist() == [33, 33, 33]
    assert rows["warmup_position"].iloc[[59, 60, 92, 93, 124, 125, 157, 158]].tolist() == [
        59,
        0,
        32,
        33,
        64,
        0,
        32,
        33,
    ]
    ends = rows.index[[59, 124, 179]]
    assert not rows.loc[ends, "reward_known"].any()
    assert frames["rewards"].loc[ends].isna().all().all()
    assert frames["features"].loc[rows["warmup"]].isna().all().all()
    assert rows["feature_ready"].sum() == 81

    window = checked["lineage"]["windows"]["W1"]
    history = window["mvo_previous_contiguous_rows_at_retained_test_month_starts"]
    assert history == {
        rows.index[120].date().isoformat(): 60,
        rows.index[158].date().isoformat(): 33,
        rows.index[173].date().isoformat(): 48,
    }
    assert window["scaler"]["fit_rows"] == 27


@pytest.mark.parametrize(
    ("field", "message"),
    [("segment_id", "segment boundaries disagree"), ("segment_row", "segment positions disagree")],
)
def test_reframe_itself_rejects_inconsistent_segment_metadata(field, message):
    frames, lineage, _ = _toy()
    _add_gaps(frames, lineage)
    rows = frames["rows"]
    rows.loc[rows.index[125], field] = 99
    with pytest.raises(DatasetInputError, match=message):
        research_dataset._reframe(frames)


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("segment_id", 99, "SEGMENT_BOUNDARY_MISMATCH"),
        ("segment_row", 99, "WARMUP_POSITION_MISMATCH"),
        ("feature_eligible", True, "WARMUP_ROW_EXPOSED"),
        ("reward_known", False, "REWARD_CONTINUITY_MISMATCH"),
    ],
)
def test_archive_reader_blocks_inconsistent_segmentation_before_reframing(
    tmp_path, field, value, code
):
    frames, lineage, _ = _toy()
    lineage["validation_status"] = "unverified"
    frames["rows"].loc[frames["rows"].index[1], field] = value
    root, digest = _save(tmp_path / "inconsistent", frames, lineage)
    with pytest.raises(ValueError, match=code):
        read_audited_research_archive(root, expected_lineage_sha256=digest)
