from datetime import date

import pytest

from scripts.evaluate_frozen_2026 import load_vintages


def write_vintage(path, vintage, values):
    lines = [f"observation_date,DEXKOUS_{vintage}"]
    lines.extend(f"{day},{value}" for day, value in values.items())
    (path / f"DEXKOUS-{vintage}.csv").write_text("\n".join(lines) + "\n")


def test_keep_first_published_fx_and_exclude_post_holdout_release(tmp_path):
    write_vintage(tmp_path, "20260105", {"2026-01-02": 1300})
    write_vintage(tmp_path, "20260112", {"2026-01-02": 1500, "2026-01-09": 1400})
    write_vintage(tmp_path, "20260119", {"2026-01-16": 1450})

    rows = load_vintages(tmp_path, date(2026, 1, 1), date(2026, 1, 19))

    assert [(row["value"], row["release_id"]) for row in rows] == [
        (1300, "20260105"),
        (1400, "20260112"),
    ]
    assert rows[0]["assumed_usable_at"] == "2026-01-05T21:15:00+00:00"


def test_require_actual_vintages(tmp_path):
    with pytest.raises(ValueError, match="missing ALFRED"):
        load_vintages(tmp_path, date(2026, 1, 1), date(2026, 2, 1))


def test_pretraining_coverage_excludes_original_context_and_requires_all_series(tmp_path):
    import pandas as pd

    from robo_advisor.data.next_open_assets import W2_HISTORICAL_ASSETS
    from scripts.report_frozen_ppo_periods import pretraining_coverage

    for name in (*W2_HISTORICAL_ASSETS, "^KS11", "^GSPC"):
        days = ["2006-02-06", "2006-02-07", "2006-02-08"]
        if name == "DBC":
            days = days[1:]
        (tmp_path / f"{name}.csv").write_text(
            "Date,Close\n" + "\n".join(f"{day},1" for day in days)
        )

    evidence = pretraining_coverage(tmp_path, pd.Timestamp("2006-02-08T06:30:00Z"))
    assert evidence["first_common_source_date"] == "2006-02-07"
    assert evidence["last_pretraining_source_date"] == "2006-02-07"
    assert evidence["available_close_to_close_intervals_upper_bound"] == 0
    assert evidence["status"] == "insufficient_history"
