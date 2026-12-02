import pytest

from scripts.run_w2_annual_walk_forward import SEEDS, YEARS, jobs, window_bounds, year_start


@pytest.mark.leakage
def test_expanding_and_rolling_share_validation_and_test_boundaries():
    for year in range(2022, 2026):
        rolling = window_bounds(year, "rolling")
        earlier = window_bounds(year, "expanding_2008")
        later = window_bounds(year, "expanding_2018")
        assert rolling[1:] == earlier[1:] == later[1:]
        assert earlier[0] == year_start(2008)
        assert later[0] == year_start(2018)
        assert rolling[0] == year_start(year - 4)
        assert rolling[1] == year_start(year - 1)


def test_replay_plan_has_no_duplicate_jobs_and_respects_earliest_expanding_year():
    all_jobs = list(jobs(YEARS, reward_sweep=True))
    assert len(all_jobs) == len(set(all_jobs))
    assert [job[-1] for job in all_jobs if job[:3] == (2025, "rolling", SEEDS[0])] == [
        "sharpe",
        "return",
        "mdd_penalty",
    ]
    with pytest.raises(ValueError):
        window_bounds(2021, "expanding_2018")
