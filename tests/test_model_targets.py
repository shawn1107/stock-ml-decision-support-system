import numpy as np
import pandas as pd

from pipeline_model_core import add_low_subjective_targets, add_risk_reward_target_score


SAFETY = "target_safety_10d_cs_rank"
RETURN = "target_return_10d_cs_rank"


def test_ten_day_targets_use_future_prices_and_daily_stock_ranks():
    dates = pd.bdate_range("2026-01-05", periods=12)
    stocks = []
    for i in range(30):
        stock = pd.DataFrame({
            "date": dates,
            "symbol": f"stock_{i:02d}",
            "close": [100.0] + [110.0] * 9 + [105.0 + (i * 7) % 30, 100.0],
            "low": [40.0, 105.0 - i] + [105.0] * 9 + [30.0],
            "high": 150.0,
        })
        stocks.append(add_risk_reward_target_score(stock))

    targets = add_low_subjective_targets(pd.concat(stocks, ignore_index=True))
    first_day = targets.loc[targets["date"].eq(dates[0])].sort_values("symbol")
    np.testing.assert_array_equal(first_day["future_min_low_10d"], 105.0 - np.arange(30))
    np.testing.assert_allclose(first_day[SAFETY], np.r_[[26.5 / 29] * 6, np.arange(23, -1, -1) / 29])
    np.testing.assert_allclose(first_day[RETURN], ((np.arange(30) * 7) % 30) / 29)
    assert targets.loc[targets["date"].ge(dates[2]), [SAFETY, RETURN]].isna().all().all()


def test_daily_rank_counts_only_valid_values_for_each_label():
    raw = pd.DataFrame({
        "date": ["2026-01-05"] * 4 + ["2026-01-06"],
        "symbol": ["A", "B", "C", "D", "A"],
        "future_drawdown_10d": [-0.2, 0.1, -0.1, -np.inf, 0.0],
        "future_return_10d": [np.nan, 0.1, 0.1, -0.2, 0.0],
    })

    targets = add_low_subjective_targets(raw)

    np.testing.assert_allclose(targets[SAFETY], [0, 1, 0.5, np.nan, np.nan])
    np.testing.assert_allclose(targets[RETURN], [np.nan, 0.75, 0.75, 0, np.nan])
