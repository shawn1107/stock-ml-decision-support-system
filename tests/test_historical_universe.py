import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from pipeline_model_core import add_risk_reward_target_score, build_walk_forward_splits_by_date
from pipeline_backtest_engine import select_rolling_train_indices
from pipeline_historical_universe import (
    append_unscored_execution_rows,
    build_daily_top_n_membership,
    build_monthly_top_n_membership,
    build_quarterly_top_n_membership,
    load_shared_market_index,
    schedule_oos_signals_for_next_open,
    set_shared_snapshot_cache_dir,
)


class DailyUniverseTests(unittest.TestCase):
    def test_extended_training_history_keeps_requested_first_oos_date(self):
        dates = pd.date_range("2022-06-01", "2025-10-31", freq="B")
        model_df = pd.DataFrame({"date": dates, "symbol": "A"})
        oos_start = pd.Timestamp("2024-09-25")
        initial_train_dates = int((dates < oos_start).sum())

        splits = build_walk_forward_splits_by_date(
            model_df=model_df,
            n_splits=12,
            min_train_dates=initial_train_dates,
            purge_dates=10,
        )

        first_train = pd.to_datetime(model_df.iloc[splits[0][0]]["date"])
        first_test = pd.to_datetime(model_df.iloc[splits[0][1]]["date"])
        self.assertEqual(first_test.min(), oos_start)
        self.assertLess(first_train.max(), oos_start)
        self.assertGreaterEqual(first_train.nunique(), initial_train_dates - 10)

    def test_rolling_window_trims_only_pre_purged_training_rows(self):
        dates = pd.Series(pd.date_range("2023-01-02", periods=600, freq="B"))
        train_idx = pd.Series(range(0, 500)).to_numpy()
        test_dates = dates.iloc[500:520]

        result = select_rolling_train_indices(
            train_idx=train_idx,
            model_dates=dates,
            test_dates=test_dates,
            rolling_train_months=12,
        )

        cutoff = test_dates.min() - pd.DateOffset(months=12)
        self.assertGreater(len(result), 0)
        self.assertTrue((dates.iloc[result] >= cutoff).all())
        self.assertEqual(int(result[-1]), 499)
    @patch("pipeline_historical_universe.fetch_twse_daily_snapshot")
    @patch("pipeline_historical_universe.snapshot_cache_available", return_value=True)
    def test_daily_membership_uses_each_date_rank(self, _, snapshot_mock):
        snapshot_mock.side_effect = [
            pd.DataFrame({
                "symbol": ["2330", "2317", "2454"],
                "stock_name": ["A", "B", "C"],
                "turnover": [100.0, 300.0, 200.0],
                "volume": [10.0, 30.0, 20.0],
            }),
            pd.DataFrame({
                "symbol": ["2330", "2317", "2454"],
                "stock_name": ["A", "B", "C"],
                "turnover": [400.0, 100.0, 200.0],
                "volume": [40.0, 10.0, 20.0],
            }),
        ]

        result = build_daily_top_n_membership(
            pd.to_datetime(["2024-01-02", "2024-01-03"]),
            top_n=2,
            sleep_sec=0,
        )

        by_day = result.groupby("date")["symbol"].apply(list).to_dict()
        self.assertEqual(by_day[pd.Timestamp("2024-01-02")], ["2317", "2454"])
        self.assertEqual(by_day[pd.Timestamp("2024-01-03")], ["2330", "2454"])
        self.assertTrue(result["historical_universe_eligible"].all())

    @patch("pipeline_historical_universe.fetch_twse_daily_snapshot")
    @patch("pipeline_historical_universe.snapshot_cache_available", return_value=True)
    def test_monthly_membership_holds_previous_month_end_selection(self, _, snapshot_mock):
        dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-05"])

        def snapshot(a, b, c):
            return pd.DataFrame({"symbol": ["A", "B", "C"], "stock_name": ["A", "B", "C"], "turnover": [a, b, c], "volume": [a, b, c]})

        snapshot_mock.side_effect = [
            snapshot(100.0, 90.0, 80.0), snapshot(100.0, 90.0, 80.0),
            snapshot(10.0, 120.0, 110.0), snapshot(10.0, 120.0, 110.0), snapshot(10.0, 120.0, 110.0),
        ]
        result = build_monthly_top_n_membership(dates, top_n=2, rank_metric="volume", lookback_days=2, sleep_sec=0)
        by_day = result.groupby("date")["symbol"].apply(list).to_dict()
        self.assertEqual(by_day[pd.Timestamp("2024-02-01")], ["A", "B"])
        self.assertEqual(by_day[pd.Timestamp("2024-02-05")], ["B", "C"])

    @patch("pipeline_historical_universe.fetch_twse_daily_snapshot")
    @patch("pipeline_historical_universe.snapshot_cache_available", return_value=True)
    def test_monthly_membership_skips_initial_partial_month(self, _, snapshot_mock):
        dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02", "2024-02-05"])
        snapshot_mock.return_value = pd.DataFrame({
            "symbol": ["A", "B"], "stock_name": ["A", "B"],
            "turnover": [100.0, 90.0], "volume": [100.0, 90.0],
        })
        result = build_monthly_top_n_membership(
            dates, top_n=2, rank_metric="volume", lookback_days=3, sleep_sec=0
        )
        self.assertNotIn(pd.Timestamp("2024-01-31"), set(result["date"]))
        self.assertEqual(set(result["date"]), {pd.Timestamp("2024-02-05")})

    @patch("pipeline_historical_universe.fetch_twse_daily_snapshot")
    @patch("pipeline_historical_universe.snapshot_cache_available", return_value=True)
    def test_monthly_replay_keeps_prior_pool_until_actual_month_end(self, _, snapshot_mock):
        dates = pd.to_datetime([
            "2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02",
        ])

        def snapshot(a, b):
            return pd.DataFrame({
                "symbol": ["A", "B"], "stock_name": ["A", "B"],
                "turnover": [a, b], "volume": [a, b],
            })

        # January closes with A as the leader. February observations already
        # favor B, but a replay ending mid-month must not treat Feb 2 as a
        # month-end rebalance date.
        snapshot_mock.side_effect = [
            snapshot(100.0, 10.0), snapshot(100.0, 10.0),
            snapshot(10.0, 100.0), snapshot(10.0, 100.0),
        ]
        result = build_monthly_top_n_membership(
            dates,
            top_n=1,
            rank_metric="volume",
            lookback_days=2,
            sleep_sec=0,
            completed_periods_only=True,
        )

        by_day = result.groupby("date")["symbol"].apply(list).to_dict()
        self.assertEqual(by_day[pd.Timestamp("2024-01-31")], ["A"])
        self.assertEqual(by_day[pd.Timestamp("2024-02-01")], ["A"])
        self.assertEqual(by_day[pd.Timestamp("2024-02-02")], ["A"])
        self.assertEqual(
            result.loc[result["date"].eq(pd.Timestamp("2024-02-02")), "selection_date"].iloc[0],
            pd.Timestamp("2024-01-31"),
        )

    @patch("pipeline_historical_universe.fetch_twse_daily_snapshot")
    @patch("pipeline_historical_universe.snapshot_cache_available", return_value=True)
    def test_quarterly_membership_remains_until_next_quarter_end(self, _, snapshot_mock):
        dates = pd.to_datetime([
            "2024-03-27", "2024-03-28", "2024-04-01", "2024-06-27", "2024-06-28",
        ])

        def snapshot(a, b, c):
            return pd.DataFrame({
                "symbol": ["A", "B", "C"],
                "stock_name": ["A", "B", "C"],
                "turnover": [a, b, c],
                "volume": [a, b, c],
            })

        snapshot_mock.side_effect = [
            snapshot(100.0, 90.0, 80.0),
            snapshot(100.0, 90.0, 80.0),
            snapshot(10.0, 120.0, 110.0),
            snapshot(10.0, 120.0, 110.0),
            snapshot(10.0, 120.0, 110.0),
        ]

        result = build_quarterly_top_n_membership(
            dates, top_n=2, rank_metric="turnover", lookback_days=2, sleep_sec=0
        )

        by_day = result.groupby("date")["symbol"].apply(list).to_dict()
        self.assertEqual(by_day[pd.Timestamp("2024-03-28")], ["A", "B"])
        self.assertEqual(by_day[pd.Timestamp("2024-04-01")], ["A", "B"])
        self.assertEqual(by_day[pd.Timestamp("2024-06-27")], ["A", "B"])
        self.assertEqual(by_day[pd.Timestamp("2024-06-28")], ["B", "C"])

    def test_non_prediction_rows_are_retained_for_exit_prices(self):
        predicted = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-02"]),
            "symbol": ["2330"],
            "final_decision_score": [0.8],
        })
        source = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "symbol": ["2330", "2330"],
            "close": [600.0, 610.0],
            "historical_universe_eligible": [True, False],
        })

        result = append_unscored_execution_rows(predicted, source).set_index("date")

        self.assertTrue(result.loc[pd.Timestamp("2024-01-02"), "is_oos_prediction"])
        self.assertFalse(result.loc[pd.Timestamp("2024-01-03"), "is_oos_prediction"])
        self.assertTrue(pd.isna(result.loc[pd.Timestamp("2024-01-03"), "final_decision_score"]))
        self.assertEqual(float(result.loc[pd.Timestamp("2024-01-03"), "close"]), 610.0)

    def test_shared_market_index_is_loaded_without_network(self):
        with TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir) / "raw"
            snapshot_dir = raw_dir / "twse_daily_market_snapshots"
            snapshot_dir.mkdir(parents=True)
            pd.DataFrame({
                "date": ["2020-01-02", "2020-03-31"],
                "market_close": [12000.0, 9700.0],
            }).to_csv(raw_dir / "TWSE_TAIEX_raw.csv", index=False)
            set_shared_snapshot_cache_dir(snapshot_dir)
            result = load_shared_market_index("2020-01-01", "2020-03-31")
            self.assertEqual(len(result), 2)
            self.assertEqual(float(result.iloc[-1]["market_close"]), 9700.0)
        set_shared_snapshot_cache_dir(None)

    def test_signal_is_executed_at_next_trading_open(self):
        signals = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-02"]),
            "symbol": ["2330"],
            "close": [100.0],
            "final_decision_score": [0.8],
            "entry_stop_loss_price": [95.0],
        })
        source = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "symbol": ["2330", "2330"],
            "open": [99.0, 105.0],
            "high": [101.0, 110.0],
            "low": [98.0, 104.0],
            "close": [100.0, 108.0],
        })

        result = schedule_oos_signals_for_next_open(signals, source)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "signal_date"], pd.Timestamp("2024-01-02"))
        self.assertEqual(result.loc[0, "date"], pd.Timestamp("2024-01-03"))
        self.assertEqual(float(result.loc[0, "signal_close"]), 100.0)
        self.assertEqual(float(result.loc[0, "entry_execution_price"]), 105.0)
        self.assertEqual(float(result.loc[0, "close"]), 108.0)
        self.assertEqual(result.loc[0, "entry_execution_timing"], "next_open")

    def test_mae_target_uses_next_open_and_future_low(self):
        frame = pd.DataFrame({
            "date": pd.date_range("2024-01-02", periods=4, freq="B"),
            "symbol": ["A"] * 4,
            "open": [100.0, 110.0, 108.0, 107.0],
            "high": [101.0, 112.0, 110.0, 109.0],
            "low": [99.0, 100.0, 105.0, 106.0],
            "close": [100.0, 111.0, 107.0, 108.0],
        })

        result = add_risk_reward_target_score(frame, horizon=2)

        # Signal on Jan 2 enters at Jan 3 open (110); its next two lows are
        # 100 and 105, so the adverse excursion is (110 - 100) / 110.
        self.assertAlmostEqual(
            float(result.loc[0, "target_mae_next_open_2d"]), 10 / 110, places=8
        )


if __name__ == "__main__":
    unittest.main()
