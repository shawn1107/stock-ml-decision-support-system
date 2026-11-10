import unittest

import pandas as pd

from pipeline_backtest_engine import run_portfolio_backtest
from pipeline_data import PipelineConfig


NAN = float("nan")


class StopLossTests(unittest.TestCase):
    def test_close_confirm_stop_when_open_slightly_below_stop(self):
        # Stop = 97. Day 3 opens at 96.8 (inside the 1% gap-down tolerance)
        # and closes at 91, so the position must exit at that day's close.
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
        signals = pd.DataFrame({
            "date": dates,
            "execution_date": [dates[1], dates[2], dates[3], pd.NaT],
            "symbol": ["2330"] * 4,
            "open": [99.0, 100.0, 96.8, 90.0],
            "high": [101.0, 101.0, 97.0, 91.0],
            "low": [98.0, 99.0, 90.0, 89.0],
            "close": [100.0, 100.0, 91.0, 90.0],
            "atr_14": [3.0] * 4,
            "final_decision_score": [0.80, NAN, NAN, NAN],
            "support_entry_zone_low": [95.0, NAN, NAN, NAN],
            "support_entry_zone_high": [105.0, NAN, NAN, NAN],
            "nearest_support_level": [96.0, NAN, NAN, NAN],
            "entry_rr_1": [5.0, NAN, NAN, NAN],
            "entry_stop_loss_price": [97.0, NAN, NAN, NAN],
            "entry_stop_loss_pct": [0.03, NAN, NAN, NAN],
            "entry_take_profit_1": [125.0, NAN, NAN, NAN],
            "entry_take_profit_2": [140.0, NAN, NAN, NAN],
            "historical_universe_eligible": [True, False, False, False],
        })
        config = PipelineConfig(
            stock_no="2330",
            use_return_20d=False,
            backtest_entry_mode="strict_support",
        )

        _, trade_log, _ = run_portfolio_backtest(
            all_stock_signals={"2330": signals},
            config=config,
            market_df=None,
            expected_symbols=["2330"],
            investor_mode=True,
            save_snapshot=False,
        )

        self.assertEqual(len(trade_log), 1)
        exit_row = trade_log.iloc[0]
        self.assertEqual(pd.Timestamp(exit_row["exit_date"]), dates[2])
        self.assertEqual(float(exit_row["exit_price"]), 91.0)
        self.assertEqual(exit_row["exit_trigger"], "close_confirm")


if __name__ == "__main__":
    unittest.main()
