import unittest

import pandas as pd

from paper_trading import _ensure_signal_date_ready, prepare_execution_rows


class PaperTradingTests(unittest.TestCase):
    def test_signal_moves_to_next_open(self):
        rows = pd.DataFrame({
            "date": pd.to_datetime(["2026-10-12", "2026-10-13"]),
            "symbol": ["2330", "2330"],
            "open": [100.0, 105.0], "high": [101.0, 106.0], "low": [99.0, 104.0], "close": [100.0, 106.0],
            "final_decision_score": [0.8, 0.0], "paper_signal_generated": [True, False],
            "entry_stop_loss_price": [95.0, None],
        })
        result = prepare_execution_rows(rows, top_n=30).set_index("date")
        self.assertEqual(float(result.loc[pd.Timestamp("2026-10-13"), "entry_execution_price"]), 105.0)
        self.assertEqual(float(result.loc[pd.Timestamp("2026-10-13"), "signal_close"]), 100.0)
        self.assertEqual(float(result.loc[pd.Timestamp("2026-10-12"), "final_decision_score"]), 0.0)

    def test_month_end_pool_signal_executes_on_next_session(self):
        rows = pd.DataFrame({
            "date": pd.to_datetime(["2026-10-30", "2026-11-02"]),
            "symbol": ["2409", "2409"],
            "open": [50.0, 51.0], "high": [51.0, 53.0],
            "low": [49.0, 50.0], "close": [50.0, 52.0],
            "final_decision_score": [0.8, 0.0],
            "paper_signal_generated": [True, False],
            "selection_date": pd.to_datetime(["2026-10-30", "2026-10-30"]),
            "rebalance_frequency": ["monthly", "monthly"],
        })

        result = prepare_execution_rows(rows, top_n=30)
        execution = result.loc[result["entry_execution_timing"].eq("next_open")].iloc[0]

        self.assertEqual(execution["signal_date"], pd.Timestamp("2026-10-30"))
        self.assertEqual(execution["date"], pd.Timestamp("2026-11-02"))
        self.assertEqual(float(execution["entry_execution_price"]), 51.0)
        self.assertFalse(
            result.loc[result["date"].eq(pd.Timestamp("2026-10-30")), "final_decision_score"].gt(0).any()
        )

    def test_same_day_before_close_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "14:00"):
            _ensure_signal_date_ready(pd.Timestamp("2026-10-13"), now=pd.Timestamp("2026-10-13 13:59", tz="Asia/Taipei"))
