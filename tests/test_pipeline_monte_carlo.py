import unittest

import numpy as np
import pandas as pd

from pipeline_monte_carlo import (
    calculate_path_metrics,
    format_terminal_table,
    historical_metrics,
    parse_mdd_threshold_percent,
    prepare_paired_return_panel,
    prepare_daily_returns,
    prompt_mdd_threshold,
    run_block_bootstrap_monte_carlo,
    run_paired_benchmark_monte_carlo,
    sample_block_indices,
    sample_block_bootstrap_returns,
    sample_simulation_path,
    summarize_paired_portfolio_risks,
    summarize_paired_benchmark_inference,
    summarize_relative_performance,
    summarize_simulations,
    terminal_text_width,
)


class MonteCarloPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.equity_curve = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=4, freq="B"),
            "total_equity": [100.0, 110.0, 99.0, 118.8],
            "daily_return": [0.0, 0.1, -0.1, 0.2],
            "taiex_equity": [100.0, 105.0, 102.0, 110.0],
            "top30_equity": [100.0, 108.0, 100.0, 115.0],
            "tsmc_equity": [100.0, 120.0, 90.0, 130.0],
        })

    def test_prepare_daily_returns_uses_n_minus_one_aligned_returns(self) -> None:
        returns, equity, column = prepare_daily_returns(self.equity_curve)

        np.testing.assert_allclose(returns, [0.1, -0.1, 0.2])
        np.testing.assert_allclose(equity, [100.0, 110.0, 99.0, 118.8])
        self.assertEqual(column, "total_equity")

    def test_terminal_table_aligns_chinese_and_numeric_columns(self) -> None:
        table = format_terminal_table(pd.DataFrame({
            "Benchmark": ["TAIEX 加權指數", "2330 台積電"],
            "Metric": ["MDD", "Sharpe Ratio"],
            "p-value": [0.0123, 0.5],
        }))
        line_widths = [terminal_text_width(line) for line in table.splitlines()]
        self.assertEqual(len(set(line_widths)), 1)

    def test_prepare_daily_returns_rejects_inconsistent_reported_returns(self) -> None:
        inconsistent = self.equity_curve.copy()
        inconsistent.loc[2, "daily_return"] = 0.5

        with self.assertRaisesRegex(ValueError, "daily_return"):
            prepare_daily_returns(inconsistent)

    def test_mdd_threshold_input_is_converted_from_percentage(self) -> None:
        self.assertAlmostEqual(parse_mdd_threshold_percent("10"), -0.10)
        self.assertAlmostEqual(parse_mdd_threshold_percent("-7.5%"), -0.075)

    def test_mdd_threshold_prompt_retries_and_has_default(self) -> None:
        answers = iter(["abc", "12.5"])
        self.assertAlmostEqual(
            prompt_mdd_threshold(lambda _: next(answers)),
            -0.125,
        )
        self.assertAlmostEqual(prompt_mdd_threshold(lambda _: ""), -0.10)

    def test_summary_calculates_probability_beyond_user_mdd_threshold(self) -> None:
        simulations = pd.DataFrame({
            "block_size": [5, 5, 5, 5],
            "total_return": [0.1, 0.1, 0.1, 0.1],
            "cagr": [0.1, 0.1, 0.1, 0.1],
            "max_drawdown": [-0.05, -0.10, -0.11, -0.20],
            "sharpe_ratio": [1.0, 1.0, 1.0, 1.0],
            "calmar_ratio": [1.0, 1.0, 1.0, 1.0],
            "final_equity": [110.0, 110.0, 110.0, 110.0],
        })
        summary = summarize_simulations(
            simulations,
            {"max_drawdown": -0.10},
            mdd_threshold=-0.10,
        )

        self.assertAlmostEqual(summary.loc[0, "mdd_threshold"], -0.10)
        self.assertAlmostEqual(
            summary.loc[0, "prob_mdd_worse_than_threshold"],
            0.5,
        )
        self.assertAlmostEqual(
            summary.loc[0, "prob_mdd_worse_than_historical"],
            0.5,
        )

    def test_hypothesis_p_value_uses_null_centered_distribution(self) -> None:
        records = []
        for simulation_id, strategy_value in enumerate([1.0, 2.0, 3.0], start=1):
            records.append({
                "block_size": 5,
                "simulation_id": simulation_id,
                "portfolio": "strategy",
                "max_drawdown": strategy_value,
                "sharpe_ratio": strategy_value,
            })
            for benchmark in ("taiex", "top30_equal_weight", "tsmc_2330"):
                records.append({
                    "block_size": 5,
                    "simulation_id": simulation_id,
                    "portfolio": benchmark,
                    "max_drawdown": 0.0,
                    "sharpe_ratio": 0.0,
                })
        historical = {
            "strategy": {"max_drawdown": 1.0, "sharpe_ratio": 1.0},
            "taiex": {"max_drawdown": 0.0, "sharpe_ratio": 0.0},
            "top30_equal_weight": {"max_drawdown": 0.0, "sharpe_ratio": 0.0},
            "tsmc_2330": {"max_drawdown": 0.0, "sharpe_ratio": 0.0},
        }
        inference = summarize_paired_benchmark_inference(
            pd.DataFrame(records),
            historical,
        )
        row = inference[
            (inference["benchmark"] == "taiex")
            & (inference["metric"] == "sharpe_ratio")
        ].iloc[0]

        self.assertEqual(float(row["p_value_one_sided"]), 0.75)
        self.assertNotEqual(float(row["p_value_one_sided"]), 0.0)

    def test_historical_metrics_use_one_consistent_equity_path(self) -> None:
        returns, equity, _ = prepare_daily_returns(self.equity_curve)
        metrics = historical_metrics(returns, equity, n_calendar_days=365)

        self.assertAlmostEqual(metrics["total_return"], 0.188)
        self.assertAlmostEqual(metrics["cagr"], 0.188)
        self.assertAlmostEqual(metrics["max_drawdown"], -0.1)
        self.assertAlmostEqual(metrics["calmar_ratio"], 1.88)

    def test_simulated_drawdown_includes_initial_equity(self) -> None:
        metrics = calculate_path_metrics(
            returns=np.array([-0.2, 0.1]),
            initial_equity=100.0,
            n_calendar_days=2,
        )

        self.assertAlmostEqual(metrics["max_drawdown"], -0.2)

    def test_block_bootstrap_preserves_path_length(self) -> None:
        returns = np.arange(10, dtype=float) / 100.0
        sampled = sample_block_bootstrap_returns(
            returns=returns,
            block_size=3,
            rng=np.random.default_rng(42),
        )

        self.assertEqual(len(sampled), len(returns))
        for start in range(0, 9, 3):
            np.testing.assert_allclose(np.diff(sampled[start : start + 3]), 0.01)

    def test_simulation_path_is_reproducible_by_id(self) -> None:
        returns = np.arange(10, dtype=float) / 100.0
        first = sample_simulation_path(returns, block_size=3, seed=42, simulation_id=7)
        second = sample_simulation_path(returns, block_size=3, seed=42, simulation_id=7)

        np.testing.assert_allclose(first, second)

    def test_paired_benchmarks_use_identical_block_indices(self) -> None:
        return_panel, _, _ = prepare_paired_return_panel(self.equity_curve)
        indices = sample_block_indices(
            n_observations=len(return_panel),
            block_size=2,
            seed=42,
            simulation_id=7,
        )
        paired, inference, paired_historical = run_paired_benchmark_monte_carlo(
            equity_curve=self.equity_curve,
            block_sizes=[2],
            n_simulations=10,
            seed=42,
        )

        self.assertEqual(set(paired["portfolio"]), {
            "strategy", "taiex", "top30_equal_weight", "tsmc_2330"
        })
        for portfolio in return_panel.columns:
            expected = calculate_path_metrics(
                return_panel[portfolio].to_numpy(dtype=float)[indices],
                initial_equity=float(self.equity_curve[
                    {
                        "strategy": "total_equity",
                        "taiex": "taiex_equity",
                        "top30_equal_weight": "top30_equity",
                        "tsmc_2330": "tsmc_equity",
                    }[portfolio]
                ].iloc[0]),
                n_calendar_days=5,
            )
            actual = paired[
                (paired["portfolio"] == portfolio)
                & (paired["simulation_id"] == 7)
            ].iloc[0]
            self.assertAlmostEqual(actual["total_return"], expected["total_return"])

        self.assertEqual(len(inference), 6)
        self.assertEqual(set(inference["metric"]), {
            "max_drawdown", "sharpe_ratio"
        })
        self.assertTrue(inference["p_value_one_sided"].between(0, 1).all())
        self.assertTrue(inference["p_value_holm"].between(0, 1).all())
        self.assertTrue(
            (inference["p_value_holm"] >= inference["p_value_one_sided"]).all()
        )

        relative = summarize_relative_performance(paired)
        self.assertEqual(len(relative), 3)
        for metric in (
            "total_return",
            "cagr",
            "max_drawdown",
            "sharpe_ratio",
            "calmar_ratio",
        ):
            self.assertIn(f"{metric}_mean_difference", relative.columns)
            self.assertIn(f"{metric}_win_probability", relative.columns)

        risks = summarize_paired_portfolio_risks(
            paired_simulations=paired,
            mdd_threshold=-0.10,
        )
        self.assertEqual(len(risks), 4)
        self.assertTrue(risks["prob_mdd_worse_than_threshold"].between(0, 1).all())
        self.assertNotIn("prob_mdd_worse_than_historical", risks.columns)
        self.assertNotIn("prob_cagr_below_zero", risks.columns)

    def test_paired_benchmarks_accept_backtest_etf_0050_column(self) -> None:
        equity_curve = self.equity_curve.drop(columns="tsmc_equity").assign(
            etf_0050_equity=[100.0, 103.0, 101.0, 108.0],
        )
        paired, inference, historical = run_paired_benchmark_monte_carlo(
            equity_curve, block_sizes=[2], n_simulations=10,
        )

        benchmarks = {"taiex", "top30_equal_weight", "etf_0050"}
        self.assertEqual(set(historical), benchmarks | {"strategy"})
        self.assertEqual(set(inference["benchmark"]), benchmarks)
        self.assertEqual(
            set(summarize_relative_performance(paired)["benchmark"]), benchmarks,
        )

if __name__ == "__main__":
    unittest.main()
