from __future__ import annotations

import argparse
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_BLOCK_SIZES = (5, 10, 20, 30)
DEFAULT_N_SIMULATIONS = 10000
INFERENCE_BLOCK_SIZE = 30
TRADING_DAYS_PER_YEAR = 252
ANNUAL_RISK_FREE_RATE = 0.015
PAIRED_EQUITY_COLUMNS = {
    "strategy": "total_equity",
    "taiex": "taiex_equity",
    "top30_equal_weight": "top30_equity",
    "etf_0050": "etf_0050_equity",
    "tsmc_2330": "tsmc_equity",
}
BENCHMARK_LABELS = {
    "taiex": "TAIEX 加權指數",
    "top30_equal_weight": "Top 30 等權",
    "etf_0050": "0050 買進持有",
    "tsmc_2330": "2330 台積電",
}
PORTFOLIO_LABELS = {
    "strategy": "策略",
    **BENCHMARK_LABELS,
}
PERFORMANCE_METRICS = (
    "total_return",
    "cagr",
    "max_drawdown",
    "sharpe_ratio",
    "calmar_ratio",
)
HYPOTHESIS_TEST_METRICS = ("max_drawdown", "sharpe_ratio")
SIGNIFICANCE_LEVEL = 0.05
DEFAULT_MDD_THRESHOLD_PERCENT = 10.0


def terminal_text_width(value: object) -> int:
    text = str(value)
    return sum(
        2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1
        for character in text
    )


def format_terminal_table(frame: pd.DataFrame) -> str:
    """Format a compact table with correct alignment for Chinese characters."""
    if frame.empty:
        return "(無資料)"

    columns = list(frame.columns)
    numeric_columns = {
        column
        for column in columns
        if pd.api.types.is_numeric_dtype(frame[column])
    }

    def format_value(value: object) -> str:
        if pd.isna(value):
            return "NaN"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return str(int(value))
        return str(value)

    formatted_rows = [
        [format_value(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]
    widths = []
    for index, column in enumerate(columns):
        candidates = [str(column), *(row[index] for row in formatted_rows)]
        widths.append(max(terminal_text_width(value) for value in candidates))

    def pad(value: str, width: int, align_right: bool) -> str:
        padding = " " * (width - terminal_text_width(value))
        return padding + value if align_right else value + padding

    header = "  ".join(
        pad(str(column), widths[index], column in numeric_columns)
        for index, column in enumerate(columns)
    )
    lines = [header]
    for row in formatted_rows:
        lines.append("  ".join(
            pad(value, widths[index], columns[index] in numeric_columns)
            for index, value in enumerate(row)
        ))
    return "\n".join(lines)


def read_csv_safely(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path)


def find_latest_equity_curve(
    search_dirs: Iterable[Path] = (OUTPUT_DIR, BASE_DIR),
) -> Path | None:
    patterns = ("*equity_curve*.csv", "*portfolio*equity*.csv")
    candidates: list[Path] = []
    seen: set[Path] = set()
    for root in search_dirs:
        if not root.exists():
            continue
        for pattern in patterns:
            for path in root.glob(pattern):
                if path.is_file() and path not in seen:
                    candidates.append(path)
                    seen.add(path)
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def pick_equity_column(equity_curve: pd.DataFrame) -> str:
    candidates = (
        "total_equity",
        "portfolio_value",
        "market_value",
        "equity",
        "nav",
        "account_value",
    )
    for col in candidates:
        if col in equity_curve.columns:
            values = pd.to_numeric(equity_curve[col], errors="coerce")
            if values.notna().sum() >= 2:
                return col
    raise ValueError(
        "找不到可用的 equity 欄位；請確認 CSV 至少包含 total_equity、"
        "portfolio_value、market_value、equity、nav 或 account_value 之一。"
    )


def prepare_daily_returns(equity_curve: pd.DataFrame) -> tuple[pd.Series, pd.Series, str]:
    if equity_curve.empty:
        raise ValueError("equity curve 是空的，無法進行蒙地卡羅模擬。")

    work = equity_curve.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        if work["date"].isna().any():
            raise ValueError("date 欄位包含無法解析的日期。")
        work = work.sort_values("date").reset_index(drop=True)
        if work["date"].duplicated().any():
            raise ValueError("date 欄位包含重複日期，無法建立唯一的每日報酬序列。")
    else:
        work["date"] = pd.RangeIndex(start=0, stop=len(work), step=1)

    equity_col = pick_equity_column(work)
    equity = pd.to_numeric(work[equity_col], errors="coerce")
    invalid_equity = ~np.isfinite(equity)
    if invalid_equity.any():
        raise ValueError(
            f"{equity_col} 欄位包含 {int(invalid_equity.sum())} 筆無效數值。"
        )
    if (equity <= 0).any():
        raise ValueError(f"{equity_col} 欄位必須全部大於 0。")

    derived_returns = equity.pct_change()
    if "daily_return" in work.columns:
        reported_returns = pd.to_numeric(work["daily_return"], errors="coerce")
        comparable = reported_returns.notna() & derived_returns.notna()
        if comparable.any():
            matches = np.isclose(
                reported_returns[comparable],
                derived_returns[comparable],
                rtol=1e-6,
                atol=1e-8,
            )
            if not bool(np.all(matches)):
                max_difference = float(
                    (reported_returns[comparable] - derived_returns[comparable])
                    .abs()
                    .max()
                )
                raise ValueError(
                    "daily_return 與 equity curve 計算出的報酬不一致；"
                    f"最大絕對差為 {max_difference:.6g}。"
                )

    # N 個 equity 觀測值只形成 N-1 個報酬；起始日不是額外的 0% 報酬。
    daily_returns = derived_returns.iloc[1:].reset_index(drop=True)
    if not np.isfinite(daily_returns).all() or (daily_returns <= -1.0).any():
        raise ValueError("equity curve 產生了無效日報酬率。")
    if len(daily_returns) < 2:
        raise ValueError("有效每日報酬率少於 2 筆，無法進行 block bootstrap。")

    return daily_returns, equity.reset_index(drop=True), equity_col


def max_drawdown(equity_values: np.ndarray) -> float:
    if equity_values.size == 0:
        return np.nan
    running_max = np.maximum.accumulate(equity_values)
    drawdowns = equity_values / running_max - 1.0
    return float(np.nanmin(drawdowns))


def annualized_sharpe(returns: np.ndarray) -> float:
    if returns.size <= 1:
        return np.nan
    std_daily = float(np.std(returns, ddof=1))
    if not np.isfinite(std_daily) or std_daily <= 0:
        return np.nan
    daily_risk_free_rate = (
        (1.0 + ANNUAL_RISK_FREE_RATE) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    )
    mean_daily_excess = float(np.mean(returns - daily_risk_free_rate))
    return mean_daily_excess / std_daily * np.sqrt(TRADING_DAYS_PER_YEAR)


def calculate_path_metrics(
    returns: np.ndarray,
    initial_equity: float,
    n_calendar_days: int | None = None,
) -> dict[str, float]:
    if not np.isfinite(initial_equity) or initial_equity <= 0:
        raise ValueError("initial_equity 必須是大於 0 的有限數值。")
    compounded_equity = initial_equity * np.cumprod(1.0 + returns)
    equity_path = np.concatenate(([initial_equity], compounded_equity))
    final_equity = float(equity_path[-1]) if equity_path.size else initial_equity
    total_return = final_equity / initial_equity - 1.0 if initial_equity else np.nan

    if n_calendar_days and n_calendar_days > 0:
        annual_factor = 365.0 / n_calendar_days
    else:
        annual_factor = TRADING_DAYS_PER_YEAR / max(len(returns), 1)
    cagr = (1.0 + total_return) ** annual_factor - 1.0 if total_return > -1.0 else -1.0

    sharpe = annualized_sharpe(returns)
    mdd = max_drawdown(equity_path)
    calmar = cagr / abs(mdd) if pd.notna(mdd) and mdd < 0 else np.nan

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "max_drawdown": float(mdd),
        "sharpe_ratio": float(sharpe) if pd.notna(sharpe) else np.nan,
        "calmar_ratio": float(calmar) if pd.notna(calmar) else np.nan,
        "mean_daily_return": float(np.mean(returns)) if returns.size else np.nan,
        "final_equity": final_equity,
    }


def sample_block_bootstrap_returns(
    returns: np.ndarray,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(returns)
    if block_size <= 0:
        raise ValueError("block_size 必須大於 0。")
    if block_size > n:
        raise ValueError(f"block_size={block_size} 大於有效日報酬筆數 {n}。")

    block_starts = np.arange(0, n - block_size + 1)
    blocks_needed = int(np.ceil(n / block_size))
    sampled_starts = rng.choice(block_starts, size=blocks_needed, replace=True)
    sampled = np.concatenate([returns[start : start + block_size] for start in sampled_starts])
    return sampled[:n]


def sample_block_indices(
    n_observations: int,
    block_size: int,
    seed: int,
    simulation_id: int,
) -> np.ndarray:
    if block_size <= 0:
        raise ValueError("block_size 必須大於 0。")
    if block_size > n_observations:
        raise ValueError(
            f"block_size={block_size} 大於有效日報酬筆數 {n_observations}。"
        )
    seed_sequence = np.random.SeedSequence([int(seed), int(block_size), int(simulation_id)])
    rng = np.random.default_rng(seed_sequence)
    starts = np.arange(0, n_observations - block_size + 1)
    blocks_needed = int(np.ceil(n_observations / block_size))
    sampled_starts = rng.choice(starts, size=blocks_needed, replace=True)
    indices = np.concatenate([
        np.arange(start, start + block_size) for start in sampled_starts
    ])
    return indices[:n_observations]


def sample_simulation_path(
    returns: np.ndarray,
    block_size: int,
    seed: int,
    simulation_id: int,
) -> np.ndarray:
    """Generate one reproducible path independent of simulation loop order."""
    indices = sample_block_indices(len(returns), block_size, seed, simulation_id)
    return returns[indices]


def historical_metrics(
    daily_returns: pd.Series,
    equity_values: pd.Series,
    n_calendar_days: int | None = None,
) -> dict[str, float]:
    returns = daily_returns.to_numpy(dtype=float)
    initial_equity = float(equity_values.iloc[0])
    final_equity = float(equity_values.iloc[-1])
    total_return = final_equity / initial_equity - 1.0
    if n_calendar_days and n_calendar_days > 0:
        annual_factor = 365.0 / n_calendar_days
    else:
        annual_factor = TRADING_DAYS_PER_YEAR / max(len(returns), 1)
    cagr = (1.0 + total_return) ** annual_factor - 1.0
    mdd = max_drawdown(equity_values.to_numpy(dtype=float))
    calmar = cagr / abs(mdd) if pd.notna(mdd) and mdd < 0 else np.nan

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "max_drawdown": float(mdd),
        "sharpe_ratio": annualized_sharpe(returns),
        "calmar_ratio": float(calmar) if pd.notna(calmar) else np.nan,
        "mean_daily_return": float(np.mean(returns)) if returns.size else np.nan,
        "final_equity": final_equity,
    }


def summarize_simulations(
    simulations: pd.DataFrame,
    historical: dict[str, float],
    mdd_threshold: float = -DEFAULT_MDD_THRESHOLD_PERCENT / 100.0,
) -> pd.DataFrame:
    if not np.isfinite(mdd_threshold) or not -1.0 < mdd_threshold < 0.0:
        raise ValueError("mdd_threshold 必須介於 -1 與 0 之間，例如 -0.10。")

    rows: list[dict] = []
    percentile_points = (1, 5, 10, 25, 50, 75, 90, 95, 99)
    metric_cols = ("total_return", "cagr", "max_drawdown", "sharpe_ratio", "calmar_ratio", "final_equity")

    for block_size, group in simulations.groupby("block_size", sort=True):
        row: dict[str, float | int] = {
            "block_size": int(block_size),
            "n_simulations": int(len(group)),
        }
        for metric in metric_cols:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            hist_value = historical.get(metric, np.nan)
            row[f"{metric}_historical"] = hist_value
            row[f"{metric}_mean"] = float(values.mean()) if not values.empty else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            for pct in percentile_points:
                row[f"{metric}_p{pct:02d}"] = float(np.percentile(values, pct)) if not values.empty else np.nan
            if not values.empty and pd.notna(hist_value):
                row[f"{metric}_historical_percentile"] = float((values <= hist_value).mean())

        mdd_values = pd.to_numeric(group["max_drawdown"], errors="coerce").dropna()
        hist_mdd = historical.get("max_drawdown", np.nan)
        row["prob_mdd_worse_than_historical"] = (
            float((mdd_values < hist_mdd).mean())
            if not mdd_values.empty and pd.notna(hist_mdd)
            else np.nan
        )
        row["mdd_threshold"] = float(mdd_threshold)
        row["prob_mdd_worse_than_threshold"] = (
            float((mdd_values < mdd_threshold).mean())
            if not mdd_values.empty
            else np.nan
        )
        row["prob_total_return_below_zero"] = float(
            (pd.to_numeric(group["total_return"], errors="coerce") < 0).mean()
        )
        row["prob_cagr_below_zero"] = float(
            (pd.to_numeric(group["cagr"], errors="coerce") < 0).mean()
        )
        rows.append(row)

    return pd.DataFrame(rows)


def run_block_bootstrap_monte_carlo(
    equity_curve: pd.DataFrame,
    block_sizes: Iterable[int] = DEFAULT_BLOCK_SIZES,
    n_simulations: int = DEFAULT_N_SIMULATIONS,
    seed: int = 42,
    mdd_threshold: float = -DEFAULT_MDD_THRESHOLD_PERCENT / 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    daily_returns, equity_values, equity_col = prepare_daily_returns(equity_curve)

    n_calendar_days: int | None = None
    if "date" in equity_curve.columns:
        dates = pd.to_datetime(equity_curve["date"], errors="coerce").dropna()
        if len(dates) >= 2:
            n_calendar_days = max(int((dates.max() - dates.min()).days), 1)

    historical = historical_metrics(daily_returns, equity_values, n_calendar_days=n_calendar_days)
    historical["n_daily_returns"] = float(len(daily_returns))
    historical["equity_column"] = equity_col

    returns_array = daily_returns.to_numpy(dtype=float)
    initial_equity = float(equity_values.iloc[0])
    records: list[dict] = []

    for block_size in block_sizes:
        block_size = int(block_size)
        for sim_id in range(1, int(n_simulations) + 1):
            sampled_returns = sample_simulation_path(
                returns=returns_array,
                block_size=block_size,
                seed=seed,
                simulation_id=sim_id,
            )
            metrics = calculate_path_metrics(
                sampled_returns,
                initial_equity=initial_equity,
                n_calendar_days=n_calendar_days,
            )
            metrics.update({
                "block_size": block_size,
                "simulation_id": sim_id,
            })
            records.append(metrics)

    simulations = pd.DataFrame(records)
    summary = summarize_simulations(
        simulations,
        historical,
        mdd_threshold=mdd_threshold,
    )
    return simulations, summary, historical


def prepare_paired_return_panel(
    equity_curve: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.Series], int | None]:
    prepare_daily_returns(equity_curve)
    work = equity_curve.copy()
    if "date" not in work.columns:
        raise ValueError("配對 Benchmark 模擬需要 date 欄位。")
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    if work["date"].isna().any() or work["date"].duplicated().any():
        raise ValueError("date 欄位包含無效或重複日期，無法進行配對模擬。")
    work = work.sort_values("date").reset_index(drop=True)

    required_columns = ("total_equity", "taiex_equity", "top30_equity")
    missing_columns = [column for column in required_columns if column not in work.columns]
    if not {"etf_0050_equity", "tsmc_equity"}.intersection(work.columns):
        missing_columns.append("etf_0050_equity 或 tsmc_equity")
    if missing_columns:
        raise ValueError(
            "equity curve 缺少 Benchmark 欄位："
            + ", ".join(missing_columns)
            + "。請重新執行 Portfolio 回測產生 Benchmark equity。"
        )

    equity_panel = pd.DataFrame(index=work.index)
    for portfolio_name, column in PAIRED_EQUITY_COLUMNS.items():
        if column not in work.columns:
            continue
        values = pd.to_numeric(work[column], errors="coerce")
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{column} 包含缺值、無限值或非正數。")
        equity_panel[portfolio_name] = values

    return_panel = equity_panel.pct_change().iloc[1:].reset_index(drop=True)
    if not np.isfinite(return_panel.to_numpy(dtype=float)).all():
        raise ValueError("Benchmark equity 產生無效日報酬，無法進行配對模擬。")

    equity_series = {
        name: equity_panel[name].reset_index(drop=True)
        for name in equity_panel.columns
    }
    n_calendar_days = max(int((work["date"].iloc[-1] - work["date"].iloc[0]).days), 1)
    return return_panel, equity_series, n_calendar_days


def run_paired_benchmark_monte_carlo(
    equity_curve: pd.DataFrame,
    block_sizes: Iterable[int] = DEFAULT_BLOCK_SIZES,
    n_simulations: int = DEFAULT_N_SIMULATIONS,
    seed: int = 42,
    alpha: float = SIGNIFICANCE_LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    return_panel, equity_series, n_calendar_days = prepare_paired_return_panel(
        equity_curve
    )
    historical = {
        name: historical_metrics(
            return_panel[name],
            equity_series[name],
            n_calendar_days=n_calendar_days,
        )
        for name in return_panel.columns
    }
    historical["strategy"]["n_daily_returns"] = float(len(return_panel))
    historical["strategy"]["equity_column"] = PAIRED_EQUITY_COLUMNS["strategy"]

    records: list[dict] = []
    n_observations = len(return_panel)
    for block_size in block_sizes:
        block_size = int(block_size)
        for simulation_id in range(1, int(n_simulations) + 1):
            indices = sample_block_indices(
                n_observations=n_observations,
                block_size=block_size,
                seed=seed,
                simulation_id=simulation_id,
            )
            for portfolio_name in return_panel.columns:
                sampled_returns = return_panel[portfolio_name].to_numpy(dtype=float)[indices]
                metrics = calculate_path_metrics(
                    sampled_returns,
                    initial_equity=float(equity_series[portfolio_name].iloc[0]),
                    n_calendar_days=n_calendar_days,
                )
                metrics.update({
                    "block_size": block_size,
                    "simulation_id": simulation_id,
                    "portfolio": portfolio_name,
                })
                records.append(metrics)

    paired_simulations = pd.DataFrame(records)
    inference = summarize_paired_benchmark_inference(
        paired_simulations=paired_simulations,
        historical=historical,
        alpha=alpha,
    )
    return paired_simulations, inference, historical


def summarize_relative_performance(
    paired_simulations: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize paired metric differences and win rates using common path IDs."""
    rows: list[dict] = []
    for block_size, block_group in paired_simulations.groupby("block_size", sort=True):
        strategy_group = (
            block_group[block_group["portfolio"] == "strategy"]
            .set_index("simulation_id")
            .sort_index()
        )
        for benchmark, benchmark_label in BENCHMARK_LABELS.items():
            if benchmark not in block_group["portfolio"].values:
                continue
            benchmark_group = (
                block_group[block_group["portfolio"] == benchmark]
                .set_index("simulation_id")
                .sort_index()
            )
            common_ids = strategy_group.index.intersection(benchmark_group.index)
            row: dict[str, float | int | str] = {
                "block_size": int(block_size),
                "benchmark": benchmark,
                "benchmark_label": benchmark_label,
                "n_paired_simulations": int(len(common_ids)),
            }
            for metric in PERFORMANCE_METRICS:
                strategy_values = pd.to_numeric(
                    strategy_group.loc[common_ids, metric], errors="coerce"
                )
                benchmark_values = pd.to_numeric(
                    benchmark_group.loc[common_ids, metric], errors="coerce"
                )
                valid = strategy_values.notna() & benchmark_values.notna()
                differences = (
                    strategy_values[valid] - benchmark_values[valid]
                ).to_numpy(dtype=float)
                row[f"{metric}_mean_difference"] = (
                    float(np.mean(differences)) if differences.size else np.nan
                )
                row[f"{metric}_win_probability"] = (
                    float(np.mean(differences > 0.0)) if differences.size else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_paired_portfolio_risks(
    paired_simulations: pd.DataFrame,
    mdd_threshold: float,
) -> pd.DataFrame:
    """Calculate the four requested risk probabilities for every portfolio."""
    if not np.isfinite(mdd_threshold) or not -1.0 < mdd_threshold < 0.0:
        raise ValueError("mdd_threshold 必須介於 -1 與 0 之間，例如 -0.10。")

    rows: list[dict] = []
    for (block_size, portfolio), group in paired_simulations.groupby(
        ["block_size", "portfolio"], sort=True
    ):
        mdd_values = pd.to_numeric(group["max_drawdown"], errors="coerce").dropna()
        rows.append({
            "block_size": int(block_size),
            "portfolio": portfolio,
            "portfolio_label": PORTFOLIO_LABELS[portfolio],
            "n_simulations": int(len(group)),
            "mdd_threshold": float(mdd_threshold),
            "prob_mdd_worse_than_threshold": (
                float((mdd_values < mdd_threshold).mean())
                if not mdd_values.empty
                else np.nan
            ),
            "prob_total_return_below_zero": float(
                (pd.to_numeric(group["total_return"], errors="coerce") < 0).mean()
            ),
        })
    return pd.DataFrame(rows)


def summarize_paired_benchmark_inference(
    paired_simulations: pd.DataFrame,
    historical: dict[str, dict[str, float]],
    alpha: float = SIGNIFICANCE_LEVEL,
) -> pd.DataFrame:
    rows: list[dict] = []
    strategy_historical = historical["strategy"]

    for block_size, block_group in paired_simulations.groupby("block_size", sort=True):
        strategy_group = (
            block_group[block_group["portfolio"] == "strategy"]
            .set_index("simulation_id")
            .sort_index()
        )
        for benchmark in BENCHMARK_LABELS:
            if benchmark not in block_group["portfolio"].values:
                continue
            benchmark_group = (
                block_group[block_group["portfolio"] == benchmark]
                .set_index("simulation_id")
                .sort_index()
            )
            common_ids = strategy_group.index.intersection(benchmark_group.index)
            for metric in HYPOTHESIS_TEST_METRICS:
                strategy_values = pd.to_numeric(
                    strategy_group.loc[common_ids, metric], errors="coerce"
                )
                benchmark_values = pd.to_numeric(
                    benchmark_group.loc[common_ids, metric], errors="coerce"
                )
                valid = strategy_values.notna() & benchmark_values.notna()
                differences = (strategy_values[valid] - benchmark_values[valid]).to_numpy()
                observed_difference = float(
                    strategy_historical[metric] - historical[benchmark][metric]
                )

                if differences.size:
                    # 將配對 bootstrap 差異平移到 H0: difference = 0，
                    # 再以觀察到的歷史差異作為單尾檢定統計量。
                    centered_null = differences - observed_difference
                    p_value = float(
                        (np.count_nonzero(centered_null >= observed_difference) + 1)
                        / (differences.size + 1)
                    )
                    p025, p05, p50, p95, p975 = np.percentile(
                        differences, [2.5, 5, 50, 95, 97.5]
                    )
                    mean_difference = float(np.mean(differences))
                else:
                    p_value = np.nan
                    p025 = p05 = p50 = p95 = p975 = mean_difference = np.nan

                significant = bool(
                    pd.notna(p_value)
                    and observed_difference > 0
                    and p_value < alpha
                )
                rows.append({
                    "block_size": int(block_size),
                    "benchmark": benchmark,
                    "benchmark_label": BENCHMARK_LABELS[benchmark],
                    "metric": metric,
                    "n_simulations": int(differences.size),
                    "historical_strategy": strategy_historical[metric],
                    "historical_benchmark": historical[benchmark][metric],
                    "historical_difference": observed_difference,
                    "mean_simulated_difference": mean_difference,
                    "difference_p025": p025,
                    "difference_p05": p05,
                    "difference_p50": p50,
                    "difference_p95": p95,
                    "difference_p975": p975,
                    "p_value_one_sided": p_value,
                    "alpha": alpha,
                    "reject_h0": significant,
                    "decision": (
                        "拒絕 H0：策略顯著優於基準"
                        if significant
                        else "未拒絕 H0：證據不足"
                    ),
                    "hypothesis": "H0: strategy <= benchmark; H1: strategy > benchmark",
                    "test_method": (
                        "one-sided null-centered paired moving-block bootstrap"
                    ),
                    "better_direction": "higher (MDD 越接近 0 越好)",
                })

    result = pd.DataFrame(rows)
    result["p_value_holm"] = np.nan
    result["reject_h0_holm"] = False
    result["decision_holm"] = "未拒絕 H0：校正後證據不足"

    for _, indices in result.groupby("block_size").groups.items():
        index_list = list(indices)
        p_values = result.loc[index_list, "p_value_one_sided"].to_numpy(dtype=float)
        finite_positions = np.flatnonzero(np.isfinite(p_values))
        if finite_positions.size == 0:
            continue
        order = finite_positions[np.argsort(p_values[finite_positions])]
        m = len(order)
        adjusted_sorted: list[float] = []
        running_max = 0.0
        for rank, position in enumerate(order):
            adjusted = min((m - rank) * p_values[position], 1.0)
            running_max = max(running_max, adjusted)
            adjusted_sorted.append(running_max)
        for position, adjusted in zip(order, adjusted_sorted):
            row_index = index_list[int(position)]
            result.at[row_index, "p_value_holm"] = adjusted
            reject = bool(
                result.at[row_index, "historical_difference"] > 0
                and adjusted < alpha
            )
            result.at[row_index, "reject_h0_holm"] = reject
            result.at[row_index, "decision_holm"] = (
                "拒絕 H0：Holm 校正後策略顯著較優"
                if reject
                else "未拒絕 H0：校正後證據不足"
            )

    return result


def save_outputs(
    simulations: pd.DataFrame,
    summary: pd.DataFrame,
    historical: dict[str, float],
    output_dir: Path = OUTPUT_DIR,
    prefix: str = "monte_carlo_block_bootstrap",
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(exist_ok=True)
    ts = datetime.today().strftime("%Y%m%d_%H%M%S")

    simulation_path = output_dir / f"{prefix}_simulations_{ts}.csv"
    summary_path = output_dir / f"{prefix}_summary_{ts}.csv"
    historical_path = output_dir / f"{prefix}_historical_{ts}.csv"

    simulations.to_csv(simulation_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    pd.DataFrame([historical]).to_csv(historical_path, index=False, encoding="utf-8-sig")

    return simulation_path, summary_path, historical_path


def save_paired_benchmark_outputs(
    paired_simulations: pd.DataFrame,
    relative_performance: pd.DataFrame,
    portfolio_risks: pd.DataFrame,
    inference: pd.DataFrame,
    historical: dict[str, dict[str, float]],
    output_dir: Path,
    timestamp: str,
    prefix: str = "monte_carlo_block_bootstrap",
) -> tuple[Path, Path, Path, Path, Path]:
    output_dir.mkdir(exist_ok=True)
    simulations_path = output_dir / f"{prefix}_paired_benchmarks_{timestamp}.csv"
    relative_path = output_dir / f"{prefix}_relative_performance_{timestamp}.csv"
    risks_path = output_dir / f"{prefix}_paired_risk_summary_{timestamp}.csv"
    inference_path = output_dir / f"{prefix}_benchmark_inference_{timestamp}.csv"
    historical_path = output_dir / f"{prefix}_benchmark_historical_{timestamp}.csv"

    paired_simulations.to_csv(simulations_path, index=False, encoding="utf-8-sig")
    relative_performance.to_csv(relative_path, index=False, encoding="utf-8-sig")
    portfolio_risks.to_csv(risks_path, index=False, encoding="utf-8-sig")
    inference.to_csv(inference_path, index=False, encoding="utf-8-sig")
    pd.DataFrame.from_dict(historical, orient="index").rename_axis(
        "portfolio"
    ).reset_index().to_csv(historical_path, index=False, encoding="utf-8-sig")
    return (
        simulations_path,
        relative_path,
        risks_path,
        inference_path,
        historical_path,
    )


def parse_mdd_threshold_percent(value: str | float) -> float:
    """Convert a percentage-point input such as 10 or -10% to an MDD of -0.10."""
    text = str(value).strip().replace("%", "")
    try:
        percentage = abs(float(text))
    except ValueError as exc:
        raise ValueError("請輸入有效百分比，例如 10。") from exc
    if not np.isfinite(percentage) or not 0.0 < percentage < 100.0:
        raise ValueError("最大回撤百分比必須大於 0 且小於 100。")
    return -percentage / 100.0


def prompt_mdd_threshold(input_func=input) -> float:
    print()
    while True:
        selected = input_func("請輸入可接受的最大回撤百分比（例如 10 代表計算 P(MDD < -10%)；").strip()
        if not selected:
            selected = str(DEFAULT_MDD_THRESHOLD_PERCENT)
        try:
            threshold = parse_mdd_threshold_percent(selected)
        except ValueError as exc:
            print(f"輸入無效：{exc}")
            continue
        return threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "對 portfolio equity curve 的每日報酬率執行 moving block bootstrap "
            "蒙地卡羅模擬，用於估計總報酬率 / CAGR / MDD / Sharpe / Calmar 的抽樣分佈。"
        )
    )
    parser.add_argument(
        "--equity-csv",
        type=Path,
        default=None,
        help="equity_curve CSV 路徑；未提供時會自動尋找最新檔案。",
    )
    parser.add_argument(
        "--block-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_BLOCK_SIZES),
        help="區塊長度，例如 5 10 20 30。",
    )
    parser.add_argument(
        "--n-simulations",
        type=int,
        default=DEFAULT_N_SIMULATIONS,
        help="每個 block size 的模擬次數。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="隨機種子，方便重現結果。",
    )
    parser.add_argument(
        "--mdd-threshold-percent",
        type=float,
        default=None,
        help=(
            "可接受的最大回撤百分比，例如 10 代表計算 P(MDD < -10%%)；"
            "未提供時會在執行開始時詢問。"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="輸出目錄。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mdd_threshold = (
        parse_mdd_threshold_percent(args.mdd_threshold_percent)
        if args.mdd_threshold_percent is not None
        else prompt_mdd_threshold()
    )
    equity_path = args.equity_csv or find_latest_equity_curve()
    if equity_path is None:
        raise FileNotFoundError(
            "找不到 equity_curve CSV。請先執行回測，或用 --equity-csv 指定檔案。"
        )
    if not equity_path.exists():
        raise FileNotFoundError(f"指定的 equity curve CSV 不存在：{equity_path}")
    if args.n_simulations <= 0:
        raise ValueError("--n-simulations 必須大於 0。")

    equity_curve = read_csv_safely(equity_path)
    simulations, summary, historical = run_block_bootstrap_monte_carlo(
        equity_curve=equity_curve,
        block_sizes=args.block_sizes,
        n_simulations=args.n_simulations,
        seed=args.seed,
        mdd_threshold=mdd_threshold,
    )
    simulation_path, summary_path, historical_path = save_outputs(
        simulations=simulations,
        summary=summary,
        historical=historical | {"source_equity_csv": str(equity_path)},
        output_dir=args.output_dir,
    )
    print("=" * 80)
    print("Block Bootstrap Monte Carlo 完成")
    print("=" * 80)
    print(f"來源 equity curve：{equity_path}")
    print(f"有效日報酬筆數：{int(historical['n_daily_returns'])}")
    print(f"使用 equity 欄位：{historical['equity_column']}")
    print(f"每個 block size 模擬次數：{args.n_simulations:,}")
    print(f"block sizes：{', '.join(str(x) for x in args.block_sizes)}")
    print(f"自訂最大回撤風險門檻：MDD < {mdd_threshold:.2%}")
    print("=" * 80)
    metric_labels = {
        "total_return": "Total Return",
        "cagr": "CAGR",
        "max_drawdown": "MDD",
        "sharpe_ratio": "Sharpe Ratio",
        "calmar_ratio": "Calmar Ratio",
    }
    display_rows = []
    for _, row in summary.iterrows():
        for metric, label in metric_labels.items():
            display_rows.append({
                "block_size": int(row["block_size"]),
                "metric": label,
                "historical": row[f"{metric}_historical"],
                "mean": row[f"{metric}_mean"],
                "p05": row[f"{metric}_p05"],
                "p50": row[f"{metric}_p50"],
                "p95": row[f"{metric}_p95"],
                "historical_percentile": row.get(
                    f"{metric}_historical_percentile", np.nan
                ),
            })

    display_df = pd.DataFrame(display_rows)
    print("historical為原始 OOS Portfolio equity curve 計算出的回測值")
    print("各績效指標的百分位數分布（各指標分位數不一定來自同一路徑）：")
    print(display_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    probability_cols = [
        "block_size",
        "n_simulations",
        "prob_mdd_worse_than_historical",
        "prob_mdd_worse_than_threshold",
        "prob_total_return_below_zero",
        "prob_cagr_below_zero",
    ]
    threshold_label = (
        f"prob_mdd_worse_than_{abs(mdd_threshold) * 100:g}%"
    )
    probability_display = summary[probability_cols].rename(columns={
        "prob_mdd_worse_than_threshold": threshold_label,
    })
    print("=" * 80)
    print("風險機率摘要：")
    print(
        probability_display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    inference_block_size = INFERENCE_BLOCK_SIZE
    print()
    print(f"後續統計推論使用 block size = {inference_block_size}")

    paired_simulations, benchmark_inference, paired_historical = (
        run_paired_benchmark_monte_carlo(
            equity_curve=equity_curve,
            block_sizes=[inference_block_size],
            n_simulations=args.n_simulations,
            seed=args.seed,
            alpha=SIGNIFICANCE_LEVEL,
        )
    )
    relative_performance = summarize_relative_performance(paired_simulations)
    portfolio_risks = summarize_paired_portfolio_risks(
        paired_simulations=paired_simulations,
        mdd_threshold=mdd_threshold,
    )
    timestamp = simulation_path.stem.removeprefix(
        "monte_carlo_block_bootstrap_simulations_"
    )
    (
        paired_path,
        relative_path,
        paired_risks_path,
        inference_path,
        benchmark_historical_path,
    ) = save_paired_benchmark_outputs(
        paired_simulations=paired_simulations,
        relative_performance=relative_performance,
        portfolio_risks=portfolio_risks,
        inference=benchmark_inference,
        historical=paired_historical,
        output_dir=args.output_dir,
        timestamp=timestamp,
    )

    metric_labels_for_comparison = {
        "total_return": "Total Return",
        "cagr": "CAGR",
        "max_drawdown": "MDD",
        "sharpe_ratio": "Sharpe Ratio",
        "calmar_ratio": "Calmar Ratio",
    }
    relative_rows: list[dict] = []
    for _, row in relative_performance.iterrows():
        for metric, label in metric_labels_for_comparison.items():
            relative_rows.append({
                "block_size": int(row["block_size"]),
                "benchmark": row["benchmark_label"],
                "metric": label,
                "mean_paired_difference": row[f"{metric}_mean_difference"],
                "probability_strategy_outperforms": row[
                    f"{metric}_win_probability"
                ],
            })
    relative_display = pd.DataFrame(relative_rows)
    relative_terminal = relative_display.rename(columns={
        "block_size": "block_size",
        "benchmark": "benchmark",
        "metric": "betric",
        "mean_paired_difference": "mean diff",
        "probability_strategy_outperforms": "win prob",
    })
    print("=" * 80)
    print("模擬相對績效比較（差異 = 此策略 - Benchmark）：")
    print(format_terminal_table(relative_terminal))

    paired_risk_display = portfolio_risks[[
        "block_size",
        "portfolio_label",
        "prob_mdd_worse_than_threshold",
        "prob_total_return_below_zero",
    ]].rename(columns={
        "prob_mdd_worse_than_threshold": threshold_label,
    })
    paired_risk_terminal = paired_risk_display.rename(columns={
        "block_size": "block_size",
        "portfolio_label": "portfolio",
        threshold_label: f"P(MDD<{mdd_threshold:.0%})",
        "prob_total_return_below_zero": "P(Return<0)",
    })
    print("=" * 80)
    print("配對模擬風險機率：")
    print(format_terminal_table(paired_risk_terminal))

    comparison_display = benchmark_inference.copy()
    comparison_display["metric"] = comparison_display["metric"].map(
        metric_labels_for_comparison
    )
    comparison_cols = [
        "block_size",
        "benchmark_label",
        "metric",
        "historical_difference",
        "p_value_one_sided",
        "p_value_holm",
        "decision_holm",
    ]
    comparison_terminal = comparison_display[comparison_cols].copy()
    comparison_terminal["decision_holm"] = np.where(
        comparison_display["reject_h0_holm"].to_numpy(dtype=bool),
        "顯著較優",
        "證據不足",
    )
    comparison_terminal = comparison_terminal.rename(columns={
        "block_size": "block_size",
        "benchmark_label": "benchmark",
        "metric": "metric",
        "historical_difference": "hist diff",
        "p_value_one_sided": "p-value",
        "p_value_holm": "Holm p",
        "decision_holm": "decision",
    })
    print("=" * 80)
    print(
        "統計假設檢定"
        f"（alpha = 0.05；Holm 校正涵蓋本表 {len(comparison_display)} 項檢定）："
    )
    print(format_terminal_table(comparison_terminal))
    print("=" * 80)
    print(f"模擬明細：{simulation_path}")
    print(f"統計摘要：{summary_path}")
    print(f"原始績效：{historical_path}")
    print(f"配對 Benchmark 模擬明細：{paired_path}")
    print(f"模擬相對績效比較：{relative_path}")
    print(f"各組資產風險機率：{paired_risks_path}")
    print(f"Benchmark 統計推論：{inference_path}")
    print(f"Benchmark 原始績效：{benchmark_historical_path}")


if __name__ == "__main__":
    main()
