#!/usr/bin/env python3
"""Build the reproducible two-year model used by the monthly paper account.

The script deliberately writes only an archived model bundle.  It does not
replace the default model used by the interactive application.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_data import PipelineConfig, get_market_index_data, set_reproducible_mode
from pipeline_historical_universe import build_monthly_top_n_membership
from pipeline_model_output import run_shared_common_model_core


DEFAULT_AS_OF = "2026-10-12"
DEFAULT_OUTPUT = ROOT / "models" / "TWSE_common_model_bundle_20261012_monthly_24m_frozen.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the frozen two-year monthly Top-30 paper-trading model."
    )
    parser.add_argument("--as-of", default=DEFAULT_AS_OF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--lookback-days", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_n < 1 or args.lookback_days < 1:
        raise ValueError("top-n and lookback-days must be positive")

    as_of = pd.Timestamp(args.as_of).normalize()
    set_reproducible_mode(as_of=as_of.strftime("%Y-%m-%d"))
    config = PipelineConfig(
        stock_no="ALL",
        market="TWSE",
        years=2,
        horizon=10,
        feature_set="selected_v2",
        model_type="extra_trees",
        model_profile="medium",
        target_col="target_safety_10d_cs_rank",
        safety_target_mode="cs_rank",
        diagnostic_scope="common",
        display_mode="presentation",
    )

    market = get_market_index_data(config)
    market_dates = pd.to_datetime(market["date"], errors="coerce").dropna().dt.normalize()
    market_dates = market_dates[market_dates.le(as_of)]
    if market_dates.empty:
        raise ValueError(f"No cached TWSE trading dates are available through {as_of.date()}")
    signal_date = market_dates.max()
    membership_dates = market_dates[market_dates.ge(signal_date - pd.Timedelta(days=180))]
    membership = build_monthly_top_n_membership(
        membership_dates,
        top_n=args.top_n,
        rank_metric="volume",
        lookback_days=args.lookback_days,
        sleep_sec=0,
        completed_periods_only=True,
    )
    pool = membership[membership["date"].eq(signal_date)].copy()
    if len(pool) != args.top_n:
        raise ValueError(f"Expected {args.top_n} monthly Top-N symbols on {signal_date.date()}, found {len(pool)}")
    symbols = pool["symbol"].astype(str).tolist()

    result = run_shared_common_model_core(
        base_config=config,
        stock_list=pd.DataFrame({"symbol": symbols}),
        symbols=symbols,
        context_name="PAPER_TRADING_MONTHLY_24M_FROZEN",
    )
    combined = result["combined_data"].copy()
    dates = pd.to_datetime(combined["date"], errors="coerce")
    metadata = {
        "context_name": "PAPER_TRADING_MONTHLY_24M_FROZEN",
        "data_as_of": as_of.strftime("%Y-%m-%d"),
        "configured_history_years": 2,
        "signal_date": signal_date.strftime("%Y-%m-%d"),
        "training_pool_selection_date": str(pool["selection_date"].iloc[0]),
        "training_pool_rebalance_frequency": "monthly",
        "training_pool_rank_metric": "volume",
        "training_symbols": symbols,
        "combined_date_min": str(dates.min().date()),
        "combined_date_max": str(dates.max().date()),
        "combined_rows": int(len(combined)),
        "safety_target": result["safety_target_col"],
        "return_target": result["return_target_col"],
    }
    bundle = {
        "models": {"safety": result["safety_model"], "return": result["return_model"]},
        "feature_cols": {
            "safety": result["safety_feature_cols"],
            "return": result["return_feature_cols"],
        },
        "training_metadata": metadata,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"Saved frozen bundle: {output}")
    print(f"SHA-256: {checksum}")
    print(metadata)


if __name__ == "__main__":
    main()
