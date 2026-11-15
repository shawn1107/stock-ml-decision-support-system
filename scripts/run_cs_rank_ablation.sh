#!/bin/zsh
set -euo pipefail

# Controlled ablations for the daily-top30-universe branch. Every case uses
# the same frozen market-data cutoff and portfolio evaluation interval.
PROJECT_DIR="/Users/caoxuanyu/Projects/stock-ml-decision-support-system"
RESULT_DIR="$PROJECT_DIR/reports/cs_rank_ablation_20261114"
PYTHON="/usr/local/bin/python3"

mkdir -p "$RESULT_DIR"
cd "$PROJECT_DIR"

common=(
  --mode backtest
  --market TWSE
  --symbol ALL
  --top-n 30
  --daily-top30-universe
  --daily-top30-lookback-days 20
  --as-of 2026-10-25
  --shared-raw-cache-dir /Users/caoxuanyu/Projects/twse-regime-model/data/raw
  --feature-set selected_v2
  --model-type extra_trees
  --model-profile medium
  --diagnostic-scope common
  --display-mode presentation
  --target-col target_safety_10d_cs_rank
  --purge-days 10
  --backtest-start-date 2025-02-03
  --backtest-end-date 2026-10-07
)

run_case() {
  local label="$1"
  shift
  local marker="$RESULT_DIR/${label}.done"
  if [[ -f "$marker" ]]; then
    print "[SKIP] $label already completed"
    return
  fi
  print "[START] $label $(date '+%Y-%m-%d %H:%M:%S')"
  "$PYTHON" -u Pipeline_clean.py "${common[@]}" "$@" \
    > "$RESULT_DIR/${label}.log" 2>&1
  local equity
  local trades
  equity=$(ls -t output/TWSE_daily_*_portfolio_*_equity_curve.csv | head -1)
  trades=${equity/_equity_curve.csv/_trade_log.csv}
  cp "$equity" "$RESULT_DIR/${label}_equity_curve.csv"
  cp "$trades" "$RESULT_DIR/${label}_trade_log.csv"
  print "[DONE] $label $(date '+%Y-%m-%d %H:%M:%S')" > "$marker"
}

# Baseline is archived before this runner starts. The first block changes one
# labelled factor; the final block tests only pre-selected interactions.
run_case turnover_quarterly_cs_rank --daily-top30-rank-metric turnover --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank
run_case volume_daily_cs_rank --daily-top30-rank-metric volume --daily-top30-rebalance-frequency daily --safety-target-mode cs_rank
run_case volume_monthly_cs_rank --daily-top30-rank-metric volume --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank
run_case volume_quarterly_q90 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode mae_quantile_90
run_case volume_quarterly_rolling12 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --rolling-train-months 12
run_case volume_quarterly_rolling24 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --rolling-train-months 24
run_case volume_quarterly_rolling36 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --rolling-train-months 36
run_case volume_quarterly_unadjusted_price --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --no-price-adjust

# Interaction checks selected from the completed single-factor results.
run_case volume_monthly_rolling24 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank --rolling-train-months 24
run_case volume_monthly_rolling12 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank --rolling-train-months 12
run_case volume_daily_rolling24 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency daily --safety-target-mode cs_rank --rolling-train-months 24
run_case turnover_monthly_cs_rank --daily-top30-rank-metric turnover --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank
