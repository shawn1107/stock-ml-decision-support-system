#!/bin/zsh
set -euo pipefail

PROJECT_DIR="/Users/caoxuanyu/Projects/stock-ml-decision-support-system"
RESULT_DIR="$PROJECT_DIR/reports/cs_rank_ablation_20261114"
cd "$PROJECT_DIR"

exec /usr/local/bin/python3 -u Pipeline_clean.py \
  --mode backtest --market TWSE --symbol ALL --top-n 30 \
  --daily-top30-universe --daily-top30-rank-metric volume \
  --daily-top30-rebalance-frequency quarterly --daily-top30-lookback-days 20 \
  --as-of 2026-10-25 \
  --shared-raw-cache-dir /Users/caoxuanyu/Projects/twse-regime-model/data/raw \
  --feature-set selected_v2 --model-type extra_trees --model-profile medium \
  --diagnostic-scope common --display-mode presentation \
  --target-col target_safety_10d_cs_rank --safety-target-mode cs_rank \
  --purge-days 10 --backtest-start-date 2025-02-03 --backtest-end-date 2026-10-07 \
  --optimize-score-weights --optimization-tuning-folds 8 \
  > "$RESULT_DIR/de_cs_rank.log" 2>&1
