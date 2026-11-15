#!/bin/zsh
set -euo pipefail

PROJECT_DIR="/Users/caoxuanyu/Projects/stock-ml-decision-support-system"
LOG_DIR="$PROJECT_DIR/output/paper_trading/logs"

mkdir -p "$LOG_DIR"
cd "$PROJECT_DIR"

exec /usr/local/bin/python3 Pipeline_clean.py \
  --mode paper \
  --market TWSE \
  --symbol ALL \
  --top-n 30 \
  --paper-action run \
  --paper-start-date 2026-10-12 \
  --paper-initial-capital 1000000 \
  --paper-top30-rank-metric volume \
  --paper-top30-rebalance-frequency quarterly \
  --paper-top30-lookback-days 20 \
  --feature-set selected_v2 \
  --model-type extra_trees \
  --model-profile medium \
  --diagnostic-scope common \
  --display-mode presentation \
  --target-col target_safety_10d_cs_rank
