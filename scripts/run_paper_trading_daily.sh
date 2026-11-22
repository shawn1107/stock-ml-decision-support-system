#!/bin/zsh
set -euo pipefail

PROJECT_DIR="/Users/caoxuanyu/Projects/stock-ml-decision-support-system"
PAPER_OUTPUT_DIR="$PROJECT_DIR/output/frozen_replay_20261013_monthly_24m"
LOG_DIR="$PAPER_OUTPUT_DIR/paper_trading/logs"

mkdir -p "$LOG_DIR"
cd "$PROJECT_DIR"

# Build the referenced bundle reproducibly with:
# python scripts/train_frozen_monthly_24m_model.py --as-of 2026-10-12
# This frozen replay is intentionally bounded; after the requested end date,
# leave the archived virtual account unchanged.
if [[ "$(date +%F)" > "2026-12-02" ]]; then
  exit 0
fi

exec /usr/local/bin/python3 Pipeline_clean.py \
  --mode paper \
  --market TWSE \
  --symbol ALL \
  --top-n 30 \
  --paper-action run \
  --paper-output-dir "$PAPER_OUTPUT_DIR" \
  --paper-start-date 2026-10-12 \
  --paper-initial-capital 1000000 \
  --paper-top30-rank-metric volume \
  --paper-top30-rebalance-frequency monthly \
  --paper-top30-lookback-days 20 \
  --paper-model-bundle-path models/TWSE_common_model_bundle_20261012_monthly_24m_frozen.joblib \
  --feature-set selected_v2 \
  --model-type extra_trees \
  --model-profile medium \
  --diagnostic-scope common \
  --display-mode presentation \
  --target-col target_safety_10d_cs_rank
