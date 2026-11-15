#!/bin/zsh
set -euo pipefail

PROJECT_DIR="/Users/caoxuanyu/Projects/stock-ml-decision-support-system"
RESULT_DIR="$PROJECT_DIR/reports/cs_rank_ablation_20261114"
LABEL="com.caoxuanyu.cs-rank-ablation"
cd "$PROJECT_DIR"

while true; do
  completed=$(find "$RESULT_DIR" -maxdepth 1 -name '*.done' -type f | wc -l | tr -d ' ')
  if [[ "$completed" -ge 9 ]]; then
    break
  fi
  if ! launchctl print "gui/$(id -u)/$LABEL" 2>/dev/null | grep -q 'state = running'; then
    print "Base experiment queue stopped before all cases completed ($completed/9)." >&2
    exit 1
  fi
  sleep 60
done

common=(
  --mode backtest --market TWSE --symbol ALL --top-n 30
  --daily-top30-universe --daily-top30-rank-metric volume
  --daily-top30-rebalance-frequency quarterly --daily-top30-lookback-days 20
  --as-of 2026-10-25
  --shared-raw-cache-dir /Users/caoxuanyu/Projects/twse-regime-model/data/raw
  --feature-set selected_v2 --model-type extra_trees --model-profile medium
  --diagnostic-scope common --display-mode presentation
  --target-col target_safety_10d_cs_rank --safety-target-mode cs_rank
  --purge-days 10 --backtest-start-date 2025-02-03 --backtest-end-date 2026-10-07
)

/usr/local/bin/python3 -u Pipeline_clean.py "${common[@]}" \
  --optimize-score-weights --optimization-tuning-folds 8 \
  > "$RESULT_DIR/de_cs_rank.log" 2>&1

summary=$(ls -t output/optimization/de_score_weights_*_summary.json | head -1)
cp "$summary" "$RESULT_DIR/de_cs_rank_summary.json"
/usr/local/bin/python3 scripts/generate_cs_rank_ablation_report.py
