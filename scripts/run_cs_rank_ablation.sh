#!/usr/bin/env zsh
set -euo pipefail

# Run every controlled Top-30 ablation from a clean checkout. Results are
# resumable: a successful case creates RESULT_DIR/<label>.done.
PROJECT_DIR="${0:A:h:h}"
PYTHON="${PYTHON:-python3}"
CACHE_DIR="$PROJECT_DIR/data/raw"
RESULT_DIR="$PROJECT_DIR/reports/cs_rank_ablation"
REPORT_PATH="$PROJECT_DIR/reports/cs_rank_controlled_ablation_report.md"
WITH_DE=false
DRY_RUN=false

usage() {
  cat <<'EOF'
Usage:
  zsh scripts/run_cs_rank_ablation.sh [options]

Options:
  --shared-raw-cache-dir PATH  Read-only TWSE raw-data cache used by --as-of.
  --result-dir PATH            Directory for resumable logs and CSV outputs.
  --report PATH                Markdown report destination.
  --with-de                    Also run the separate DE outer-OOS experiment.
  --dry-run                    Print the configuration without starting backtests.
  -h, --help                   Show this help.

The cache must contain TWSE_TAIEX_raw.csv and the daily market snapshots used
by the historical Top-30 universe. Downloading or refreshing that data is
intentionally outside this script so every run keeps the stated data cutoff.
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --shared-raw-cache-dir)
      CACHE_DIR="$2"
      shift 2
      ;;
    --result-dir)
      RESULT_DIR="$2"
      shift 2
      ;;
    --report)
      REPORT_PATH="$2"
      shift 2
      ;;
    --with-de)
      WITH_DE=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      print -u2 "Unknown option: $1"
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CACHE_DIR/TWSE_TAIEX_raw.csv" ]]; then
  print -u2 "Missing TWSE cache: $CACHE_DIR/TWSE_TAIEX_raw.csv"
  print -u2 "Pass --shared-raw-cache-dir PATH to a prepared read-only cache."
  exit 2
fi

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
  --shared-raw-cache-dir "$CACHE_DIR"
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
  if [[ "$DRY_RUN" == true ]]; then
    print "[DRY RUN] $label: $PYTHON -u Pipeline_clean.py ${common[*]} $*"
    return
  fi
  print "[START] $label $(date '+%Y-%m-%d %H:%M:%S')"
  "$PYTHON" -u Pipeline_clean.py "${common[@]}" "$@" > "$RESULT_DIR/${label}.log" 2>&1
  local equity=(output/TWSE_daily_*_portfolio_*_equity_curve.csv(N.om[1]))
  if (( ${#equity} != 1 )); then
    print -u2 "No equity curve was created for $label"
    exit 1
  fi
  local trades="${equity[1]/_equity_curve.csv/_trade_log.csv}"
  if [[ ! -f "$trades" ]]; then
    print -u2 "No trade log was created for $label"
    exit 1
  fi
  cp "$equity[1]" "$RESULT_DIR/${label}_equity_curve.csv"
  cp "$trades" "$RESULT_DIR/${label}_trade_log.csv"
  print "[DONE] $label $(date '+%Y-%m-%d %H:%M:%S')" > "$marker"
}

run_case volume_quarterly_cs_rank_expanding --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank
run_case turnover_quarterly_cs_rank --daily-top30-rank-metric turnover --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank
run_case volume_daily_cs_rank --daily-top30-rank-metric volume --daily-top30-rebalance-frequency daily --safety-target-mode cs_rank
run_case volume_monthly_cs_rank --daily-top30-rank-metric volume --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank
run_case volume_quarterly_q90 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode mae_quantile_90
run_case volume_quarterly_rolling12 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --rolling-train-months 12
run_case volume_quarterly_rolling24 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --rolling-train-months 24
run_case volume_quarterly_rolling36 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --rolling-train-months 36
run_case volume_quarterly_unadjusted_price --daily-top30-rank-metric volume --daily-top30-rebalance-frequency quarterly --safety-target-mode cs_rank --no-price-adjust
run_case volume_monthly_cs_rank_history24m --daily-top30-rank-metric volume --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank --history-start-date 2022-08-24 --oos-start-date 2024-09-25
run_case volume_monthly_rolling24 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank --rolling-train-months 24
run_case volume_monthly_rolling12 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank --rolling-train-months 12
run_case volume_daily_rolling24 --daily-top30-rank-metric volume --daily-top30-rebalance-frequency daily --safety-target-mode cs_rank --rolling-train-months 24
run_case turnover_monthly_cs_rank --daily-top30-rank-metric turnover --daily-top30-rebalance-frequency monthly --safety-target-mode cs_rank

if [[ "$WITH_DE" == true && "$DRY_RUN" == false ]]; then
  print "[START] de_cs_rank $(date '+%Y-%m-%d %H:%M:%S')"
  "$PYTHON" -u Pipeline_clean.py "${common[@]}" \
    --daily-top30-rank-metric volume \
    --daily-top30-rebalance-frequency quarterly \
    --safety-target-mode cs_rank \
    --optimize-score-weights \
    --optimization-tuning-folds 8 \
    > "$RESULT_DIR/de_cs_rank.log" 2>&1
  summary=(output/optimization/de_score_weights_*_summary.json(N.om[1]))
  if (( ${#summary} != 1 )); then
    print -u2 "No DE summary was created"
    exit 1
  fi
  cp "$summary[1]" "$RESULT_DIR/de_cs_rank_summary.json"
  print "[DONE] de_cs_rank $(date '+%Y-%m-%d %H:%M:%S')" > "$RESULT_DIR/de_cs_rank.done"
fi

if [[ "$DRY_RUN" == false ]]; then
  "$PYTHON" scripts/generate_cs_rank_ablation_report.py \
    --results-dir "$RESULT_DIR" \
    --report "$REPORT_PATH"
  print "Completed controlled ablations. Report: $REPORT_PATH"
fi
