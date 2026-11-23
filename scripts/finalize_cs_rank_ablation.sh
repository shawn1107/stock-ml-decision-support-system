#!/usr/bin/env zsh
set -euo pipefail

# Backward-compatible entry point for the old launchctl-based workflow.
# The unified runner is now self-contained and optionally includes DE.
SCRIPT_DIR="${0:A:h}"
exec "$SCRIPT_DIR/run_cs_rank_ablation.sh" --with-de "$@"
