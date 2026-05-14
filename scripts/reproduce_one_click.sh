#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN_ID="$(date +"%Y%m%d-%H%M%S")"
LOG_DIR="$ROOT_DIR/logs/$RUN_ID"
mkdir -p "$LOG_DIR"

run_stage() {
  local name="$1"
  local cmd="$2"
  echo "[RUN] $name"
  eval "$cmd" > "$LOG_DIR/$name.log" 2>&1
  echo "[OK]  $name"
}

run_stage "preprocess" "cd '$ROOT_DIR' && python3 scripts/pipeline/stage_preprocess.py"
run_stage "analysis" "cd '$ROOT_DIR' && python3 scripts/pipeline/stage_analysis.py"
run_stage "figures" "cd '$ROOT_DIR' && python3 scripts/pipeline/stage_figures.py"

echo "Reproduction run completed. Logs: $LOG_DIR"

