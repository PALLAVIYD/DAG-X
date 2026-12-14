#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-smoke}"
if [[ "$MODE" != "smoke" && "$MODE" != "full" ]]; then
  echo "Usage: ./reproduce.sh [smoke|full]"
  exit 1
fi

echo "Running DAG-X experiments in '${MODE}' mode..."
python -m experiments.run_all --config "experiments/configs/${MODE}.json"
python -m experiments.make_tables
python -m experiments.make_figures
echo "Done. Results in results/, tables in experiments/tables/, figures in figures/."
