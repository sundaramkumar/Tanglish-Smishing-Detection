#!/usr/bin/env bash
# MuRIL transformer baseline. Separate from run_all.sh; does not change its results.
#   bash run_muril.sh            full run (17 fine-tuning runs)
#   bash run_muril.sh --quick    fast check: 1 CV fold, 1 epoch
# Any extra options are passed on, e.g.  bash run_muril.sh --benign-csv data/benign_tanglish.csv
set -euo pipefail
cd "$(dirname "$0")"
[ -f results/audit_rows.csv ] || python3 src/audit.py
[ -f results/tanglish_ham_alignment.csv ] || python3 src/align_translations.py
python3 src/muril_experiments.py "$@"
