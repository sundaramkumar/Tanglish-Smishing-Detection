#!/usr/bin/env bash
# Experiments 4-6: false-positive rates on benign Tanglish (translations of UCI ham).
# Separate from run_all.sh; does not change its results. Takes about 8 minutes.
set -euo pipefail
cd "$(dirname "$0")"
[ -f results/audit_rows.csv ] || python3 src/audit.py
python3 src/align_translations.py
python3 src/benign_experiments.py
python3 src/make_figure2.py
