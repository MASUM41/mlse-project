#!/usr/bin/env bash
# Finalize: decision table, report, plots, verdicts.
source "$(dirname "$0")/common.sh"
export HF_HUB_DISABLE_XET=1
cd /mnt/c/Users/masum/gujarati-24gb
echo "=== verdicts ==="; python src/verdicts.py 2>&1 | tail -8
echo "=== decision_table ==="; python src/decision_table.py 2>&1 | tail -6
echo "=== report ==="; python src/build_report.py 2>&1 | tail -3
echo "=== plots ==="; python src/plots.py --corpus belebele_flores 2>&1 | tail -3
echo "=== tables ==="; ls -la results/tables/
