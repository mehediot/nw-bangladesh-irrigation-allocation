#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python checks/integrity.py
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/generated" "$tmp/verification"
cp -R forecast_inputs/{climate,forecasts,hindcast,scarcity_index} publication/results/{decision,extensions} "$tmp/generated/"
cp -R checks scripts inputs source_inputs_original publication forecast_inputs evidence docs SHA256SUMS "$tmp/"
cd "$tmp"
python scripts/07_tables.py --generated-dir generated --output-dir generated/tables
python scripts/09_supplementary_table_s1.py
python checks/forecast_inference.py
python checks/publication.py
