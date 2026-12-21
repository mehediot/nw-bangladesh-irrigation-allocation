set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
runstage(){ python -u scripts/"$1"*.py --input-dir inputs --generated-dir generated --output-dir generated/"$2" > verification/"$1".log 2>&1; }
mkdir -p verification generated
python checks/integrity.py
for folder in climate hindcast forecasts scarcity_index; do cp -r forecast_inputs/"$folder" generated/; done
runstage 05 decision &
pid=$!
runstage 06 extensions
wait $pid
python scripts/07_tables.py --generated-dir generated --output-dir generated/tables >verification/07.log 2>&1
runstage 08 figures
python scripts/09_supplementary_table_s1.py >verification/09.log 2>&1
