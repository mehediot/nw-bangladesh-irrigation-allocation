set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python checks/integrity.py > verification/integrity.log
python checks/economic_inputs.py
python checks/forecast_inference.py > verification/inference.log
python checks/land_accounting_independent_check.py > verification/land.json
python checks/groundwater_sensitivity_independent_check.py . > verification/groundwater.log
python checks/independent_check.py . >verification/independent.log 2>&1
python checks/food_energy_independent_check.py >verification/food.log 2>&1
python checks/supplementary.py > verification/supplement.log
