#!/usr/bin/env python3
"""Independent food-energy and unit-consistency audit.

Run from any directory:
    python checks/food_energy_independent_check.py
Dependencies: numpy, pandas.
"""
from pathlib import Path
import re, subprocess, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
econ = pd.read_csv(ROOT/"inputs/crop_economics_scenarios.csv").set_index(["crop","item"]).value
source = (ROOT/"scripts/06_allocation_scenarios.py").read_text(encoding="utf-8")
table3 = pd.read_csv(ROOT/"generated/tables/Table3_plans.csv")
ext29 = pd.read_csv(ROOT/"generated/extensions/ext_29_low_water_crops.csv")

checks = {}
def add(name, ok, detail=""):
    checks[name] = (bool(ok), str(detail))

# Independent conversions from Food Composition Table for Bangladesh (2013).
fct = {
    "Boro Rice": 345.0 * 10.0 * 1.00,          # 01_0025, rice, white/polished/milled, raw
    "Wheat": 344.0 * 10.0 * 1.00,              # 01_0033, wheat whole, raw
    "Potato": 66.0 * 10.0 * 0.84,              # 05_0005, Diamond potato, raw, edible portion 0.84
    "Maize": 344.0 * 10.0 * 1.00,              # 01_0005, yellow maize, dried, raw
    "Lentil": 317.0 * 10.0 * float(econ[("Lentil","dal_per_grain")]),
    "Mustard": 900.0 * 10.0 * float(econ[("Mustard","oil_per_seed")]),
}
expected = np.array([fct["Boro Rice"],fct["Wheat"],fct["Potato"],fct["Maize"]])
# Check the constants used by the production code.
kcal_match = re.search(r"KCAL\s*=\s*np\.array\(\[([^\]]+)\]\)", source)
assert kcal_match, "Could not locate KCAL array in model script"
kcal_code = np.array([float(x.strip()) for x in kcal_match.group(1).split(",")])
kcal_a_match = re.search(r"KCAL_A\s*=\s*np\.r_\[KCAL,\s*([0-9.]+)\]", source)
assert kcal_a_match, "Could not locate KCAL_A extension"
kcal_a = np.r_[kcal_code, float(kcal_a_match.group(1))]
add("Four-crop coefficients match independent FCT conversions",
    np.allclose(kcal_a, expected, atol=1e-10),
    f"Code={kcal_a.tolist()}; independently derived={expected.tolist()}")

# Check six-crop formulas from the model source.
six_lentil = 3170.0 * float(econ[("Lentil","dal_per_grain")])
six_mustard = 9000.0 * float(econ[("Mustard","oil_per_seed")])
kcal6_match = re.search(
    r"KCAL6\s*=\s*np\.r_\[\s*KCAL_A,\s*3170\.0\s*\*\s*float\(econ\[\(\"Lentil\",\s*\"dal_per_grain\"\)\]\),\s*9000\.0\s*\*\s*float\(econ\[\(\"Mustard\",\s*\"oil_per_seed\"\)\]\)",
    source, re.S
)
add("Lentil coefficient equals 2,298.25 kcal/kg grain",
    abs(six_lentil-2298.25)<1e-10, f"{six_lentil:.5f}")
add("Mustard coefficient equals 3,150 kcal/kg seed (oil-equivalent upper bound)",
    abs(six_mustard-3150.0)<1e-10, f"{six_mustard:.5f}")
add("Six-crop coefficient formula is present in model",
    kcal6_match is not None, "KCAL6 uses dal recovery for lentil and seed-fat fraction for mustard")

# Boro conversion is used for paddy-priced gross margin, not food-energy conversion.
mill = float(econ[("Boro Rice","paddy_to_husked_rice")])
to_sold = re.search(r"to_sold_kg\s*=\s*np\.array\(\[1000\s*/\s*MILL", source)
add("Boro paddy-to-husked conversion is 0.65",
    abs(mill-0.65)<1e-12, f"MILL={mill}")
add("Boro gross-margin conversion uses inverse milling recovery",
    to_sold is not None and abs(1000/mill-1538.4615384615383)<1e-9,
    "1 tonne of BBS husked-rice yield is converted to paddy-equivalent kg for paddy-based prices/costs")
add("Food-energy coefficient is not divided by 0.65",
    "KCAL = np.array([3450.0, 3440.0, 554.4])" in source,
    "BBS yield is already reported as husked rice; applying the paddy conversion again would double-adjust energy")

# Recompute the four-crop Table 3 food energy from production (Mt).
recalc = (table3.boro_Mt*3.450 + table3.wheat_Mt*3.440
          + table3.potato_Mt*0.5544 + table3.maize_Mt*3.440)
max_gap = float(np.max(np.abs(recalc-table3.food_energy_trillion_kcal)))
add("Table 3 food energy independently recomputed from crop production",
    max_gap < 1e-10, f"{len(table3)} plans; maximum gap={max_gap:.3e} trillion kcal")

# The six-crop reference table contains 144 cases; existing full independent check re-solves them.
add("Six-crop scenario table has 144 cases",
    len(ext29)==144 and np.isfinite(ext29.food_energy_trillion_kcal).all(),
    f"{len(ext29)} cases; all food-energy values finite")

# Run the existing 44-check independent re-solver, which recomputes all 144 six-crop plans.
run = subprocess.run(
    [sys.executable, str(ROOT/"checks/independent_check.py"), str(ROOT)],
    cwd=ROOT, capture_output=True, text=True
)
all_pass = run.returncode == 0 and "ALL PASS" in run.stdout
pass_lines = [x for x in run.stdout.splitlines() if x.startswith("PASS ")]
add("Existing full independent model validation", all_pass,
    f"{len(pass_lines)} PASS lines; six-crop 144-plan re-solve included")
if not all(v[0] for v in checks.values()):
    for k,v in checks.items():
        print(("PASS " if v[0] else "FAIL ")+k+" "+v[1])
    raise SystemExit(1)
for k,v in checks.items():
    print("PASS "+k+" "+v[1])
print(f"ALL PASS ({len(checks)} food-energy checks; {len(pass_lines)} existing independent checks)")
