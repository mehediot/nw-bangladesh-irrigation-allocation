#!/usr/bin/env python3
"""Independent re-computation of the groundwater-return-flow proxy tables S21 and S22.

This script intentionally re-implements the district LP from raw area/yield inputs rather than
importing functions from scripts/06_allocation_scenarios.py. It verifies the arithmetic and
optimisation outputs in generated/tables/TableS21_depletion_budget.csv and
TableS22_awd_depletion.csv. It does NOT validate the hydrological appropriateness of applying
a Rajshahi return-flow fraction directly to NIR coefficients; that is a modelling assumption
requiring cautious interpretation.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
I, G = ROOT / "inputs", ROOT / "generated"
panel = pd.read_csv(I / "analysis_panel_full.csv")
baseline = pd.read_csv(G / "hindcast" / "09_baseline_coefficients.csv")
maize = pd.read_csv(I / "maize_rabi_16districts_2015_2025.csv")
forecast = pd.read_csv(G / "forecasts" / "decision_time_forecasts.csv")

DISTRICTS = sorted(panel.district.unique())
CROPS = ["Boro Rice", "Wheat", "Potato", "Maize"]
NIR = np.array([676.0, 283.0, 376.5, 354.0])
KCAL = np.array([3450.0, 3440.0, 554.4, 3440.0])
BASE_YEARS = [2023, 2024, 2025]

areas, caps, yields = {}, {}, {}
forecast_mean = forecast.groupby(["district", "crop"]).EN_cutoff2.mean()
for d in DISTRICTS:
    a = np.r_[
        baseline[baseline.district == d].set_index("crop").loc[CROPS[:3]].area0.to_numpy(),
        maize[(maize.district == d) & maize.year_end.isin(BASE_YEARS)].area_ha.mean(),
    ]
    hist = np.r_[
        panel[panel.district == d].groupby("crop").area_ha.max().reindex(CROPS[:3]).to_numpy(),
        maize[maize.district == d].area_ha.max(),
    ]
    areas[d] = a
    caps[d] = np.maximum(hist, a)
    yields[d] = np.array([forecast_mean.loc[(d, c)] for c in CROPS])

TOTAL_LAND = sum(a.sum() for a in areas.values())
BASELINE_ENERGY = sum(
    1000.0 * areas[d] @ (yields[d] * KCAL) for d in DISTRICTS
) / 1e12

def lp_min_fallow(d, rho, use_coef, budget_coef=None, boro_floor=0.8):
    a, cap = areas[d], caps[d]
    land = float(a.sum())
    budget_coef = use_coef if budget_coef is None else budget_coef
    water = 10.0 * use_coef
    baseline_water = 10.0 * budget_coef
    result = linprog(
        np.r_[np.zeros(4), 1.0],
        A_ub=[np.r_[water, 0.0]],
        b_ub=[rho * float(a @ baseline_water)],
        A_eq=[np.ones(5)],
        b_eq=[land],
        bounds=[(boro_floor * a[0], cap[0])]
        + [(0.0, cap[j]) for j in range(1, 4)]
        + [(0.0, None)],
        method="highs",
    )
    return None if result.status != 0 else float(result.x[4])

def lp_energy(d, rho, use_coef, budget_coef=None, fallow_cap=None, boro_floor=0.8):
    a, cap = areas[d], caps[d]
    land = float(a.sum())
    budget_coef = use_coef if budget_coef is None else budget_coef
    water = 10.0 * use_coef
    baseline_water = 10.0 * budget_coef
    aub = [np.r_[water, 0.0]]
    bub = [rho * float(a @ baseline_water)]
    if fallow_cap is not None:
        aub.append(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
        bub.append(fallow_cap * (1.0 + 1e-9) + 1e-6)
    result = linprog(
        -np.r_[1000.0 * yields[d] * KCAL, 0.0],
        A_ub=aub,
        b_ub=bub,
        A_eq=[np.ones(5)],
        b_eq=[land],
        bounds=[(boro_floor * a[0], cap[0])]
        + [(0.0, cap[j]) for j in range(1, 4)]
        + [(0.0, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"{d}: {result.message}")
    return float(result.x[4]), -float(result.fun) / 1e12

def regional_pool(rho):
    nvar, n = 5, 5 * len(DISTRICTS)
    water_row = np.zeros(n)
    land_rows, land_rhs, bounds = [], [], []
    total_baseline_water = 0.0
    fallow_objective = np.zeros(n)
    for i, d in enumerate(DISTRICTS):
        a, cap = areas[d], caps[d]
        water_row[i*nvar:i*nvar+4] = 10.0 * NIR
        total_baseline_water += float(a @ (10.0 * NIR))
        eq = np.zeros(n)
        eq[i*nvar:(i+1)*nvar] = 1.0
        land_rows.append(eq)
        land_rhs.append(float(a.sum()))
        bounds += [(0.8*a[0], cap[0])] + [(0.0, cap[j]) for j in range(1,4)] + [(0.0,None)]
        fallow_objective[i*nvar+4] = 1.0
    first = linprog(
        fallow_objective, A_ub=[water_row], b_ub=[rho*total_baseline_water],
        A_eq=land_rows, b_eq=land_rhs, bounds=bounds, method="highs"
    )
    if not first.success:
        raise RuntimeError(first.message)
    ustar = float(first.fun)
    energy_objective = np.zeros(n)
    fallow_row = np.zeros(n)
    for i, d in enumerate(DISTRICTS):
        energy_objective[i*nvar:i*nvar+4] = -1000.0 * yields[d] * KCAL
        fallow_row[i*nvar+4] = 1.0
    second = linprog(
        energy_objective,
        A_ub=[water_row, fallow_row],
        b_ub=[rho*total_baseline_water, ustar*(1.0+1e-9)+1e-6],
        A_eq=land_rows, b_eq=land_rhs, bounds=bounds, method="highs"
    )
    if not second.success:
        raise RuntimeError(second.message)
    return ustar, -float(second.fun)/1e12

def close(a, b, tol=1e-7):
    return bool(np.isclose(float(a), float(b), atol=tol, rtol=1e-9))

checks = []
def record(name, passed, detail=""):
    checks.append(bool(passed))
    print(("PASS " if passed else "FAIL ") + name + (f" — {detail}" if detail else ""))

# Recompute district-budget Table S21 rows.
s21_expected = []
for r in (0.0, 0.165, 0.33):
    coef = NIR * np.array([1.0-r, 1.0, 1.0, 1.0])
    shares = [areas[d][0]*coef[0]/float(areas[d]@coef) for d in DISTRICTS]
    for rho in (0.8, 0.9):
        mf = [lp_min_fallow(d, rho, coef) for d in DISTRICTS]
        full = [lp_min_fallow(d, rho, coef, boro_floor=1.0) for d in DISTRICTS]
        energy = sum(
            lp_energy(d, rho, coef, fallow_cap=u)[1]
            for d, u in zip(DISTRICTS, mf)
        )
        s21_expected.append({
            "budget": "district budgets",
            "boro_return_share": r,
            "boro_coefficient_mm": NIR[0]*(1.0-r),
            "budget_ratio": rho,
            "boro_share_of_demand_median": np.median(shares),
            "districts_full_boro_infeasible": sum(u is None for u in full),
            "min_fallow_pct": 100.0*sum(mf)/TOTAL_LAND,
            "min_fallow_thousand_ha": sum(mf)/1000.0,
            "least_fallow_food_energy_pct_of_baseline": 100.0*energy/BASELINE_ENERGY,
        })

for rho in (0.8, 0.9):
    u, energy = regional_pool(rho)
    s21_expected.append({
        "budget": "one regional budget",
        "boro_return_share": np.nan,
        "boro_coefficient_mm": NIR[0],
        "budget_ratio": rho,
        "boro_share_of_demand_median": np.nan,
        "districts_full_boro_infeasible": np.nan,
        "min_fallow_pct": 100.0*u/TOTAL_LAND,
        "min_fallow_thousand_ha": u/1000.0,
        "least_fallow_food_energy_pct_of_baseline": 100.0*energy/BASELINE_ENERGY,
    })

s21 = pd.read_csv(G/"tables"/"TableS21_depletion_budget.csv")
s21e = pd.DataFrame(s21_expected)
cols21 = ["boro_coefficient_mm","boro_share_of_demand_median","min_fallow_pct",
          "min_fallow_thousand_ha","least_fallow_food_energy_pct_of_baseline"]
for _, row in s21.iterrows():
    match = s21e[(s21e.budget == row.budget) & (s21e.budget_ratio == row.budget_ratio)]
    if pd.isna(row.boro_return_share):
        match = match[match.boro_return_share.isna()]
    else:
        match = match[np.isclose(match.boro_return_share, row.boro_return_share)]
    ok = len(match)==1 and all(
        (pd.isna(row[c]) and pd.isna(match.iloc[0][c])) or close(row[c],match.iloc[0][c])
        for c in cols21
    )
    record(f"Table S21 row {row.budget}, r={row.boro_return_share}, rho={row.budget_ratio}", ok)

# Recompute Table S22 AWD x return-flow proxy grid.
s22_expected = []
for q in (0.0, 0.33, 0.67, 1.0):
    for phi in (0.5, 1.0):
        saving = 0.20
        budget_coef = NIR * np.array([1.0-0.33,1.0,1.0,1.0])
        use_coef = NIR * np.array([1.0-0.33-phi*saving*(1.0-q),1.0,1.0,1.0])
        mf = [lp_min_fallow(d,0.8,use_coef,budget_coef) for d in DISTRICTS]
        energy = sum(
            lp_energy(d,0.8,use_coef,budget_coef,u)[1]
            for d,u in zip(DISTRICTS,mf)
        )
        s22_expected.append({
            "budget_ratio":0.8, "boro_return_share":0.33, "awd_saving":saving,
            "awd_adoption_share":phi, "share_of_saving_that_would_have_returned":q,
            "min_fallow_pct":100.0*sum(mf)/TOTAL_LAND,
            "min_fallow_thousand_ha":sum(mf)/1000.0,
            "least_fallow_food_energy_pct_of_baseline":100.0*energy/BASELINE_ENERGY,
        })

s22 = pd.read_csv(G/"tables"/"TableS22_awd_depletion.csv")
s22e = pd.DataFrame(s22_expected)
cols22 = ["min_fallow_pct","min_fallow_thousand_ha","least_fallow_food_energy_pct_of_baseline"]
for _, row in s22.iterrows():
    match=s22e[np.isclose(s22e.awd_adoption_share,row.awd_adoption_share) &
               np.isclose(s22e.share_of_saving_that_would_have_returned,row.share_of_saving_that_would_have_returned)]
    ok=len(match)==1 and all(close(row[c],match.iloc[0][c]) for c in cols22)
    record(f"Table S22 adoption={row.awd_adoption_share}, q={row.share_of_saving_that_would_have_returned}",ok)

# Conceptual identities encoded by the scenario tables.
s21_r0=s21[(s21.budget=="district budgets") & (s21.boro_return_share==0)]
s21_r33=s21[(s21.budget=="district budgets") & (s21.boro_return_share==0.33) & (s21.budget_ratio==0.8)]
s22_q1=s22[np.isclose(s22.share_of_saving_that_would_have_returned,1.0)]
record("S21 r=0 baseline coefficient equals 676 mm", np.allclose(s21_r0.boro_coefficient_mm,676.0))
record("S22 q=1 gives no additional AWD depletion saving", np.allclose(
    s22_q1.min_fallow_pct.to_numpy(), np.repeat(float(s21_r33.min_fallow_pct.iloc[0]),2), atol=1e-7
))

print(f"\n{sum(checks)}/{len(checks)} groundwater sensitivity checks passed.")
if not all(checks):
    raise SystemExit(1)
