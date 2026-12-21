#!/usr/bin/env python3
"""Independent audit: harvested-area accounting and crop allocation.

Run from any working directory:
    python checks/land_accounting_independent_check.py

Uses input data and generated model outputs. Does not modify model inputs or outputs.
Dependencies: pandas, numpy, scipy.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
I = ROOT / "inputs"
E = ROOT / "evidence" / "data_audit"
G = ROOT / "generated"
T = G / "tables"
X = G / "extensions"

panel = pd.read_csv(I / "analysis_panel_full.csv")
maize = pd.read_csv(I / "maize_rabi_16districts_2015_2025.csv")
lowwater = pd.read_csv(I / "lentil_mustard_16districts_2015_2025.csv")
landuse = pd.read_csv(E / "landuse_16districts_2017_2023.csv")
dry = pd.read_csv(E / "dry_season_land_use_2022_23.csv")
table3 = pd.read_csv(T / "Table3_plans.csv")
ext29 = pd.read_csv(X / "ext_29_low_water_crops.csv")
landcheck = pd.read_csv(X / "ext_32_land_accounting_check.csv")

districts = sorted(panel.district.unique())
recent = [2023, 2024, 2025]
crop_order = ["Boro Rice", "Wheat", "Potato", "Maize"]

# Reconstruct the four-crop and six-crop baseline harvested-area pools.
base3 = panel[panel.year_end.isin(recent)].pivot_table(
    index="district", columns="crop", values="area_ha", aggfunc="mean"
)[["Boro Rice", "Wheat", "Potato"]].loc[districts]
base3["Maize"] = maize[maize.year_end.isin(recent)].groupby("district").area_ha.mean().reindex(districts)
base4 = base3[crop_order]
low_base = lowwater[lowwater.year_end.isin(recent)].pivot_table(
    index="district", columns="crop", values="area_ha", aggfunc="mean"
)[["Lentil", "Mustard"]].loc[districts]
base6 = pd.concat([base4, low_base], axis=1)
pool4 = float(base4.to_numpy().sum())
pool6 = float(base6.to_numpy().sum())

checks = {}
def add(name, passed, detail=""):
    checks[name] = {"passed": bool(passed), "detail": str(detail)}

add("Main panel completeness", len(panel) == 528 and panel.district.nunique() == 16
    and panel.groupby(["district", "crop"]).size().eq(11).all()
    and not panel.duplicated(["district", "crop", "year_end"]).any(),
    f"{len(panel)} rows; {panel.district.nunique()} districts")
add("Maize panel completeness", len(maize) == 176 and maize.district.nunique() == 16
    and maize.groupby("district").size().eq(11).all()
    and not maize.duplicated(["district", "year_end"]).any(),
    f"{len(maize)} rows; 16 districts x 11 years")
add("Lentil/mustard panel completeness", len(lowwater) == 352
    and lowwater.district.nunique() == 16
    and lowwater.groupby(["district", "crop"]).size().eq(11).all()
    and not lowwater.duplicated(["district", "crop", "year_end"]).any(),
    f"{len(lowwater)} rows; 16 districts x 2 crops x 11 years")
add("District coverage consistent", set(panel.district) == set(maize.district) == set(lowwater.district),
    "All three crop datasets contain the same 16 districts")
add("Maize acre-hectare conversion within rounding", np.allclose(
    maize.area_ha, maize.area_acre * 0.40468564224, rtol=1e-6, atol=1e-4),
    "Small differences are consistent with stored area rounding")
add("Lentil/mustard acre-hectare conversion", np.allclose(
    lowwater.area_ha, lowwater.area_acre * 0.40468564224, rtol=1e-9, atol=1e-7),
    "Conversion factor 0.40468564224")
add("Baseline reference years", set(panel[panel.year_end.isin(recent)].year_end.unique()) == set(recent)
    and set(maize[maize.year_end.isin(recent)].year_end.unique()) == set(recent)
    and set(lowwater[lowwater.year_end.isin(recent)].year_end.unique()) == set(recent),
    "2023-2025 mean area is used for the baseline")
add("Four-crop pool reproduced", abs(pool4 / 1000 - landcheck.land_pool_thousand_ha.iloc[0]) < 1e-6,
    f"{pool4:,.3f} ha")
add("Six-crop pool reproduced", abs(pool6 / 1000 - ext29.land_pool_thousand_ha.iloc[0]) < 1e-6,
    f"{pool6:,.3f} ha")
share_cols = ["boro_pct_of_land", "wheat_pct_of_land", "potato_pct_of_land",
              "maize_pct_of_land", "fallow_pct_of_land"]
add("Main-model area shares close to 100%", np.allclose(table3[share_cols].sum(axis=1), 100, atol=1e-8),
    f"{len(table3)} Table 3 plans checked")
alloc_cols = ["boro_thousand_ha", "wheat_thousand_ha", "potato_thousand_ha",
              "maize_thousand_ha", "lentil_thousand_ha", "mustard_thousand_ha",
              "fallow_thousand_ha"]
add("All six-crop allocations reconcile to pool", np.allclose(
    ext29[alloc_cols].sum(axis=1), ext29.land_pool_thousand_ha, atol=1e-8),
    f"{len(ext29)} allocation scenarios checked")
add("Table S19 accounting identity", np.allclose(
    landcheck.irrigated_area_with_land_balance_thousand_ha,
    landcheck.irrigated_area_without_land_balance_thousand_ha, atol=1e-8)
    and (landcheck.districts_where_land_balance_binds == 0).all(),
    "Land-balance and no-land-balance cropped-area totals coincide for rho=0.8 and 0.9")
add("Dry-season area components reconcile", np.allclose(
    dry[["three_crops", "rabi_maize", "mustard", "pulses", "onion_garlic_spices",
         "other_field", "rabi_vegetables", "sugarcane"]].sum(axis=1),
    dry.all_dry_season, atol=1e-8),
    "All 16 district rows")
add("Dry-season area exceeds NCA in all 16 districts", (dry.dry_pct_NCA > 100).all(),
    f"Minimum={dry.dry_pct_NCA.min():.2f}%; maximum={dry.dry_pct_NCA.max():.2f}%")

# BBS land-utilisation identities for 2022-23 (units in thousand acres).
lu22 = landuse[landuse.year == "2022-23"]
net_identity = lu22[["single", "double", "triple", "quadruple"]].sum(axis=1)
gross_identity = lu22.single + 2*lu22.double + 3*lu22.triple + 4*lu22.quadruple
add("BBS 2022-23 net-cropped-area identity", np.allclose(lu22.net_cropped, net_identity, atol=0.01),
    "Net cropped area = single + double + triple + quadruple cropped area")
add("BBS 2022-23 gross-cropped-area identity", np.allclose(lu22.gross_cropped, gross_identity, atol=0.01),
    "Gross cropped area = single + 2(double) + 3(triple) + 4(quadruple)")

# Independently re-solve the main model's harvested-area accounting check (Table S19).
nir = np.array([676.0, 283.0, 376.5, 354.0])
hist3 = panel.pivot_table(index="district", columns="crop", values="area_ha", aggfunc="max")[
    ["Boro Rice", "Wheat", "Potato"]].loc[districts]
hist3["Maize"] = maize.groupby("district").area_ha.max().reindex(districts)
hist4 = hist3[crop_order]
caps = np.maximum(hist4.to_numpy(), base4.to_numpy())
max_gap = 0.0
for _, row in landcheck.iterrows():
    rho = float(row.budget_ratio)
    min_unallocated = 0.0
    max_crop_area = 0.0
    for i, district in enumerate(districts):
        a = base4.loc[district].to_numpy()
        cap = caps[i]
        min_lp = linprog(
            [0, 0, 0, 0, 1],
            A_ub=[np.r_[10*nir, 0.0]],
            b_ub=[rho*10*(a @ nir)],
            A_eq=[np.ones(5)], b_eq=[a.sum()],
            bounds=[(0.8*a[0], cap[0])] + [(0, cap[j]) for j in range(1, 4)] + [(0, None)],
            method="highs",
        )
        free_lp = linprog(
            -np.ones(4),
            A_ub=[10*nir], b_ub=[rho*10*(a @ nir)],
            bounds=[(0.8*a[0], cap[0])] + [(0, cap[j]) for j in range(1, 4)],
            method="highs",
        )
        if not min_lp.success or not free_lp.success:
            raise RuntimeError(f"LP failed for {district}, rho={rho}")
        min_unallocated += min_lp.x[4]
        max_crop_area += -free_lp.fun
    cropped_with_balance = pool4 - min_unallocated
    max_gap = max(max_gap,
        abs(cropped_with_balance/1000 - row.irrigated_area_with_land_balance_thousand_ha),
        abs(max_crop_area/1000 - row.irrigated_area_without_land_balance_thousand_ha))
add("Independent 16-district LP reproduces Table S19", max_gap < 1e-6,
    f"Maximum discrepancy={max_gap:.3e} thousand ha")

# Produce a compact, transparent metrics object.
land22_totals = lu22[["net_cropped", "gross_cropped", "current_fallow"]].sum()
nca_ha = float(land22_totals.net_cropped * 1000 * 0.40468564224)
gca_ha = float(land22_totals.gross_cropped * 1000 * 0.40468564224)
current_fallow_ha = float(land22_totals.current_fallow * 1000 * 0.40468564224)
dry_nca_ha = float(dry.NCA.sum() * 1000)
dry_all_ha = float(dry.all_dry_season.sum() * 1000)
dry_four_crop_ha = float((dry.three_crops.sum() + dry.rabi_maize.sum()) * 1000)
metrics = {
    "four_crop_baseline_harvested_area_pool_2023_25_ha": pool4,
    "six_crop_baseline_harvested_area_pool_2023_25_ha": pool6,
    "lentil_mustard_incremental_harvested_area_2023_25_ha": pool6-pool4,
    "four_crop_pool_pct_of_2022_23_NCA": 100*pool4/nca_ha,
    "six_crop_pool_pct_of_2022_23_NCA": 100*pool6/nca_ha,
    "BBS_2022_23_net_cropped_area_ha": nca_ha,
    "BBS_2022_23_gross_cropped_area_ha": gca_ha,
    "BBS_2022_23_cropping_intensity_pct": 100*gca_ha/nca_ha,
    "BBS_2022_23_current_fallow_physical_area_ha": current_fallow_ha,
    "BBS_2022_23_four_model_crop_dry_season_area_ha": dry_four_crop_ha,
    "BBS_2022_23_four_model_crop_dry_season_area_pct_of_NCA": 100*dry_four_crop_ha/dry_nca_ha,
    "BBS_2022_23_all_dry_season_crop_area_ha": dry_all_ha,
    "BBS_2022_23_all_dry_season_area_pct_of_NCA": 100*dry_all_ha/dry_nca_ha,
    "TableS19_min_unallocated_harvested_area_at_80pct_budget_ha": float(landcheck.loc[np.isclose(landcheck.budget_ratio,0.8),"reduction_with_land_balance_thousand_ha"].iloc[0]*1000),
    "TableS19_min_unallocated_harvested_area_at_90pct_budget_ha": float(landcheck.loc[np.isclose(landcheck.budget_ratio,0.9),"reduction_with_land_balance_thousand_ha"].iloc[0]*1000),
    "independent_TableS19_max_gap_thousand_ha": max_gap,
}
if not all(x["passed"] for x in checks.values()):
    failed = {k:v for k,v in checks.items() if not v["passed"]}
    raise SystemExit("FAILED CHECKS: " + json.dumps(failed, indent=2))
print(json.dumps({"checks": checks, "metrics": metrics}, indent=2))
