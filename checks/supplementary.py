#!/usr/bin/env python3
from pathlib import Path
import pandas as pd, numpy as np, json
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; T=ROOT/"generated/tables"; F=ROOT/"generated/figures"
FC=pd.read_csv(ROOT/"generated/forecasts/decision_time_forecasts.csv")
T2=pd.read_csv(T/"Table2_forecast_accuracy.csv")
expected={"TableS1_sources_and_economic_inputs.csv":26,"TableS2_decision_time_tuning.csv":12,"TableS3_hindcast_models.csv":3,"TableS4_rawsi.csv":16,"TableS5_elastic_net.csv":12,"TableS6a_feasibility_grid.csv":6,"TableS6b_minimum_fallow.csv":3,"TableS7_floor_limit_grid.csv":56,"TableS8_potato_price_plans.csv":18,"TableS9_dual_values.csv":12,"TableS10_decision_value_all.csv":324,"TableS11_break_even.csv":32,"TableS12_awd_scenarios.csv":34,"TableS13_awd_yield_grid.csv":32,"TableS14_water_value_vs_charges.csv":6,"TableS15_low_water_crops.csv":48,"TableS16_sensitivity.csv":33,"TableS17_procurement_price.csv":8,"TableS18_maize_price_cost.csv":36,"TableS19_land_accounting_check.csv":2,"TableS20_rule_baselines.csv":10,"TableS21_depletion_budget.csv":8,"TableS22_awd_depletion.csv":8}
checks={}
for name,n in expected.items():
 p=T/name; assert p.is_file(),name
 d=pd.read_csv(p); assert len(d)==n,(name,len(d)); assert not d.duplicated().any(),name
 assert not np.isinf(d.select_dtypes(include=[np.number]).to_numpy()).any(),name
 checks[name]=True
t3=pd.read_csv(T/"Table3_plans.csv")
cols=["boro_pct_of_land","wheat_pct_of_land","potato_pct_of_land","maize_pct_of_land","fallow_pct_of_land"]
assert len(t3)==12 and np.allclose(t3[cols].sum(axis=1),100,atol=.02)
checks["Table 3 land-share identity"]=True
crops=["Boro Rice","Wheat","Potato","Maize"]
assert set(FC.crop)==set(crops) and FC.groupby("crop").size().to_dict()=={c:48 for c in crops}
assert set(T2.crop)==set(crops) and T2.groupby("crop").size().to_dict()=={c:4 for c in crops}
checks["Stage 4/Table 2 four-crop forecast coverage"]=True
figs=["Fig1_study_area","Fig2_framework","Fig3_feasibility","Fig4_plans","Fig5_robust_budgets","Fig6_awd_water_value","Fig7_low_water_crops","Fig8_sensitivity","FigS1_crop_data","FigS2_shap","FigS3_rawsi","FigS4_forecasts","FigS5_potato_price","FigS6_decision_value_dual_values"]
for stem in figs:
 for ext in [".png",".tif",".pdf"]: assert (F/(stem+ext)).is_file(),stem+ext
 for ext in [".png",".tif"]:
  dpi=Image.open(F/(stem+ext)).info.get("dpi",(0,0)); assert dpi[0]>=599 and dpi[1]>=599,(stem,ext,dpi)
checks["14 figures: PNG/TIFF/PDF; 600-dpi raster"]=True
src=(ROOT/"scripts/08_figures.py").read_text(); assert "forecast_crops = CROPS_A" in src
checks["Figure S4 four-crop scope"]=True
guide=(ROOT/"docs/SUPPLEMENTARY_TABLE_GUIDE.md").read_text()
for term in ["S6b and S7","| S10 |","| S11 |","| S21 |"]: assert term in guide
checks["Non-estimable and infeasible blanks explained"]=True
s1=pd.read_csv(T/"TableS1_sources_and_economic_inputs.csv")
assert len(s1)==26 and s1.source_url.fillna("").str.strip().ne("").all()
checks["Table S1 26 source/input entries and links"]=True
out={"passed":sum(checks.values()),"total":len(checks),"checks":checks}
(ROOT/"verification/supplementary.json").write_text(json.dumps(out,indent=2))
print(f"Supplementary checks: {out['passed']}/{out['total']} PASS")
