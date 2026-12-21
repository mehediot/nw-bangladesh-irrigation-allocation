#!/usr/bin/env python3
"""Build supplementary Table S1 from preserved nominal source records and FY2025-26 inputs."""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--input-dir", type=Path, default=ROOT/"inputs")
p.add_argument("--original-input-dir", type=Path, default=ROOT/"source_inputs_original")
p.add_argument("--output-dir", type=Path, default=ROOT/"generated"/"tables")
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)

oc = pd.read_csv(a.original_input_dir/"crop_economics_scenarios.csv")
cc = pd.read_csv(a.input_dir/"crop_economics_scenarios.csv")
oi = pd.read_csv(a.original_input_dir/"irrigation_charge_references.csv")
ci = pd.read_csv(a.input_dir/"irrigation_charge_references.csv")
rows = []
for _, o in oc.iterrows():
    c = cc[(cc["crop"] == o["crop"]) & (cc["item"] == o["item"])].iloc[0]
    monetary = "Tk" in str(o["unit"])
    rows.append({
        "input_group":"Crop economics", "crop_or_item":o["crop"], "parameter":o["item"],
        "original_source_value":o["value"], "FY2025_26_adjusted_value":c["value"],
        "original_unit":o["unit"], "original_reference_period":o["refers_to"],
        "monetary_base":"Constant FY2025-26 BDT" if monetary else "Not applicable; physical conversion factor",
    })

for _, o in oi.iterrows():
    c = ci[ci["item"] == o["item"]].iloc[0]
    rows.append({
        "input_group":"Irrigation charge / cost comparator", "crop_or_item":o["item"],
        "parameter":"low–high reference range",
        "original_source_value":f"{o['low']:g}–{o['high']:g}",
        "FY2025_26_adjusted_value":f"{c['low']:.4f}–{c['high']:.4f}",
        "original_unit":o["unit"], "original_reference_period":o["period"],
        "monetary_base":"Constant FY2025-26 BDT",
    })

out = pd.DataFrame(rows)
notes = pd.read_csv(a.input_dir / "source_notes.csv")
out = out.merge(notes, on=["crop_or_item", "parameter"], how="left", validate="one_to_one")
if out["source_url"].fillna("").str.strip().eq("").any():
    raise ValueError("One or more Table S1 source links are missing.")
out.to_csv(a.output_dir/"TableS1_sources_and_economic_inputs.csv", index=False, encoding="utf-8-sig")
print(f"Table S1 written: {len(out)} source/input rows")
