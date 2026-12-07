# Change log

## 1.1.4 (December 2026)

- Fig. 5 gains two panels on yield uncertainty: (a) skill of each decision-time forecast against climatology (from Table 2) and (b) the yield error that would change the plan against the forecasts' actual errors (from Table S11). The former panels (a, b) become (c, d). Same data; no output table changes.
- Fig. 1 (a): the title states the Boro share of demand (53–93% of every district's).
- Table 4 of the paper (mean regret by forecast) is now reported in the text and in Table S10; `Table4_decision_value.csv` keeps its name.
- Irrigation charge: `inputs/irrigation_charge_references.csv` now takes the deep tube well charge from the official BMDA schedule effective 1 February 2018 (Tk 85 per hour for 14 L/s to Tk 125 per hour for 29-56 L/s, i.e. Tk 1.69 to 0.62 per m3; Zaman 2019, 3rd World Irrigation Forum). The earlier press figure (Tk 100-115 per hour, Tk 0.57-0.98 per m3) is kept as a second row. `ext_27` and Table S14 change accordingly; Fig. 6b shows the new band.
- New output `extensions/ext_36_awd_depletion.csv` (stage 6) and Table S22 (stage 7): AWD at budget 0.80 with the budget counted as net depletion (return share 0.33), by the share of the saving that would have returned to the aquifer (0, 0.33, 0.67, 1). The run now ends with 96 exact CSV matches.

## 1.1.3 (December 2026)

- New output `extensions/ext_34_district_fallow_map.csv` (stage 6): the smallest fallow share of each district at budgets 0.90 and 0.80, and at 0.80 with AWD on half the Boro area at a 20% saving. It is drawn from the same model calls as `ext_04` and `ext_26` and checked against them inside the script.
- New output `extensions/ext_35_depletion_budget.csv` (stage 6) and Table S21 (stage 7): the budget counted as net depletion (Boro coefficient lowered by a return share of 0, 16.5% and 33%, after Tulip et al. 2022, other crops unchanged), and one regional budget in place of district budgets.
- The run now ends with 94 exact CSV matches; the other 91 tables are byte-identical to 1.1.2.
- Fig. 3 gains three maps (c–e) of these values.
- Figs. 5, 7 and 8 redrawn (direct labels in Fig. 5, line chart in Fig. 7b, open circle for "no change" in Fig. 8); same data.

## 1.1.2 (November 2026)

Presentation changes only; all 91 output tables are unchanged in content.

- Fig. 2 redrawn as a methods flowchart in the layout of the thesis proposal, updated to the analysis done (four crops; food energy and net return; SHAP only; decision-time design; AWD and lentil/mustard scenarios).
- Figs 1-7 and S5 redrawn: finding-style panel titles; one fallow colour across Figs 4 and 7; direct labels in place of some legends.
- Fig. 1: tighter colour ranges for (a) and the scarcity index; (e) on a purple scale. Fig. 3: budget lines stop below their labels and the legend sits clear of them; (b) cells with no cut shown in grey. Fig. 4: plan names, a marker for budget 0.80, direct labels in (d). Fig. 5: temporal and spatial sets in orange and navy, budget-cut axis on (b). Fig. 6(b): districts as a sorted dot plot against the farmer-cost bands, stems starting at the upper end of the surveyed cost so that band labels stay clear. Fig. S5(a): y-axis 0-65%.

## 1.1.1 (November 2026)

- Fig. 8 redrawn: inputs grouped by kind (water, land and policy; yields; prices and costs; management option), one range per input and outcome, single alternatives as dots and "no change" as grey dots, value labels on each range. Same data (ext_28_sensitivity_tornado.csv); no table changes.

## 1.1.0 (November 2026)

- FAO-56 crop water requirement of potato: the season is now 140 days (FAO-56 Table 11 stage lengths 30/35/50/25), the potato season of Mainuddin et al. (2014, Fig. 3.1) whose planting date and crop coefficients the calculation already used; it was 115 days (25/30/30/30). Mean potato requirement 309 mm (was 214 mm), now at the lower edge of the published range 309-444 mm.
- Outputs that use the FAO-56 requirement change accordingly (14 of 91 reference tables): the FAO-56 sensitivity case (smallest fallow at budget 0.80 18.2%, was 17.4%; districts that cannot keep all Boro 4/10/14 at 0.90/0.80/0.70, were 5/12/14), the relative scarcity index (Gaibandha and Sirajganj, Lalmonirhat and Chapainawabganj swap ranks; Spearman with the Boro share 0.60, was 0.62) and the FAO-56 bar of the sensitivity tornado. The allocation model with the published NIR, the forecasts and every other result are unchanged.

## 1.0.1 (November 2026)

Presentation changes only; all 91 output tables are unchanged in content.

- Table 5 of earlier drafts is no longer a table of the paper: its values are plotted in Fig. 5, so the file is renamed `Table5_robust_budgets.csv` -> `Fig5_robust_budgets.csv` (same content).
- Fig. 2: the water constraint is written as in Eq. (4) of the paper, `10 Σ n_c x_c ≤ ρ W_0`.

## 1.0.0 (November 2026)

First public release, accompanying the submitted paper.

- Eight-stage pipeline from the raw inputs to every table and figure of the paper; 91 output tables reproduced byte-for-byte against `reference/`; 44 independent checks.
- Step-by-step notebook (`run_all.ipynb`) that shows each table and figure next to the stage that produces it.
- Tables and figures named by their number in the paper; figures as PNG and TIFF at 600 dpi and as vector PDF.

Data corrections made while assembling the inputs are documented in `evidence/data_audit/` (the only correction to the published statistics used is the wheat production of FY2022-23, see `data_corrections_13nov2026.csv`).
