# Northwest Bangladesh irrigation allocation · v43

This repository reproduces the FY2025–26 constant-price analysis for 16 districts in northwest Bangladesh.

## Reported results

At an irrigation budget ratio of 0.80 and a Boro area floor of 80% of baseline, the minimum unallocated share is 18.6% (448 thousand harvested hectares). The least-fallow plan retains 82.3% of baseline food energy. With free fallow, the maximum net return is Tk 125.09 billion, or 93.1% of the Tk 134.36 billion baseline. These are distinct plans. The budget measures modelled net irrigation requirement.

| Material | Location |
|---|---|
| Main Tables 2–4 and supplementary Tables S1–S22 (S6a and S6b separate) | [Publication CSVs](publication/tables/) |
| Main Figures 1–8 and supplementary Figures S1–S6 | [Publication PDFs](publication/figures/) |
| Table 1 inputs and price conversion | [Source register](publication/tables/TableS1_sources_and_economic_inputs.csv) and [CPI method](publication/tables/CPI.md) |
| Adjusted forecast comparisons | [Table S10](publication/tables/TableS10_decision_value_all.csv) |
| Archived climate, scarcity, hindcast and forecast outputs | [Forecast inputs](forecast_inputs/) stages 1–4 |
| Model inputs and nominal prices | [Inputs](inputs/) and [Nominal source records](source_inputs_original/) |
| Model and validation code | [Scripts](scripts/) and [Checks](checks/) |

## Reproduce

From this directory, use Bash and Python 3.12 in a fresh environment. The economic run uses the versions in requirements.txt.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

The command checks source integrity, copies archived stages 1–4, reruns stages 5–9 and runs the independent checks. It writes to generated/ and verification/. For a quick file integrity check without solving models, run `python checks/integrity.py`. Use a clean copy and preserve line endings.

The final check compares 26 CSVs in row order (absolute tolerance 1e-7, relative tolerance 1e-9). S1 checks all 13 columns, including citations from inputs/source_notes.csv. For S10, checks/forecast_inference.py computes the two Holm columns from raw tests. Undefined tests remain blank. The comparison checks both the raw and augmented data. The 14 publication figure PDFs are checked by checksum. Stage 8 produces the working plots. To regenerate the five figures with publication typography, run the following after the economic run.

```bash
python scripts/plot_v43.py --input-dir inputs --generated-dir generated --output-dir generated/plots_v43 --only Fig1 Fig2 Fig6 Fig8 FigS6
```

## Data and methods

The code field `gross_margin` denotes modelled net return. The four-crop baseline is the denominator for the percentage results. For the optional stage 3 hindcast code, install `shap==0.50.0` in addition to requirements.txt.

- S1 cites BBS Yearbook 2025, Tables 10.5.1 and 10.5.2. The wheat procurement price and dates use BSS and Daily Inqilab reporting. The primary wheat circular was unavailable. For S4, district rows in Hodgson et al. (2021), Tables 3.2 and 4.2, give 47, 150, 54 and 72 wells, consistent with 323 classified wells. The printed category totals sum to 333. District calculations use district denominators.
- Source reports and yearbooks are cited separately. Code is under [MIT](LICENSE). Original study data and outputs are under [CC BY 4.0](LICENSE-DATA). Third-party materials retain their respective terms, including NASA POWER, BBS and geoBoundaries.

## Validation

[Scenario outputs](publication/results/) contain the decision and extension CSVs. [Validation records](publication/validation/) cover the archived run. To check the deposited tables without solving the allocation models, run `bash check_snapshot.sh` from this directory after installing the dependencies. It rebuilds tables from archived data in a temporary directory and recomputes the Holm adjustments. This check leaves generated/ and verification/ unchanged.
