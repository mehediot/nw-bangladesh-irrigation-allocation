# Supporting Information — table captions, scope and data notes

| Table | Scope |
|---|---|
| S1 | Crop-economics coefficients and irrigation-charge/cost comparators: source values, reference periods and FY2025–26 constant-taka values. |
| S2 | Rolling-origin decision-time tuning of Elastic Net yield forecasts by crop and target year. |
| S3 | Hindcast model performance compared with climatology, including Elastic Net and gradient-boosted trees. |
| S4 | Regional Agricultural Water Scarcity Index (RAWSI): component scores, composite score and rank stability. |
| S5 | Elastic Net coefficients and predictor-group contributions for each forecast crop and target year. |
| S6a | District feasibility under alternative water coefficients, Boro floors and water-budget levels. |
| S6b | Minimum fallow required and district infeasibility under alternative Boro floors and water budgets. |
| S7 | Sensitivity of feasibility and crop allocations to crop-area limits and Boro floors. |
| S8 | Allocation plans under alternative potato harvest-price scenarios. |
| S9 | Shadow prices / dual values associated with district water constraints. |
| S10 | Forecast decision-value comparison across uncertainty sets, robustness levels, water budgets, objectives and plans. |
| S11 | Crop-specific forecast-error break-even thresholds at which allocation plans change. |
| S12 | AWD scenarios under alternative water savings, adoption shares and yield effects. |
| S13 | Grid of AWD water-saving and yield-effect assumptions and resulting Boro-area responses. |
| S14 | Modelled water values compared with historical irrigation charges and cost benchmarks. |
| S15 | Low-water-crop expansion scenarios under alternative area limits and AWD assumptions. |
| S16 | Sensitivity of allocation outcomes to alternative model assumptions and input values. |
| S17 | Sensitivity to official Boro and wheat procurement-price scenarios. |
| S18 | Sensitivity to alternative maize price and production-cost scenarios. |
| S19 | Harvested-area balance check with and without the modelled area constraint. |
| S20 | Rule-based allocation benchmarks compared with optimisation plans. |
| S21 | District and regional water-budget sensitivity to alternative Boro return-flow shares. |
| S22 | AWD net-depletion sensitivity under alternative return-flow and adoption assumptions. |

## Interpretation of blank / not-estimable cells

Blank cells are not zeros:
- **S6b and S7:** allocation scenario infeasible for one or more districts; feasible-scenario outcome fields are not calculated.
- **S10:** Diebold–Mariano t-statistic and p-value are not estimable where paired loss differences have zero variance or are identical.
- **S11:** break-even thresholds and associated regret are blank where the plan never changes within the tested range, or the threshold is not crossed in that direction.
- **S21:** the two “one regional budget” rows do not have a district-specific Boro return share or district median Boro share; those fields are not applicable.

## Figure S4 scope

Stage 4 contains 48 forecasts for each of four crops (Boro rice, wheat, potato and maize). Figure S4 includes all four crops in the observed-versus-forecast panels, forecast-skill comparison and forecast-error distributions.

## General table notes

1. Monetary values in economic inputs and irrigation-charge comparisons are expressed in constant FY2025–26 BDT. They are not all observed FY2025–26 prices or tariffs.
2. “Net return” in the manuscript corresponds to `gross_margin` in the code and output CSVs.
3. Crop-area variables are harvested-area equivalents within the modelled crop portfolio, not unique physical land area.
4. Water-budget ratios constrain modelled NIR coefficients; they are not measured groundwater pumping reductions.
5. Table S3 concerns the three crops in the hindcast GBT analysis; Table S2 and Stage 4 decision-time forecasts cover the four allocation crops.
