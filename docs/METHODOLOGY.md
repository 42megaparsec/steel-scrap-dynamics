# Method summary and interpretation

## Sources and observation status

BACI HS7204 records are observed bilateral shipments. `flow_kt` in the observed
BACI file is annual quantity in 1000 tonnes. `mean_annual_flow_kt` is the
2020–2024 arithmetic mean of observed annual bilateral shipments, **not** a
separate 2024 observation. The 2020–2024 validation table is deliberately
restricted to positive model-validation-support edges; it is **not** suitable
for complete global trade totals or regional market shares.

GEM EAF/BOF capacity is an asset-level-derived country-year capacity series,
not steel output, consumption, effective utilization, or a definitive
statement that every mapped unit is operating. Some early country-years have missing capacity, which is **not zero**.
Planned future capacity must
not be interpreted as realized capacity or production.

## Scrap release model

Let `Q_i(t)` denote crude steel production and `TSU_i(t)` model-ready true
steel use supplied by the researcher. The released fitted model has the form

```
Ghat_i(t) = alpha_i * Q_i(t)
          + sum_{lag = 0}^{35} w_i(lag) * TSU_i(t - lag)
```

Here `alpha_i` is `alpha_production` in `scrap_response_parameters.csv` and
`w_i(lag)` is `effective_release_weight` in `scrap_release_curves.csv`.
The curve already includes the fitted beta coefficients: **do not multiply it
by beta again**. For each country the sum of `w_i(lag)` equals `beta_sum` up to
floating-point tolerance. `normalized_release_weight` integrates to 1 if
`beta_sum > 0`, otherwise it is an auxiliary normalized representation only.

Historical TSU in the full study was completed with frozen-as-of and other
reconstruction rules. `reconstruct_scrap.py` will give different results if a
researcher supplies a different TSU construction, calendar coverage or
underlying Worldsteel vintage; it replays **fixed coefficients**, not their
training or kernel selection.

## National forecasts and network allocation

The public 2025–2035 projections report

```
net_scrap_gap_kt = projected_scrap_use_requirement_kt
                 - projected_scrap_generation_kt
```

Positive gaps represent a projected net import requirement; negative gaps
indicate a potential surplus. A gap is not necessarily actual imported volume.

The primary manuscript domain contains **24** countries selected when both the
conditional and end-to-end annual scrap forecast WAPE in the untouched
2020–2024 window are at most **20%**. The forecast file contains **31** fitted
countries, but the manuscript primary trade constraints and conclusions apply
only to the selected 24-country subset. Do not interpret 31 fitted countries
as equivalently validated.

The study uses **modified RAS under partial national net-balance constraints**.
For the modeled country `i`, forecast bilateral imports and exports satisfy

```
sum_j F[j,i,t] - sum_j F[i,j,t] = net_scrap_gap[i,t]
```

External partners remain individually named but do **not** have independent
country-level steel/scrap forecasts from this model; their bilateral flows
are conditional network allocations. The input `prior_flow_kt` is historical
BACI flow information, `flow_kt` is the projected allocation, and neither
should be confused with measured future trade. The solver adjusts gross
imports and exports simultaneously rather than treating deficits as gross
imports. Microscopic residuals may reflect numerical tolerances and omitted
extremely small links.

## Validation

`country_validation_wape.csv` contains country-wise conditional,
end-to-end and persistence WAPEs for the **2020–2024 final out-of-sample**
window. WAPE is

```
WAPE = sum_t |prediction(t) - observation(t)| / sum_t |observation(t)|
```

The released validation metrics are enough to check the 24-country inclusion
rule and compare errors, but the private historical observation values needed
to recompute all per-year errors are not redistributed. Full raw-input-to-model
reproduction therefore requires access to the provider datasets.
