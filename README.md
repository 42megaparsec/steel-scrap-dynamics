# Steel scrap dynamics | Open research data and verification tools

**Analysis-ready public subset** of a national steel/scrap forecasting study, prepared 25 November 2026.

This repository lets researchers examine the *observed* BACI HS7204 scrap-trade network,
GEM-derived electric-arc-furnace (EAF) and basic-oxygen-furnace (BOF) capacities,
independently calculated scrap forecasts, and trade-allocation scenarios.
It supplies model parameters, release curves, out-of-sample validation metrics,
and runnable numerical checks and example figures.

**Important:** This is **not** a redistribution of the World Steel Association's
Steel Statistical Yearbook, national historical steel-use/production series, or
World Foundry Organization tables. Historical ASU, TSU, crude-steel, pig-iron,
DRI, and reconstructed historical scrap-series tables are intentionally absent.
The forecast and fitted quantities are *model results*, not observations.
See [Data rights and attribution](docs/SOURCES_AND_LICENSES.md) and
[Reproducibility limits](docs/REPRODUCIBILITY.md).

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/validate_data.py
python scripts/run_examples.py
```

The examples write PNGs to `figures/verification/`. All paths are relative to the
repository, so the commands work after cloning without editing a Python file.

Read data directly:

```python
import pandas as pd
from pathlib import Path

root = Path('.')
trade = pd.read_csv(root / 'data/baci/baci_hs7204_annual_2000_2024.csv')
trade_2024 = trade.loc[trade.year == 2024]
capacity = pd.read_csv(root / 'data/gem/gem_country_route_capacity_2000_2030.csv')
forecast = pd.read_csv(root / 'data/model/country_scrap_forecasts_2025_2035.csv')
validation = pd.read_csv(root / 'data/model/country_validation_wape.csv')
```

## What's inside?

| File | Content | Coverage / interpretation |
|---|---|---|
| `data/baci/baci_hs7204_annual_2000_2024.csv` | **Complete annual** BACI HS7204 exporter-to-importer shipments | **2000–2024, all 25 years**; kt |
| `data/baci/baci_hs7204_observed_snapshots.csv` | Backward-compatible copies of actual annual snapshots | 2000 and 2024 only; kt |
| `data/baci/baci_hs7204_mean_2020_2024.csv` | Historical mean bilateral network used as the trade prior | 2020–2024 **average**, not annual observations; kt/year |
| `data/baci/baci_hs7204_validation_subset_2020_2024.csv` | Frozen historical validation-support table | **Partial subset**; some values differ from new annual extract |
| `data/gem/gem_country_route_capacity_2000_2030.csv` | Processed country-year EAF/BOF steelmaking capacity | 2000–2030; **kt/year**; post-2024 includes planned/scheduled units; some historic rows are missing |
| `data/model/country_scrap_forecasts_2025_2035.csv` | National scrap generation, use requirement and net gap scenarios | 31 fitted countries; **24 validated** for primary findings; kt/year |
| `data/model/forecast_bilateral_trade_2025_2035.csv` | Modified-RAS conditional bilateral shipment scenarios | 24 modeled country net-balance constraints, external-country nodes; kt/year |
| `data/model/country_validation_wape.csv` | 2020–2024 conditional, end-to-end and persistence WAPE | Out-of-sample model diagnostics, **not original observations** |
| `data/model/scrap_response_parameters.csv` | Country-level fitted coefficients and fit diagnostics | 31 countries; trained through 2024 |
| `data/model/scrap_kernel_components.csv` | Pruned effective mode coefficients and timing | Fitted, not observed |
| `data/model/scrap_release_curves.csv` | Weighted country response by lag | Lags 0–35 years |
| `data/country_metadata.csv` | Coverage and validation-cohort flags | Harmonized names (not ISO codes) |
| `data/examples/synthetic_model_input.csv` | **Entirely synthetic** Q/TSU example | Exercise the reproduction formula, not an empirical series |

All CSVs are UTF-8, with a header row and blank cells for missing data. **kt** means
thousand metric tonnes; **kt/year** is an annual flow or annual production capacity.
The annual BACI panel has **74,580 positive directed pair/year records** across
**25 complete years**. Its absent directed edges are not claimed to be physical
zeros. The capacity panel contains **312 missing country-years**, concentrated in
2000–2023 for 13 countries; these are preserved as blanks, **not imputed zeros**.
An empty value is not necessarily zero. Country names are harmonized labels and do
not establish ISO country identity. The source BACI release version that produced
the provided project pickles cannot be established from those files alone; it is
**not claimed** to be the current CEPII BACI release.

## Verification and visualization

```bash
python scripts/validate_data.py
python scripts/plot_trade_network.py --year 2024
python scripts/plot_trade_network.py --year 2010
python scripts/plot_trade_trends.py --country Germany
python scripts/plot_capacity.py --country Germany
python scripts/plot_country_forecast.py --country Germany
python scripts/plot_forecast_summary.py
python scripts/plot_validation.py
python scripts/reconstruct_scrap.py --input data/examples/synthetic_model_input.csv
```

`reconstruct_scrap.py` implements the released fixed-coefficient convolution for
**user-provided legally accessible model-ready inputs**. It cannot recreate the
original upstream harmonization, missing-year imputation, kernel re-optimization,
or Worldsteel yearbook extraction from public files alone. Read
[Reproducibility](docs/REPRODUCIBILITY.md) for the exact distinction.

## Export a country's published forecast and kernel

```bash
python scripts/country_results.py --country Germany --out-dir outputs/germany
```

This writes the 2025–2035 national scrap forecast, fitted kernel values at
lag 0–35, fitted coefficients, individual kernel components, validation metrics,
and a two-panel PNG. Country lookup is case-insensitive and accepts any of the
**31 modeled countries**. These are **published fitted results**. The command does
not fit a new model or predict from a country name alone; new predictions from
custom Q/TSU time series require `scripts/reconstruct_scrap.py` and model-ready
inputs covering the past 35 years.

## Annual BACI coverage

The complete observed **2000–2024 BACI HS7204 network (74,580 directed
country-pair/year records)** is included in `data/baci/baci_hs7204_annual_2000_2024.csv`.
Explore any year using `scripts/plot_trade_network.py --year 2010` or plot national
import/export trajectories with `scripts/plot_trade_trends.py --country Germany`.
The old 2000 and 2024 snapshots remain exact duplicate subsets for backward
compatibility. The frozen 2020–2024 five-year trade prior and old validation-support
subset are **not numerically interchangeable** with the new annual extract, so
the published model inputs have not been modified. See
[`docs/BACI_RECONCILIATION.md`](docs/BACI_RECONCILIATION.md) for quantified
differences and [`docs/BACI_ANNUAL_DATA.md`](docs/BACI_ANNUAL_DATA.md) for the
annual panel construction and caveats.

## Documentation

- [`docs/DATA_DICTIONARY.csv`](docs/DATA_DICTIONARY.csv): description, units, origin and missingness for **every data column**.
- [`docs/BACI_RECONCILIATION.md`](docs/BACI_RECONCILIATION.md): observed annual data versus frozen model-prior numerical discrepancies.
- [`docs/SOURCES_AND_LICENSES.md`](docs/SOURCES_AND_LICENSES.md): dataset-specific attribution, rights and provenance.
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md): equations, sample definition, aggregation caveats.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): which analyses can and cannot be repeated.
- [`docs/validation_report.json`](docs/validation_report.json): recorded automated data QA results.
- [`data/README.md`](data/README.md): tables and source separation.
- [`SHA256SUMS.txt`](SHA256SUMS.txt): hashes of shipped files for integrity checking.

## Attribution and permitted reuse

CEPII BACI material is provided under **Etalab Open Licence 2.0**. Global Energy
Monitor material is provided under **CC BY 4.0**. Original verification scripts
in this repository use the MIT License (see `LICENSE-CODE`). Study-generated
model results and example verification figures are offered under CC BY 4.0
to the extent of contributors' rights (see `LICENSE-RESULTS`). These permissions
must not be confused with rights to independently sourced data, including
worldsteel/WFO data that are **not shipped**. Cite the original providers as
specified in [SOURCES_AND_LICENSES.md](docs/SOURCES_AND_LICENSES.md).

**No exact numerical reproduction of all figures or a full raw-input-to-results
pipeline is claimed.** This release is intended for independent reanalysis of
its public data and inspection of model outputs and assumptions.
