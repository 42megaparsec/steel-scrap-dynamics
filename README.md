# Steel scrap dynamics | Research data, code and verification tools

Companion repository for **Historical steel use shapes the geography of future scrap availability**. Release: 9 December 2026; final analysis V157 (`scrap_model_fresh17.py`) and figures V185 (`scrap_paper_total24.py`).

This repository provides source-licensed BACI trade data and GEM capacity trajectories, fitted national scrap response models, conditional forecasts, validation diagnostics, trade reallocation and recovery scenarios, and the research scripts. The model was evaluated in 31 countries; the primary forecasting domain contains 26 countries satisfying both 20% WAPE thresholds in 2020–2024. The retained set represents approximately 92% of reconstructed 2024 generation within the modeled domain, not the world. The historical comparison uses a fixed 31-country sample in 2000–2024.

**Data rights:** Worldsteel and WFO source tables, private historical national steel/scrap accounts, predictor trajectories tied to restricted observations, and private input archives are not redistributed. The forecasts are model outputs, not observations. See [data rights and attribution](docs/SOURCES_AND_LICENSES.md) and [reproducibility limits](docs/REPRODUCIBILITY.md).

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/verify_release.py
python scripts/validate_data.py
python scripts/run_examples.py
python scripts/country_results.py --country Germany --out-dir outputs/germany
```

All verification paths are relative to the repository. Shipped example plots are in `figures/verification/`. New example plots are written to `outputs/verification/` by default so that the shipped figures and their checksums remain unchanged. For a production-only model such as India, the country exporter returns a header-only kernel-component CSV and a zero effective kernel, which is the intended result.

## Data files

| Path | Content |
|---|---|
| `data/baci/baci_hs7204_annual_2000_2024.csv` | 74,580 observed positive directed pair/year records across 25 years; unchanged from the previous release |
| `data/baci/baci_hs7204_observed_snapshots.csv` | Exact 2000 and 2024 subsets of the annual data |
| `data/baci/baci_hs7204_mean_2020_2024.csv` | Final model prior, 5,248 directed links; five-year mean, not an annual observation |
| `data/baci/baci_hs7204_validation_subset_2020_2024.csv` | 11,296 observed edges touching at least one of the 31 modeled countries in 2020–2024; not a global network |
| `data/gem/gem_country_route_capacity_2000_2035.csv` | GEM June 2026 V1 route capacity, 97 countries, through 2035; 312 missing country-years retained as blanks |
| `data/model/country_scrap_forecasts_2025_2035.csv` | 341 country/year scenarios for 31 countries; anchored generation, requirement, gap, TSU sensitivity, retained flag |
| `data/model/country_validation_wape.csv` | Final 2020–2024 country-level errors; 31 countries |
| `data/model/forecast_bilateral_trade_2025_2035.csv` | Conditional modified RAS allocation; 26 constrained countries, 196 external entities, 57,728 exported flow records |
| `data/model/scrap_response_parameters.csv` | Final fitted response and fit diagnostics through 2024 |
| `data/model/scrap_kernel_components.csv` | 37 pruned modes; no rows for production-only models |
| `data/model/scrap_release_curves.csv` | Effective and normalized weights over lags 0–35; normalized weights undefined for zero delayed mass |
| `data/model/tsu_extrapolation_parameters.csv` | Fitted early TSU parameters for 31 countries at origins 2009, 2014, 2019, 2024 |
| `data/model/rolling_validation_wape.csv` | Country-level WAPE in three historical folds |
| `data/model/pooled_validation_wape.csv` | Direct pooled validation metrics for all and retained countries |
| `data/model/national_trade_consistency_2020_2024.csv` | Predicted national gaps and observed BACI net imports; 155 comparisons, of which 130 are retained |
| `data/model/recovery_counterfactual_2035.csv` | Recovery and all-partner gross import adjustments for shortage countries |
| `data/model/regional_forecasts_2025_2035.csv` | Regional and total future supply, requirement, gap and sensitivity for the retained domain |
| `data/model/trade_allocation_diagnostics.csv` | Annual convergence, balance residual and support diagnostics |
| `data/model/scrap_requirement_coefficients.csv` | Fitted common EAF and BOF-group scrap intensities |
| `data/country_metadata.csv` | Harmonized names and coverage flags |
| `data/examples/synthetic_model_input.csv` | Invented Q and TSU histories for testing fixed response replay |

CSV files are UTF-8. `kt` is thousand metric tonnes; annual quantities and capacities are in kt/year (capacity is nameplate). WAPE columns are fractions unless named `_pct`. Positive domestic gap means use requirement exceeds generation; the paper's net balance has the opposite sign. Blank cells mean unavailable or inapplicable, not zero. See [column definitions](docs/DATA_DICTIONARY.csv).

The complete annual BACI extract is preserved byte for byte; the final five-year model prior is reproducible from it after harmonizing `Czechia` to `Czech Republic` and dividing the sum over 2020–2024 by five. The original source BACI release and HS revision are not established. See [reconciliation](docs/BACI_RECONCILIATION.md).

## Verification and example figures

```bash
python scripts/plot_trade_network.py --year 2010 --output outputs/baci_2010.png
python scripts/plot_trade_trends.py --country Germany --output outputs/germany_trade.png
python scripts/plot_capacity.py --country Germany --output outputs/germany_capacity.png
python scripts/plot_country_forecast.py --country Germany --output outputs/germany_forecast.png
python scripts/plot_forecast_summary.py --output outputs/retained_forecasts.png
python scripts/plot_validation.py --output outputs/validation.png
python scripts/reconstruct_scrap.py --input data/examples/synthetic_model_input.csv
```

`reconstruct_scrap.py` evaluates the fixed-coefficient **direct** convolution for legally accessible model-ready inputs. It does not refit kernels or apply the private observed-generation anchor; see [input schema](docs/INPUT_SCHEMA.md). For exact manuscript analysis, `research_code/` contains the final model and figure source. These scripts require separately acquired inputs and the research dependencies; instructions are in [research_code/README.md](research_code/README.md).

## Final release checks

| Quantity | Value |
|---|---:|
| Retained / modeled countries | 26 / 31 |
| Pooled conditional / E2E / persistence WAPE, retained | 7.96% / 7.82% / 8.99% |
| 2035 generation / requirement, retained | 608.9 / 629.1 Mt |
| 2035 aggregate shortage | 20.2 Mt |

The public checks test the released tables, not an independent rerun of historical model optimization. The selected-country errors are conditional on selection by the final fold. Capacity histories used in backtests are retrospective, not historically available announcements. Trade scenarios are minimum-divergence reallocations, not shipment predictions. TSU sensitivity is not a statistical confidence interval.

## Documentation and attribution

- [Methods](docs/METHODOLOGY.md), [reproducibility](docs/REPRODUCIBILITY.md), [data layout](data/README.md), [release changes](docs/CHANGELOG.md).
- [BACI annual data](docs/BACI_ANNUAL_DATA.md), [reconciliation](docs/BACI_RECONCILIATION.md), [coverage](docs/data_coverage.csv), [automated validation](docs/validation_report.json).
- [Source-specific licences](docs/SOURCES_AND_LICENSES.md), [manifest](RELEASE_MANIFEST.json), [SHA256 checksums](SHA256SUMS.txt).

CEPII BACI data are attributed under Etalab Open Licence 2.0 and GEM data under CC BY 4.0. Original code is MIT licensed and original model results are offered under CC BY 4.0 to the extent of the contributors' rights. These permissions do not extend to independently sourced restricted data. No full raw-input-to-results reproduction using only the public data is claimed.
