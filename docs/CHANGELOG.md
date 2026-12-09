# Release history

## 2026-12-09 — final manuscript analysis V157 / V185

Replaces the 2026-11-25 public result snapshot. All fitted national outputs and trade allocations are regenerated from the final saved research results without refitting. The 31-country domain is unchanged; 26 countries now pass both validation thresholds (Brazil leaves; Hungary, Romania and Slovenia enter). The final GEM route capacity panel extends through 2035. The annual BACI data and its snapshots are byte-identical to the previous release; prior and validation-support tables are updated and reconcile with annual observations. The new tables document TSU coefficients, rolling validation, national trade consistency, recovery counterfactuals, regional forecasts, demand coefficients and trade QA. The final research scripts are included with separately licensed input requirements. Public verification tools and all figures have been refreshed; zero-mode country exports are supported. Data rights and nonredistribution of restricted historical data are preserved.

Obsolete paths removed (delete these when overlaying the ZIP on an existing checkout):

- `data/gem/gem_country_route_capacity_2000_2030.csv`
- `figures/verification/validated24_forecast_summary.png`

The replacement paths are `data/gem/gem_country_route_capacity_2000_2035.csv` and `figures/verification/validated26_forecast_summary.png`. Existing model CSV filenames and core columns are preserved; new columns are documented in the data dictionary. `data/country_metadata.csv` uses `in_26_country_publication_domain` in place of its previous 24-country flag.
