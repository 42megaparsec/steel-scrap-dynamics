# Reproducibility and limitations

## Fully reproducible from this public repository

1. Read and re-analyse the complete 2000–2024 annual BACI HS7204 bilateral network.
2. Compare observed annual trends with the separately labelled, frozen 2020–2024 *mean* bilateral model prior, while accounting for documented discrepancies.
3. Explore GEM-derived country/year EAF and BOF steelmaking capacity.
4. Inspect national scrap forecasts, country-specific fitted parameters,
   release kernels and 2020–2024 aggregate validation errors.
5. Verify `scrap_use - scrap_generation = scrap_gap` for each forecast year.
6. Verify the 24-country applicability rule from the published WAPEs.
7. Verify that each of the 24 modeled countries satisfies annual import-minus-
   export constraints for the future bilateral network.
8. Generate the verification plots and test the convolution code with explicitly
   synthetic inputs using only files bundled here.

## Reproducible only with separately licensed inputs

- Reconstruct the historical country-year material flow accounting and the
  original Q, ASU, TSU, pig iron, DRI and scrap generation/consumption columns.
- Independently repeat the frozen-as-of TSU backcast, the loss minimization and
  kernel selection, or all historical rolling-origin refits.
- Recompute the original national model-fit WAPE using actual observations.

A researcher holding a lawful copy of the necessary original data can prepare
an input table with columns `country`, `year`, `Q_input_kt`, and
`TSU_model_input_kt` as specified in [`INPUT_SCHEMA.md`](INPUT_SCHEMA.md),
and apply the fitted convolution using `scripts/reconstruct_scrap.py`.
This is a partial fixed-parameter rerun, **not** complete calibration.

## Trade coverage caution

The complete annual **worldwide** BACI HS7204 panel for 2000–2024 is shipped.
The legacy validation subset contains only selected BACI edges and is not
equivalent to the new annual panel for all year/pair values. The frozen
2020–2024 mean is the **actual historical prior used in the published
trade-allocation scenario** and differs from a freshly recomputed average
of the annual extract. See `BACI_RECONCILIATION.md` before attempting to
replace original model inputs or reproduce a forecast.

## Version, reproducibility and provenance

- Source steel/statistics integration: private `scrap-stock-core` v7.9.
- Own forecast results: research pipeline v150, country coefficients trained
  through **2024**; future window **2025–2035**.
- GEM steel unit input: **June 2026 V1**.
- CEPII BACI: product HS7204; **exact release vintage and HS revision
  of the processed input pickle remain unverified**. Do not assume the current
  CEPII web release was used in the private model.
- Plain CSVs are committed so they are usable without proprietary software.
- `requirements.txt` lists Python dependencies for verification scripts; its
  range specification is not a frozen record of the entire original optimization
  environment.

No raw Worldsteel or World Foundry Organization tables and no private input
pickle or third-party copyrighted PDF/Excel are included.
