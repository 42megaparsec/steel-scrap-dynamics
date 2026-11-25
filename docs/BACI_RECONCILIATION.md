# BACI annual observations versus the frozen model trade baseline

The repository includes **two separate products with different provenance**:

1. `data/baci/baci_hs7204_annual_2000_2024.csv` is the complete
   HS7204 observed bilateral network derived from the set of 25 locally
   processed `BACI_4digits_YYYY.pk` files supplied for the public release.
   It contains **74,580** directed country-pair/year records.
2. `data/baci/baci_hs7204_mean_2020_2024.csv` is the **frozen historical
   prior actually used by the research model**. It must NOT be recomputed
   from the newly supplied annual extract and substituted into the
   original published forecast without explaining a change of model input.

## Explicit reconciliation checks

- The 2000 and 2024 observations in the previous snapshot table match the
  new complete annual panel **exactly, 4,963/4,963 rows**.
- The model prior contains **5,050** directed country pairs; the
  five-year mean computed afresh from the new annual records (missing
  edges counted as zero) has **5,248** directed country pairs.
- **4,947** pairs match by exact harmonized name, and
  **2,116** of these differ in mean
  volume by more than 1e-6 kt/year.
- The original model prior totals **105,161.290 kt/year**;
  the newly computed five-year mean totals
  **107,635.095 kt/year**.
  The difference is **+2,473.806 kt/year**.
- Naming differences exist (e.g. *Czech Republic* in the frozen
  model input versus *Czechia* in the new annual extract). These differences
  alone do not establish the cause of the observed numeric discrepancies.
- The historical `baci_hs7204_validation_subset_2020_2024.csv` is also
  not consistently equal to the new annual observations for corresponding
  links. It was preserved as the **frozen validation-support input**, not
  relabeled as a full sample of the new annual panel.

| Year | Compared frozen validation-support rows | Missing exact-name pairs in annual panel | Different values on matched pairs (tolerance 1e-6 kt) |
|---:|---:|---:|---:|
| 2020 | 2,061 | 66 | 0 |
| 2021 | 2,096 | 61 | 954 |
| 2022 | 2,075 | 64 | 986 |
| 2023 | 1,972 | 68 | 957 |
| 2024 | 1,979 | 60 | 808 |

The exact original BACI release vintage, HS nomenclature and preprocessing
history cannot be verified from the provided source pickles. Therefore
**the cause of the differences is not identified** and neither table is
silently corrected. The full annual panel is the preferred input for new
longitudinal BACI network studies, while the frozen prior and validation
support remain provenance records for interpreting the published model.

Machine-readable diagnostics: [`baci_reconciliation.json`](baci_reconciliation.json).
Annual row counts and trade totals: [`baci_annual_coverage.csv`](baci_annual_coverage.csv).
