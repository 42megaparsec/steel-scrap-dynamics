# Annual CEPII BACI HS7204 data and provenance

**The full 2000–2024 annual country-pair dataset is included in this release**:

`data/baci/baci_hs7204_annual_2000_2024.csv`

- Coverage: 25 consecutive years (2000–2024), 74,580 positive
  directed country-pair/year records. `docs/baci_annual_coverage.csv` lists
  annual observation counts, countries and total recorded flows.
- Columns: `year`, `hs4`, `exporter`, `importer`, `flow_kt`, `data_type`.
- `flow_kt` is the annual physical volume, in **thousand metric tonnes**;
  it is not a monetary value. `hs4` is `7204`, and `data_type` is
  `observed_BACI_HS7204` throughout.
- A missing country-pair/year row indicates no positive reported trade
  in the processed input; it does **not** establish a true physical zero.
- Country names are harmonized labels, not ISO identifiers. Label
  harmonization can differ from older frozen model-input tables.

The published paper's `baci_hs7204_mean_2020_2024.csv` is kept **separately**.
It represents the historical prior used in the original model, and is not
numerically identical to a mean freshly calculated from this new full annual
extract. The `baci_hs7204_validation_subset_2020_2024.csv` likewise represents
historical model-validation support and is **not** the canonical annual panel.
The differences are quantified in [`BACI_RECONCILIATION.md`](BACI_RECONCILIATION.md).

To independently regenerate the annual extract **from trusted local input
pickles**, run:

```bash
python scripts/build_baci_annual.py \
  --input-dir /path/to/your/private/BACI_ton \
  --years 2000:2024 \
  --output data/baci/baci_hs7204_annual_2000_2024.csv
```

The script refuses missing years rather than fabricating data. Do not commit
large original pickles; Python pickle loading is unsafe for untrusted files.
The exact underlying CEPII BACI release vintage and HS revision cannot be
recovered from these pickles alone. Do not claim this is necessarily the
latest available BACI release. CEPII BACI is licensed under Etalab Open
Licence 2.0; provider links and attribution are in `SOURCES_AND_LICENSES.md`.
