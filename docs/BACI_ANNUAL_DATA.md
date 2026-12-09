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

The final model prior `baci_hs7204_mean_2020_2024.csv` is kept separately from annual observations. It matches the five-year mean after harmonizing Czechia to Czech Republic. The validation-support subset contains all positive edges involving at least one of the 31 modeled countries in 2020–2024, not the whole annual network. See [reconciliation](BACI_RECONCILIATION.md).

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
