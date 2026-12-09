# Data sources, attribution and licences

The source-specific conditions below govern third-party data. **The MIT licence
for the Python scripts does not relicense BACI or GEM data.** There is no
repository-wide grant of rights over externally supplied datasets.

## 1. CEPII BACI (observed trade and historical network prior)

- Provider: **CEPII**, BACI International Trade Database at the Product-Level.
- Authoritative portal: <https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37>
- Data licence: **Etalab Open Licence 2.0**: <https://www.etalab.gouv.fr/licence-ouverte-open-licence/>
- Reference: Gaulier, G. and Zignago, S. (2010). *BACI: International Trade Database
  at the Product-Level. The 1994–2007 Version.* CEPII Working Paper 2010-23.
- Transformation: select HS4 **7204** from locally processed CEPII BACI records;
  convert tonnes to thousand tonnes, standardize selected exporter/importer
  names, aggregate duplicates by directed country pair. Release complete annual
  positive-flow observations for 2000–2024. The 2000 and 2024 snapshots are
  retained as exact copies for backward compatibility. The 2020–2024 model
  prior matches the annual extract after harmonizing Czechia to Czech Republic.
  The validation-support subset contains all observed positive edges involving
  any of the 31 modeled countries in 2020–2024; see `BACI_RECONCILIATION.md`.
- **Version limitation:** original BACI release version and HS revision for the
  supplied historical processed pickles were not recorded in their contents.
  The current CEPII portal release should **not** be presented as the exact
  version used in this historical computation. Confirm with the original
  downloader before replacing this statement.
- Attribution: CEPII BACI, adapted and aggregated by the study authors;
  see this document for source and processing. No CEPII endorsement is implied.

## 2. Global Energy Monitor (GEM) steelmaking capacity

- Provider: **Global Energy Monitor**, Global Iron and Steel Tracker (GIST),
  **June 2026 V1 Steel Unit Data**.
- Project: <https://globalenergymonitor.org/projects/global-iron-steel-tracker/>
- Licence: **Creative Commons Attribution 4.0 International**:
  <https://creativecommons.org/licenses/by/4.0/>
- GEM's terms: <https://globalenergymonitor.org/creative-commons-license/>
- Transformation: the project processed a GEM unit-level workbook into
  country-year route capacity; this public table retains only EAF/BOF capacities
  and their sum from the final prepared capacity panel (EAF includes IF; BOF includes OHF), and excludes any
  Worldsteel-linked production/use/model-input columns in that panel.
- Units: kt/year, with scenario years through 2035 reflecting reported
  planned/scheduled capacity rather than observed future output.
- Attribution: GIST, Global Energy Monitor, June 2026 (V1), adapted/aggregated by
  the study authors; source link and CC BY 4.0 licence above; no GEM endorsement.

## 3. Original calculated model outputs and research scripts

The national scrap forecasts, future trade scenarios, response kernels,
calibration parameters and validation error metrics are original analytical
outputs from the study's V157 forecasting workflow. They are not direct
reproductions of worldsteel yearbook input tables. Their publication does not
grant any rights over the underlying third-party inputs.

The authors' independent model outputs and original demonstration figures are
made available under CC BY 4.0 to the extent of the contributors' rights;
see `LICENSE-RESULTS`. Confirm all necessary coauthor permissions before release.

To reduce potential reuse of unpublished/contract-restricted numerical inputs,
the public forecast tables **omit** historical steel-yearbook observations,
2024 observed scrap quantities, and anchored crude-steel/TSU future predictor
trajectories. The projected *scrap* generation/use/gaps remain model outputs,
not empirical observations and not all independently capacity-validated.
The original research scripts contain nine cited copper proxy values used in the manuscript (Panasiuk et al., 2022, Supporting Information Table S2). No third-party supplement or independent source table is bundled; copper proxies are omitted from the public bilateral flow CSV.

## 4. Data intentionally not redistributed

- **World Steel Association (worldsteel)**, *Steel Statistical Yearbook*,
  associated yearbook-aligned Q, ASU, TSU, pig-iron/DRI flows and original
  national historical tables. Official statement on subscribed data: data can
  be used internally but **cannot be shared with a third party**:
  <https://worldsteel.org/data/about-our-data/>.
- **World Foundry Organization** historical casting tables, for which relevant
  publication and redistribution rights have not been established.
- Input `scrap_stock_core.pkl`, raw Worldsteel PDFs/Excel, and full upstream
  accounting panels used for national model calibration.

Researchers should acquire any restricted data directly from the relevant
provider under their own lawful access conditions. The source URLs above
were reviewed on **25 November 2026**. The author should verify any later
licence or release changes before updating published data.

## Licensing notice

This is a factual attribution and provenance record, not a representation that
GEM/CEPII approved or endorsed this study, and not a legal opinion. The file
separates licensed source observations from new study-generated outputs.
