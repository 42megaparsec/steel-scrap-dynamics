# Reproducibility and limitations

## Public-only workflows

- Inspect all 25 observed annual BACI networks, rederive the final model prior and validate national trade totals.
- Explore the GEM-derived capacity trajectories, all 31 final fitted responses, validation metrics and conditional forecasts.
- Verify the 26-country selection, future generation/requirement accounting, release-kernel mass, recovery outputs and annual trade constraints; inspect the retained regional totals.
- Recreate the six verification figures and run the fixed-coefficient convolution on synthetic or lawfully acquired model-ready Q/TSU histories.

The public check script reports numerical consistency of the released results. It does not independently reproduce the historical calibration, validate real future trade, or reproduce every manuscript panel from the public subset. Pooled WAPE cannot be recomputed from per-country WAPE alone. Forecasts outside the 26-country domain are diagnostic. The 2020–2024 selection makes retained-domain performance conditional on selection.

## Research source and restricted inputs

`research_code/` includes the final V157 model and V185 figure scripts. See its README for dependencies and commands with explicit private input paths. Full reruns require the private upstream core, historical route panel, GEM input and trade/coordinate files as appropriate. The source extraction and private core construction are not included. No raw national Worldsteel or WFO tables, historical national scrap series, observed forecast anchors, or upstream predictor series are distributed. Readers must acquire required inputs lawfully. Historical figure-source tables are not shipped; published aggregate results are described in the manuscript. No exact full raw-data-to-results reproduction using only this repository is claimed.

## Version provenance

- Final model: V157, `scrap_model_fresh17.py`; fit through 2024; forecast 2025–2035.
- Figure analysis: V185, `scrap_paper_total24.py`.
- GEM: June 2026 V1 Steel Unit Data, processed route capacities through 2035.
- CEPII BACI: HS7204; exact release vintage and HS revision of the supplied processed source remain unverified, although the final numerical trade prior matches the annual extract.
- Public dependencies are specified in `requirements.txt`; additional research dependencies in `research_code/requirements.txt`. Neither is a frozen original fitting environment.

Licences and provider attribution are in [SOURCES_AND_LICENSES.md](SOURCES_AND_LICENSES.md).
