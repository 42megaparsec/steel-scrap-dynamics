# Public data layout

- `baci/`: observed annual HS7204 network, exact historical snapshots, final five-year model prior, and observed subset for national trade comparisons. See [reconciliation](../docs/BACI_RECONCILIATION.md).
- `gem/`: GEM-derived capacities through 2035; electric group includes IF and BOF group includes OHF. Missing historical values remain blank.
- `model/`: V157 fitted parameters, final anchored forecasts, V185 regional and recovery outputs, validation and conditional trade allocation. These are study outputs, not Worldsteel observations. All 31 country scenarios are retained for transparency; only 26 meet both 20% thresholds and enter the primary projections and trade constraints.
- `examples/`: invented Q/TSU input series for a fixed-response demonstration.
- `country_metadata.csv`: harmonized names and data coverage, including the 26-country retained flag.

All national historical Worldsteel and WFO source and reconstructed account series, observed anchors, and upstream Q/TSU predictor trajectories remain withheld. The public model tables deliberately exclude historical observations even when a private result table contains them. The 2020–2024 mean network is not an annual observation. Country and territory names are harmonized labels, not ISO identifiers. See [data dictionary](../docs/DATA_DICTIONARY.csv) and [source licences](../docs/SOURCES_AND_LICENSES.md).
