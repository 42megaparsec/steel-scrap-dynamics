# Public data layout

- `baci/`: complete 2000–2024 annual HS7204 bilateral observations; historical model five-year prior is separately frozen and may differ from a fresh mean (see `docs/BACI_RECONCILIATION.md`).
- `gem/`: source-licensed GEM-based annual capacity trajectories for steelmaking routes.
- `model/`: new fitted parameters, error summaries, and conditional future scenarios;
  these are **not Worldsteel observations**.
- `examples/`: deliberately synthetic Q/TSU inputs for demonstrating the fixed-model convolution.
- `country_metadata.csv`: harmonized country names and data-coverage indicators.

**Use `baci_hs7204_annual_2000_2024.csv` for longitudinal studies.** Do not merge the frozen 2020–2024 trade mean into an annual panel as if it were a 2024 observation.
The 2020–2024 validation edge subset is not the full annual BACI network.
Projection volumes are scenarios, not measured shipments.

The complete upstream historical country-year production, ASU, TSU, pig-iron, DRI,
WFO casting and scrap material-balance tables are withheld because the author
has not obtained affirmative redistribution permission from the relevant providers.
Only original source-licensed inputs, own model coefficients and validation results,
and limited new forecasts are released here.

To extract country-specific fitted forecasts, kernel curves and metrics as CSV, use
`scripts/country_results.py --country Germany`. To plot all observed BACI years, run
`scripts/plot_trade_trends.py --country Germany` or select any year with
`scripts/plot_trade_network.py --year 2015`. To regenerate BACI annual data
from your own trusted pickles, see `docs/BACI_ANNUAL_DATA.md`.
