# Local model-ready input schema

Use this only if you already possess **lawfully acquired** steel-production
and steel-use inputs. This file describes the schema accepted by
`scripts/reconstruct_scrap.py` for replaying the *released fitted response*.
It does **not** describe the complete private Worldsteel-to-model data
harmonization process.

| Column | Type | Definition |
|---|---|---|
| `country` | string | Country name matched exactly to `scrap_response_parameters.csv` |
| `year` | integer | Calendar year, unique within country |
| `Q_input_kt` | float | Crude steel production used as model input, in kt/year |
| `TSU_model_input_kt` | float | Model-ready true steel use, in kt/year, after legally permitted user-side reconstruction |

For a non-missing `G_tilde_i(t)` the input must include the current `Q_i(t)`
and all `TSU_i(t-lag)` lags from 0 through 35 for which model weights
are nonzero (the script requires the entire 36-value range to prevent
accidental silently incomplete convolutions). `NaN` means unavailable; do
not replace missing values with zero. For predictions covering 1990–2024,
TSU history must typically extend back to 1955.

An example is included at `data/examples/synthetic_model_input.csv`.
**Its numbers are invented and do not represent German or Japanese real
production, ASU or TSU.**

Example command:

```bash
python scripts/reconstruct_scrap.py \
  --input data/examples/synthetic_model_input.csv \
  --output outputs/synthetic_model_predictions.csv
```

The output is a scenario using fixed estimated parameters. It is not an
observational reconstruction and must not be interpreted as a reproduction
of the paper's original fitted historical scrap series unless inputs and
preprocessing match the original private pipeline exactly.

The replay returns the direct model response, not the anchored 2025–2035 scenario. It rejects duplicate or noninteger years, negative and infinite inputs; incomplete lag windows are omitted.
