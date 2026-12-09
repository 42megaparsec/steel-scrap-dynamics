# Research source (final analysis)

The two scripts here are the original V157 and V185 analysis sources, not simplified reimplementations. They retain the historical project-relative default path discovery for provenance; pass explicit arguments rather than relying on that layout. Historical internal version labels and comments in the source are not the public release version. See the public README for the operative V157/V185 scope.

Install research dependencies separately from the public verification tools:

```bash
python -m pip install -r research_code/requirements.txt
python research_code/scrap_model_fresh17.py --help
python research_code/scrap_paper_total24.py --help
```

For a researcher with lawful access to the matching private inputs, the model command is (example paths; supply actual matching files):

```bash
python research_code/scrap_model_fresh17.py --input-pickle local_inputs/scrap_stock_core.pkl --capacity-panel local_inputs/01_country_panel_used.csv --gem-capacity-csv local_inputs/01_steel_prod_capacity_by_year_GEM_June_2026_worldsteel_aligned.csv --baci-dir local_inputs/BACI_ton --coordinates local_inputs/ITN_pos.txt --output-dir outputs/model_v157 --no-fit-cache
```

The capacity panel and GEM CSV above are the original private, Worldsteel-aligned inputs, **not** the limited public GEM CSV. The model script consumes the prepared upstream core and panel, not the original Yearbooks. Use the same source vintage and settings; `--quick` is not the final optimization. Historical BACI inputs use the project's `BACI_4digits_YEAR.pk` format. Only load trusted local pickle files. The copper input may be supplied with `--cu-csv`; the code contains the cited literature fallback proxies. Basemap is used for some geographic renderings if available; map fallbacks differ visually.

To regenerate the research figures from a complete result folder or the result bundle of that model run:

```bash
python research_code/scrap_paper_total24.py --input outputs/model_v157 --output outputs/paper_v185 --baci-dir local_inputs/BACI_ton --gem-workbook local_inputs/gem_steel_unit_data.xlsx
```

The figure script may additionally discover a coordinate file in its documented relative paths. For exact Fig. S1 use the original GEM June 2026 Steel Unit workbook. The complete result bundle contains restricted observations and must not be committed. Fig. 2a is a separately prepared schematic; the script generates Fig. 2b. This public repository is not a complete raw-input pipeline. The release was tested with the supplied public files; full fitting and full manuscript rendering were not independently rerun for this release. The research source is included to expose the actual computation, not to imply that the missing inputs are redistributable.
