from __future__ import annotations

import argparse
import io
import subprocess
import sys
import ast
import json
import pickle
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Optional

import pymupdf as fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyArrowPatch, Patch, PathPatch, Rectangle, Wedge
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
OUTPUT_DIRNAME = 'paper_figures_publication_v185_tsu_B_unbounded_route_consistent_complete_history'
ZIP_NAME = 'paper_figures_publication_v185_tsu_B_unbounded_route_consistent_complete_history_bundle.zip'

# =============================================================================
# PUBLICATION STYLE + LAYOUT CONTROLS
# =============================================================================
# The main figures are drawn at approximately their FINAL journal size.  This is
# important: a 16-inch-wide canvas that is later shrunk to 7 inches also shrinks
# 10-pt text to ~4.4 pt.  Keeping the canvas near the intended printed width makes
# the point sizes below meaningful and much easier to tune.
#
# Typical two-column width: ~180 mm = 7.1 in.
# Typical one-column width: ~85-90 mm = 3.35-3.55 in.

JOURNAL_ONE_COL_IN = 3.45
JOURNAL_TWO_COL_IN = 7.10

# ---- Global typography: edit these first when tuning the whole paper ----------
FS_BASE = 8.2
FS_AXIS_LABEL = 8.0
FS_TICK = 7.0
FS_LEGEND = 6.6
FS_ANNOT = 6.2
FS_ANNOT_SMALL = 5.7
FS_INLINE_HEADER = 7.8
PANEL_LABEL_SIZE = 9.0

# ---- Global line / grid tuning ------------------------------------------------
DEFAULT_LINE_W = 1.35
DEFAULT_SPINE_W = 0.75
GRID_ALPHA = 0.17
PANEL_LABEL_WEIGHT = 'bold'
PANEL_LABEL_FONTFAMILY = 'DejaVu Sans'
PANEL_LABEL_STYLE = 'normal'

# ---- Main-figure physical sizes at intended publication scale -----------------
# Change only the heights unless the journal specifies a different column width.
FIGSIZE = {
    'fig1': (JOURNAL_TWO_COL_IN, 4.35),
    'fig2': (JOURNAL_TWO_COL_IN, 3.05),
    'fig3': (JOURNAL_TWO_COL_IN, 4.45),
    'fig4': (JOURNAL_TWO_COL_IN, 3.18),
    'fig5': (JOURNAL_TWO_COL_IN, 6.08),
    'supp_rep': (JOURNAL_TWO_COL_IN, 6.20),
    'supp_more': (JOURNAL_TWO_COL_IN, 7.15),
    'supp_more5': (JOURNAL_TWO_COL_IN, 8.55),
}

# ---- Figure-specific spacing knobs -------------------------------------------
FIG1_REF_LINE_W = 1.35      # vertical 2000 / 2024 reference lines
FIG1_ROW_GAP = 0.065        # A-to-(B,C) vertical gap, in figure coordinates
FIG1_MID_GAP = 0.024        # B-to-C horizontal gap
FIG1_REGION_FS = 6.8        # Asia / Europe / N. America inside blocks
FIG1_REGION_EXT_FS = 6.1    # external small-block labels
FIG1_GLOBAL_REST_FS = 6.1
FIG1_HEADER_FS = 7.2
FIG1_TOTAL_FS = 6.4

FIG2_PANEL_GAP = 0.28       # A-B-C horizontal spacing
FIG2_B_YMAX = 11.0          # minimum upper limit for the 2020–24 WAPE bar panel

FIG3_WSPACE = 0.17          # spacing among A/B and C/D
FIG3_HSPACE = 0.20          # spacing among time-series rows and legend row
FIG3_LEGEND_ROW = 0.14      # dedicated legend-row relative height
FIG3_E_WIDTH = 1.10         # relative width of the national-balance panel

# Fig. 4 is drawn natively from the underlying trade tables.
# The 2035 bilateral flows are freshly solved for the 24 modeled countries plus
# individually represented external partners, from the observed global BACI prior.
# Panels A/B show all-partner imports and known-origin Cu, whereas the map
# displays only modeled-to-modeled edges for clarity.
FIG4_MAP_TO_SCATTER_W = 1.28   # width ratio A:B while keeping A at native map aspect
FIG4_PANEL_GAP_IN = 0.39       # physical gap between A and B
FIG4_LEFT_MARGIN_IN = 0.11
FIG4_RIGHT_MARGIN_IN = 0.07
FIG4_TOP_MARGIN_IN = 0.18      # clearance for A/B panel letters
FIG4_BOTTOM_MARGIN_IN = 0.82   # clearance for legend and x-axis labels
FIG4_LON_MIN, FIG4_LON_MAX = -180.0, 180.0
FIG4_LAT_MIN, FIG4_LAT_MAX = -55.0, 80.0
FIG4_MAP_ASPECT = (FIG4_LON_MAX - FIG4_LON_MIN) / (FIG4_LAT_MAX - FIG4_LAT_MIN)
# Fig4 native map readability controls.
# Node diameters and outline widths are defined in physical points.
FIG4_NATIVE_EDGE_COVERAGE = 0.90
FIG4_NATIVE_EDGE_MAX_N = 100
FIG4_EDGE_WIDTH_MIN_PT = 0.22
FIG4_EDGE_WIDTH_MAX_PT = 1.65
FIG4_EDGE_ALPHA = 0.80  # uniform opacity; trade magnitude is encoded only by width
FIG4_NODE_DIAMETER_MIN_PT = 3.1
FIG4_NODE_DIAMETER_MAX_PT = 5.6
FIG4_NODE_OUTLINE_PT = 0.30
# Cu-availability marker: 'outline', 'square', or 'square_outline'.
FIG4_CU_NODE_STYLE = 'square'
FIG4_CU_OUTLINE_PT = 1.05
FIG4_CU_OUTLINE_COLOR = '#252525'
FIG4_CU_SQUARE_OUTLINE_PT = 1.00
FIG4_CU_SQUARE_SCALE = 1.10  # outer square side / ordinary circle outer diameter
FIG4_MAP_LEGEND_FS = 6.1
FIG4_MAP_LABEL_FS = 5.5
FIG4_PANEL_LABEL_A_X = 0.00
FIG4_PANEL_LABEL_B_X = 0.00
FIG4_PANEL_LABEL_Y = 1.075
FIG4_SHOW_MAP_LABELS = False
FIG4_LABEL_COUNTRIES = ['France', 'Japan']
FIG4_EUROPE_FOCUS = {'Austria','Belgium','Czechia','France','Germany','Hungary','Italy','Luxembourg','Netherlands','Poland','Romania','Slovakia','Slovenia','Spain','Sweden','Türkiye','United Kingdom'}
FIG4_INSET_BOUNDS = (-12.0, 36.0, 35.0, 64.0)
FIG4_INSET_RECT = [-0.05, 0.010, 0.372, 0.410]   # x0, y0, w, h in main-map axes fraction
FIG4_LABEL_BOX_ALPHA = 0.62
FIG4_CU_CMAP = mcolors.LinearSegmentedColormap.from_list('cu_native_map', ['#d99545', '#b87333', '#5c2a0c'])
# First knobs to tune for Fig4D: NODE_DIAMETER, CU_OUTLINE, EDGE widths,
# then MAP_TO_SCATTER_W. Labels are intentionally OFF by default to avoid occlusion.

FIG5_WSPACE = 0.24
FIG5_SCATTER_NEG_MARGIN = 5.0   # lets zero-valued markers sit fully inside axes
PANASIUK_CU_ANCHORS = {
    'Japan': 0.32,
    'China': 0.08,
    'Vietnam': 0.09,
    'Ukraine': 0.17,
    'Netherlands': 0.29,
    'Germany': 0.29,
    'Belgium': 0.29,
    'France': 0.29,
    'United Kingdom': 0.29,
}
FIG3_EXCLUDED_MINOR_COUNTRIES = {'South Africa', 'Romania', 'Portugal', 'Thailand', 'Norway'}
FIG3_PANEL_COUNTRY_LABELS = {
    'United States': 'USA',
    'South Korea': 'S. Korea',
}


plt.rcParams.update({
    'figure.dpi': 170,
    'savefig.dpi': 600,
    'font.family': 'DejaVu Sans',
    'font.size': FS_BASE,
    'axes.labelsize': FS_AXIS_LABEL,
    'axes.linewidth': DEFAULT_SPINE_W,
    'xtick.labelsize': FS_TICK,
    'ytick.labelsize': FS_TICK,
    'legend.fontsize': FS_LEGEND,
    'lines.linewidth': DEFAULT_LINE_W,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'standard',
})

COL = {
    'obs': '#3F3F3F',
    'obs_faint': '#C8C8C8',
    'fit': '#77ADD9',
    'fit_ma': '#D55E00',
    'oos': '#7B4AB2',
    'future': '#1B9E77',
    'future_band': '#DDEFE8',
    'validated': '#2C7FB8',
    'expanded': '#CC7A00',
    'limited': '#A7A7A7',
    'surplus': '#2166AC',
    'shortage': '#B2182B',
    'band': '#DCEAF6',
    'forecast_bg': '#F6F8FB',
    'oos_bg': '#EEF2F6',
    'current': '#A6CEE3',
    'required': '#1F78B4',
    'heat': '#0A4C6A',
}

REPRESENTATIVE_COUNTRIES = ['China', 'United States', 'Germany', 'South Korea']
SECONDARY_COMPARE_CANDIDATES = ['Japan', 'India', 'Italy', 'Brazil', 'France', 'Mexico']
CONTINENT_MAP = {
    'China': 'Asia', 'Japan': 'Asia', 'South Korea': 'Asia', 'India': 'Asia', 'Thailand': 'Asia',
    'Türkiye': 'Europe', 'Germany': 'Europe', 'Italy': 'Europe', 'France': 'Europe', 'United Kingdom': 'Europe', 'Spain': 'Europe', 'Poland': 'Europe',
    'Sweden': 'Europe', 'Czech Republic': 'Europe', 'Austria': 'Europe', 'Switzerland': 'Europe', 'Hungary': 'Europe', 'Norway': 'Europe',
    'Russia': 'Europe', 'Ukraine': 'Europe', 'Finland': 'Europe', 'Romania': 'Europe', 'Portugal': 'Europe', 'Slovakia': 'Europe', 'Slovenia': 'Europe',
    'United States': 'North America', 'Canada': 'North America', 'Mexico': 'North America',
    'Brazil': 'South America',
    'South Africa': 'Africa',
}
CONTINENT_ORDER = ['Asia', 'Europe', 'North America', 'South America']

COUNTRY_ALIASES = {
    'Rep. of Korea': 'South Korea',
    'Korea, Rep.': 'South Korea',
    'Republic of Korea': 'South Korea',
    'Korea, Republic of': 'South Korea',
    'Korea Rep.': 'South Korea',
    'Korea': 'South Korea',
    'United States of America': 'United States',
    'USA': 'United States',
    'UK': 'United Kingdom',
    'Turkiye': 'Türkiye',
    'TÃ¼rkiye': 'Türkiye',
    'Turkey': 'Türkiye',
}
COUNTRY_ALIAS_LOOKUP = {str(k).strip().casefold(): v for k, v in COUNTRY_ALIASES.items()}

# Source-map labels for explicit-Cu exporters that can disappear after crop/downscale.
FORCED_CU_MAP_LABELS = {
    'France': {'xy': (0.505, 0.805), 'xytext': (0.535, 0.845)},
    'Japan': {'xy': (0.875, 0.705), 'xytext': (0.910, 0.745)},
}


# V73 fixed-domain data are mandatory for publication figures.  The version string
# alone is not sufficient: a renamed V72 directory may still contain a 25-country
# trade solution, so verify the actual domain and trade tables before rendering.
V73_REQUIRED_FILES = (
    '41_rolling_origin_validation_annual.csv',
    'QA_hybrid_validation_summary.csv',
    '01_country_year_raw_drivers.csv',
    '22_future_scrap_generation_and_gap_2025_2035.csv',
    '43_rolling_origin_validation_by_country.csv',
    '45b_national_scrap_trade_yearbook_first_1995_2024.csv',
    '45c_trade_data_QA.csv',
    '54_Cu_import_exposure.csv',
)
V73_TRADE_TARGET_NAMES = (
    '48_future_netbalance_KL_targets.csv',
    '48_future_RAS_trade_balance_targets.csv',
)
V73_TRADE_FLOW_NAMES = (
    '49_future_netbalance_KL_trade_flows.csv',
    '49_future_RAS_trade_flows.csv',
)
AUTO_RUN_V73_PIPELINE_IF_MISSING = False


def _candidate_file_index(path: Path) -> dict[str, str]:
    """Index *every* CSV, not just a hard-coded subset.

    V143 accidentally left 45_BACI_HS7204_recent_prior.csv out of the
    directory index despite requiring it downstream.  That caused false
    `missing prior` errors even when the CSV existed on disk.  Accept root
    files and ZIPs extracted within one enclosing directory.
    """
    if path.is_dir():
        index = {f.name: f.name for f in path.glob('*.csv') if f.is_file()}
        if '43_rolling_origin_validation_by_country.csv' not in index:
            for child in sorted(path.iterdir()):
                if not child.is_dir() or not (child / '43_rolling_origin_validation_by_country.csv').is_file():
                    continue
                index = {f.name: str(Path(child.name) / f.name)
                         for f in child.glob('*.csv') if f.is_file()}
                break
        return index
    if path.is_file() and path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as zf:
            return {Path(n).name: n for n in zf.namelist()
                    if not n.endswith('/') and n.lower().endswith('.csv')}
    return {}


def _read_candidate_csv(path: Path, index: dict[str, str], name: str) -> pd.DataFrame:
    rel = index[name]
    if path.is_dir():
        return pd.read_csv(path / rel)
    with zipfile.ZipFile(path) as zf:
        return pd.read_csv(io.BytesIO(zf.read(rel)))


def _first_present(index: dict[str, str], choices: tuple[str, ...]) -> str | None:
    return next((name for name in choices if name in index), None)


def _candidate_is_usable_pipeline_result(path: Path) -> tuple[bool, str]:
    """Accept V72+ predictions and recover missing historical prior from 49 flows.

    The V72 2025 KL output carries the observed five-year BACI prior in the
    `prior_flow_kt` column.  On the explicitly modeled universe, this is
    mathematically sufficient to re-aggregate Slovenia into Rest of world and
    re-solve the net-balance KL problem for the true 24-country domain.
    """
    try:
        version_match = re.search(r'(?:^|_)v(\d+)(?:_|\b)', path.name, flags=re.IGNORECASE)
        if version_match and int(version_match.group(1)) < 72:
            return False, 'upstream release older than V72 ratio-of-sums forward model'
        index = _candidate_file_index(path)
        if '43_rolling_origin_validation_by_country.csv' not in index:
            return False, 'missing validation table'
        rel = Path(index['43_rolling_origin_validation_by_country.csv']).parent / '00_run_metadata.json'
        if path.is_dir():
            metadata=json.loads((path/rel).read_text(encoding='utf-8-sig'))
        else:
            with zipfile.ZipFile(path) as zf:
                metadata=json.loads(zf.read(rel.as_posix()).decode('utf-8-sig'))
        version=str(metadata.get('code_version',''))
        if not re.match(r'^steel-scrap-forward-pipeline-v(?:156|157)-tsu-B-unbounded-',version) or 'TSU_prehistory_slope_bounds' not in metadata or metadata['TSU_prehistory_slope_bounds'] is not None:
            return False, 'requires V156/V157 unbounded TSU policy; run scrap_model_fresh17.py'
        missing = [name for name in V73_REQUIRED_FILES if name not in index]
        for required_qa in ('QA_TSU_extrapolation_coefficients.csv','QA_TSU_extrapolation_candidates.csv','QA_production_route_consistency.csv'):
            if required_qa not in index: missing.append(required_qa)
        if not missing:
            qa_tsu = _read_candidate_csv(path,index,'QA_TSU_extrapolation_candidates.csv')
            qa_q = _read_candidate_csv(path,index,'QA_production_route_consistency.csv')
            if 'policy' not in qa_tsu or set(qa_tsu.policy.dropna()) != {'B_minimum_feasible_holdout_WAPE'} or qa_tsu.method.eq('quadratic').any():
                return False,'Expected V156/V157 B prehistory policy; rerun fresh17'
            route_cols=['eaf_production_forecast_kt','bof_production_forecast_kt','other_production_forecast_kt']
            if qa_q.empty or not np.isfinite(qa_q[['Q_forecast_kt',*route_cols]].to_numpy(float)).all() or (qa_q[route_cols]<0).any().any() or not np.allclose(qa_q.Q_forecast_kt,qa_q[route_cols].sum(axis=1),rtol=1e-12,atol=1e-6):
                return False,'V156/V157 production route identity failed'

        target = _first_present(index, V73_TRADE_TARGET_NAMES)
        flow = _first_present(index, V73_TRADE_FLOW_NAMES)
        if not target:
            missing.append('48_future_netbalance_KL_targets.csv')
        if not flow:
            missing.append('49_future_netbalance_KL_trade_flows.csv')
        if missing:
            return False, 'missing upstream data: ' + ', '.join(missing[:8])
        # A name/version check is insufficient: V72/V148 files use a different
        # trade optimization. Require the explicit V149+ partial-balance method.
        if '45_BACI_HS7204_recent_prior.csv' not in index:
            return False, 'partial24 requires the complete global observed BACI prior'
        flow_table = _read_candidate_csv(path, index, flow)
        if ('method' not in flow_table.columns or
            set(flow_table['method'].dropna().astype(str)) != {'modified_RAS_partial_net_balance'} or
            'is_modeled_to_modeled_edge' not in flow_table.columns):
            return False, 'trade flows are not from retained-country constrained modified RAS'
        prior_table = _read_candidate_csv(path,index,'45_BACI_HS7204_recent_prior.csv')
        for c in ('exporter','importer'):
            if c not in prior_table.columns:
                return False, 'global prior missing country field'
            wrong = prior_table[c].dropna().astype(str).map(fig1_canonical_country) != prior_table[c].dropna().astype(str)
            if wrong.any():
                return False, 'unharmonized BACI country aliases (e.g. TÃ¼rkiye) in upstream prior; rerun fixed V150 solver'
        native_prior = '45_BACI_HS7204_recent_prior.csv' in index
        if not native_prior:
            # We need the original *observed* prior, not the adjusted flows.
            # The reconstructed prior is exact within the original 25-node+ROW
            # partition; it cannot recreate individual ROW country pairs.
            head = _read_candidate_csv(path, index, flow)
            required_prior_cols = {'year', 'exporter', 'importer', 'prior_flow_kt'}
            if not required_prior_cols.issubset(head.columns):
                return False, ('missing original 45_BACI_HS7204_recent_prior.csv and '
                               '49 flow file lacks prior_flow_kt, so the historical '
                               'bilateral prior cannot be reconstructed')
            if not (pd.to_numeric(head['prior_flow_kt'],errors='coerce') > 0).any():
                return False, '49 flow file has no positive observed prior_flow_kt values'
        annual = _read_candidate_csv(path,index,'41_rolling_origin_validation_annual.csv')
        qa = _read_candidate_csv(path,index,'QA_hybrid_validation_summary.csv')
        if 'generation_policy' not in qa or set(qa.generation_policy.dropna()) != {'direct_validation_anchored_projection'}:
            return False, 'Input lacks hybrid generation QA; run scrap_model_fresh17.py'
        required = {'forecast_anchor_applied','forecast_anchor_adjustment_kt','unanchored_conditional_G_forecast_kt','unanchored_end_to_end_G_forecast_kt','conditional_G_forecast_kt','end_to_end_G_forecast_kt'}
        if not required.issubset(annual.columns):
            return False, 'Input lacks direct validation audit; run scrap_model_fresh17.py'
        if not annual.forecast_anchor_applied.astype(str).str.lower().eq('false').all() or not pd.to_numeric(annual.forecast_anchor_adjustment_kt,errors='coerce').eq(0).all():
            return False, 'Historical scrap generation is anchored; run scrap_model_fresh17.py'
        for k in ('conditional','end_to_end'):
            if not np.allclose(annual[k+'_G_forecast_kt'],annual['unanchored_'+k+'_G_forecast_kt'],equal_nan=True):
                return False, 'Non-direct historical scrap generation'
        fut = _read_candidate_csv(path,index,'22_future_scrap_generation_and_gap_2025_2035.csv')
        required_future = {'forecast_anchor_mode','forecast_anchor_applied','forecast_anchor_adjustment_kt','forecast_anchor_observed_G_kt','forecast_anchor_model_G_kt','unanchored_scrap_generation_forecast_kt','prompt_component_kt','delayed_component_kt','scrap_generation_forecast_kt'}
        if not required_future.issubset(fut.columns):
            return False, 'Input lacks anchored projection audit'
        raw = fut.prompt_component_kt + fut.delayed_component_kt
        residual = fut.forecast_anchor_observed_G_kt - fut.forecast_anchor_model_G_kt
        valid = np.isfinite(residual)
        if not fut.forecast_anchor_mode.eq('exact_last_observation_level').all():
            return False, 'Future generation is not the V156/V157 anchored projection'
        if not np.array_equal(fut.forecast_anchor_applied.astype(str).str.lower().eq('true'), valid):
            return False, 'Future anchor availability mismatch'
        if not np.allclose(fut.forecast_anchor_adjustment_kt,residual.where(valid,0.0)):
            return False, 'Future adjustment does not match final residual'
        if not np.allclose(fut.unanchored_scrap_generation_forecast_kt,raw,equal_nan=True) or not np.allclose(fut.scrap_generation_forecast_kt,np.maximum(0,raw+fut.forecast_anchor_adjustment_kt),equal_nan=True):
            return False, 'Future generation does not match anchored structural output'
        by = _read_candidate_csv(path, index, '43_rolling_origin_validation_by_country.csv')
        cols = {'country','final_2020_2024_conditional_scrap_wape',
                'final_2020_2024_end_to_end_scrap_wape'}
        if not cols.issubset(by.columns):
            return False, 'missing final-2020–24 conditional or E2E validation columns'
        co = pd.to_numeric(by['final_2020_2024_conditional_scrap_wape'],errors='coerce')
        e2 = pd.to_numeric(by['final_2020_2024_end_to_end_scrap_wape'],errors='coerce')
        allowed = set(by.loc[(co<=.20+1e-12)&(e2<=.20+1e-12),'country'].astype(str))
        if not allowed:
            return False,'No countries pass the 20%/20% rule'
        source = 'native global BACI prior' if native_prior else 'historical prior reconstructed from 2025 KL source flows'
        return True,f'validated {len(allowed)}-country prediction domain; {source}'
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        return False, f'cannot inspect candidate: {type(exc).__name__}: {exc}'


def _discover_v73_result_candidates() -> list[Path]:
    steel = ROOT.parent / 'save2' / 'steel'
    search_roots = [steel, ROOT, ROOT.parent, Path.cwd(), Path.cwd().parent]
    patterns = (
        'steel_scrap_forward_pipeline_*_results',
        'steel_scrap_forward_pipeline_*_bundle.zip',
        'steel_scrap_forward_pipeline_*_results.zip',
        '*v73*results*', '*v73*bundle*.zip',
        '*v74*results*', '*v74*bundle*.zip',
        '*v75*results*', '*v75*bundle*.zip',
    )
    ordered: list[Path] = []
    used: set[str] = set()
    for base in search_roots:
        if not base.is_dir():
            continue
        for pattern in patterns:
            for item in base.glob(pattern):
                if not (item.is_dir() or (item.is_file() and item.suffix.lower()=='.zip')):
                    continue
                key = str(item.resolve()).casefold()
                if key not in used:
                    used.add(key)
                    ordered.append(item)
    # Prefer explicit fixed-domain runs over older V72 ones, and newest within each class.
    def rank(p: Path):
        match = re.search(r'(?:^|_)v(\d+)(?:_|\b)', p.name, flags=re.IGNORECASE)
        version = int(match.group(1)) if match else -1
        return (version, int('fixed_domain' in p.name.lower()),
                int(p.is_dir()), p.stat().st_mtime)
    ordered.sort(key=rank, reverse=True)
    return ordered


def _find_v73_upstream_script() -> Path | None:
    """Find the already-created V73 pipeline code to run only when outputs are absent."""
    bases = [ROOT, ROOT.parent, Path.cwd()]
    matches = []
    for base in bases:
        if not base.is_dir():
            continue
        for pat in ('steel_scrap_forward_pipeline_v73*.py', '*steel*forward*v73*.py'):
            matches += [p for p in base.glob(pat) if p.is_file()]
    matches = [p for p in matches if p.resolve() != Path(__file__).resolve()]
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def find_input_path(user_path: str | None) -> Path:
    """Find V73 when genuinely present, otherwise use V72 data and rebuild the KL domain.

    The source code the user supplied is V72 and writes to ...v72..._results;
    blocking it on a nonexistent ...v73... directory was the previous error.
    """
    if user_path:
        p=Path(user_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f'Input path does not exist: {p}')
        ok,msg=_candidate_is_usable_pipeline_result(p)
        if not ok:
            raise RuntimeError(f'Input is not a compatible forward-pipeline result: {p}\n{msg}')
        print(f'[INPUT] Explicit data: {p} | {msg}',flush=True)
        return p
    checked=[]
    for candidate in _discover_v73_result_candidates():
        ok,msg=_candidate_is_usable_pipeline_result(candidate)
        if ok:
            print(f'[INPUT] Using forward-pipeline results: {candidate} | {msg}',flush=True)
            return candidate
        checked.append(f'  {candidate.name}: {msg}')
    raise FileNotFoundError(
        'No compatible hybrid V156/V157 forward-pipeline result was found. Run scrap_model_fresh17.py first.\n'
        'Looked for the real upstream files under: '        + str(ROOT.parent / 'save2' / 'steel') + '\n' + '\n'.join(checked[:12])
    )



def prepare_input_dir(input_path: Path):
    if input_path.is_dir():
        index = _candidate_file_index(input_path)
        rel = index['43_rolling_origin_validation_by_country.csv']
        return input_path / Path(rel).parent, None
    tmp = tempfile.TemporaryDirectory(prefix='paper_figs_v142_')
    with zipfile.ZipFile(input_path) as zf:
        zf.extractall(tmp.name)
    index = _candidate_file_index(input_path)
    rel = index['43_rolling_origin_validation_by_country.csv']
    return Path(tmp.name) / Path(rel).parent, tmp


def _recover_prior_from_kl_source_flows(flows: pd.DataFrame) -> pd.DataFrame:
    """Recover the exact pre-optimization observed prior on the source scope.

    Source V72 emits all off-diagonal links because the solver uses a small
    positive floor for otherwise missing edges. `prior_flow_kt` preserves the
    observed five-year BACI prior BEFORE that floor and BEFORE KL adjustment.

    Replacing Slovenia by ROW and summing these source-prior edges is exactly
    equivalent to aggregating the raw global prior to 24 countries + ROW,
    because aggregations are nested.  It is NOT equivalent to using projected
    `flow_kt` as the prior, and we never do that.
    """
    required = {'year', 'exporter', 'importer', 'prior_flow_kt'}
    if not required.issubset(flows.columns):
        raise RuntimeError('Historical BACI prior is absent; 49 KL flow table must '
                           'contain ' + ', '.join(sorted(required)))
    d = flows.copy()
    if 'scope' in d.columns:
        d = d[d['scope'].astype(str).eq('primary20')].copy()
    yrs = pd.to_numeric(d['year'],errors='coerce')
    if d.empty or yrs.dropna().empty:
        raise RuntimeError('No primary20 forward-KL flow records to recover the prior')
    prior_year = int(yrs.min())
    d = d[yrs.eq(prior_year)].copy()
    d['exporter'] = d['exporter'].map(normalize_country)
    d['importer'] = d['importer'].map(normalize_country)
    d['prior_flow_kt'] = pd.to_numeric(d['prior_flow_kt'],errors='coerce')
    if d['prior_flow_kt'].isna().any() or (d['prior_flow_kt'] < 0).any():
        raise RuntimeError('Invalid historical prior_flow_kt in source KL flow table')
    if d.duplicated(['exporter','importer']).any():
        raise RuntimeError('Duplicate exporter/importer pairs in prior reconstruction')
    nodes = set(d['exporter'].dropna()) | set(d['importer'].dropna())
    if 'Rest of world' not in nodes or len(nodes) not in (25, 26):
        raise RuntimeError(f'Expected 24/25 countries plus Rest of world; found {len(nodes)} source nodes')
    n = len(nodes)
    if len(d) != n * (n-1):
        raise RuntimeError(f'Incomplete KL support for prior reconstruction: '
                           f'{len(d)} links; expected {n*(n-1)}. '
                           'Do not substitute a partial prior.')
    d = d[d['prior_flow_kt'] > 0]
    if d.empty:
        raise RuntimeError('Recovered historical BACI prior is empty')
    out = d[['exporter','importer','prior_flow_kt']].copy()
    out.attrs['prior_provenance'] = 'source_kl_scoped_prior'
    out.attrs['scope_year'] = prior_year
    out.attrs['source_node_count'] = n
    return out


def read_csvs(base: Path) -> dict[str, pd.DataFrame]:
    """Read the forward-pipeline tables used by the publication figures.

    The new pipeline writes explicit net-balance-KL filenames and also keeps the
    historical RAS filenames as compatibility aliases.  Prefer the KL-native files
    whenever they are present, but expose them under the legacy dictionary keys so
    the rest of this plotting script remains backward compatible.
    """
    required = [
        '01_country_year_raw_drivers.csv',
        '17_final_full_history_scrap_refit.csv',
        '19_final_effective_release_curves.csv',
        '22_future_scrap_generation_and_gap_2025_2035.csv',
        '41_rolling_origin_validation_annual.csv',
        '42_rolling_origin_validation_by_fold.csv',
        '43_rolling_origin_validation_by_country.csv',
        '44_error_threshold_coverage.csv',
        '45b_national_scrap_trade_yearbook_first_1995_2024.csv',
        '45c_trade_data_QA.csv',
        '46_gap_vs_BACI_trade_validation_2020_2024.csv',
        '53_explicit_Cu_estimates_used.csv',
        '54_Cu_import_exposure.csv',
    ]
    trade_aliases = {
        '48_future_RAS_trade_balance_targets.csv': [
            '48_future_netbalance_KL_targets.csv',
            '48_future_RAS_trade_balance_targets.csv',
        ],
        '49_future_RAS_trade_flows.csv': [
            '49_future_netbalance_KL_trade_flows.csv',
            '49_future_RAS_trade_flows.csv',
        ],
        '52_future_RAS_trade_diagnostics.csv': [
            '52_future_netbalance_KL_diagnostics.csv',
            '52_future_RAS_trade_diagnostics.csv',
        ],
    }
    optional_files = ['19a_historical_scrap_fit_series_1990_2024.csv']

    missing = [f for f in required if not (base / f).exists()]
    chosen_trade = {}
    for canonical, candidates in trade_aliases.items():
        hit = next((name for name in candidates if (base / name).exists()), None)
        if hit is None:
            missing.append(' or '.join(candidates))
        else:
            chosen_trade[canonical] = hit
    if missing:
        raise FileNotFoundError(
            'This publication-figure script requires outputs from the V71 primary20 net-balance-KL '
            '(or backward-compatible V70+) forward pipeline. Missing: ' + ', '.join(missing)
        )

    data = {f: pd.read_csv(base / f) for f in required}
    for canonical, actual in chosen_trade.items():
        data[canonical] = pd.read_csv(base / actual)
    native_prior = base / '45_BACI_HS7204_recent_prior.csv'
    if native_prior.is_file():
        prior = pd.read_csv(native_prior)
        if not {'exporter','importer','prior_flow_kt'}.issubset(prior.columns):
            raise RuntimeError('Original BACI prior file exists but its columns are invalid')
        prior.attrs['prior_provenance'] = 'full_global_baci_prior'
        data['45_BACI_HS7204_recent_prior.csv'] = prior
        print(f'[PRIOR] Loaded the original global BACI prior: {native_prior}', flush=True)
    else:
        prior = _recover_prior_from_kl_source_flows(data['49_future_RAS_trade_flows.csv'])
        data['45_BACI_HS7204_recent_prior.csv'] = prior
        print(f'[PRIOR] Standalone 45_BACI prior is absent. Recovered exact historical '
              f'prior on the source {prior.attrs["source_node_count"]}-node KL domain '
              f'from {prior.attrs["scope_year"]} source flow records '
              f'(not projected flow_kt).',flush=True)
    for f in optional_files:
        if (base / f).exists():
            data[f] = pd.read_csv(base / f)
    return data


def validate_final2020_pipeline_contract(data: dict[str, pd.DataFrame]):
    """Fail early if the figure script is pointed at a pre-final-2020 validation bundle.

    The updated paper defines the publication domain from the retrospective 2020–2024
    final-OOS fold only.  The patched V71 pipeline keeps the historical
    ``confirmatory_*`` column names as compatibility aliases, but also exports
    explicit ``final_2020_2024_*`` columns.  Checking both prevents a silent mix
    of old pooled-confirmatory results with the new figure logic.
    """
    by_country = data['43_rolling_origin_validation_by_country.csv'].copy()
    annual = data['41_rolling_origin_validation_annual.csv'].copy()
    coverage = data['44_error_threshold_coverage.csv'].copy()

    required = [
        'final_2020_2024_conditional_scrap_wape',
        'final_2020_2024_end_to_end_scrap_wape',
        'confirmatory_conditional_scrap_wape',
        'confirmatory_end_to_end_scrap_wape',
        'validated_20pct',
    ]
    missing = [c for c in required if c not in by_country.columns]
    if missing:
        raise RuntimeError(
            'The selected pipeline result predates the final-2020–2024 publication criterion. '
            'Missing columns in 43_rolling_origin_validation_by_country.csv: ' + ', '.join(missing) + '. '
            'Run the patched V71 final-2020 pipeline and use that result bundle.'
        )

    if 'primary_validation_window' in by_country.columns:
        windows = set(by_country['primary_validation_window'].dropna().astype(str).str.strip())
        if windows and windows != {'2020-2024'}:
            raise RuntimeError(
                '43_rolling_origin_validation_by_country.csv reports an unexpected primary_validation_window: '
                + ', '.join(sorted(windows))
            )

    final_cond = pd.to_numeric(by_country['final_2020_2024_conditional_scrap_wape'], errors='coerce')
    final_e2e = pd.to_numeric(by_country['final_2020_2024_end_to_end_scrap_wape'], errors='coerce')
    alias_cond = pd.to_numeric(by_country['confirmatory_conditional_scrap_wape'], errors='coerce')
    alias_e2e = pd.to_numeric(by_country['confirmatory_end_to_end_scrap_wape'], errors='coerce')

    def _same_numeric(a: pd.Series, b: pd.Series, tol: float = 1e-12) -> bool:
        aa = a.to_numpy(dtype=float)
        bb = b.to_numpy(dtype=float)
        same_nan = np.isnan(aa) & np.isnan(bb)
        same_num = np.isfinite(aa) & np.isfinite(bb) & (np.abs(aa - bb) <= tol)
        return bool(np.all(same_nan | same_num))

    if not _same_numeric(final_cond, alias_cond) or not _same_numeric(final_e2e, alias_e2e):
        raise RuntimeError(
            'The backward-compatible confirmatory_* aliases do not match the explicit final_2020_2024_* metrics. '
            'Refuse to render mixed-definition publication figures.'
        )

    # The publication-domain rule is defined directly by the two explicit final-OOS
    # metrics. Treat those columns as canonical.  The persisted ``validated_20pct``
    # flag is a convenience field written by the upstream pipeline and can become
    # stale when a result directory contains CSVs from slightly different pipeline
    # runs.  A stale flag must not prevent figure rendering or silently determine
    # the country domain.
    threshold_tol = 1e-12
    literal20 = (final_cond <= 0.20 + threshold_tol) & (final_e2e <= 0.20 + threshold_tol)
    literal20 = literal20.fillna(False).astype(bool)

    # Parse the stored flag defensively. ``astype(bool)`` would interpret the
    # strings 'False'/'0' as True because they are non-empty strings.
    stored_raw = by_country['validated_20pct']
    if pd.api.types.is_bool_dtype(stored_raw):
        stored20 = stored_raw.fillna(False).astype(bool)
    else:
        stored_norm = stored_raw.astype(str).str.strip().str.casefold()
        stored20 = stored_norm.isin({'true', '1', 'yes', 'y', 't'})
        stored20 = stored20.where(~stored_raw.isna(), False).astype(bool)

    mismatch = literal20.to_numpy(dtype=bool) != stored20.to_numpy(dtype=bool)
    if bool(np.any(mismatch)):
        bad_idx = by_country.index[mismatch]
        details = []
        for idx in bad_idx[:12]:
            country = str(by_country.at[idx, 'country'])
            c = final_cond.loc[idx]
            e = final_e2e.loc[idx]
            details.append(
                f'{country} (conditional={c:.6f}, end-to-end={e:.6f}, '
                f'stored={bool(stored20.loc[idx])}, recomputed={bool(literal20.loc[idx])})'
            )
        suffix = '' if len(bad_idx) <= 12 else f' ... +{len(bad_idx)-12} more'
        print(
            '[VALIDATION QA] WARNING: stored validated_20pct disagrees with the explicit '
            'final-2020–2024 20%/20% rule for: ' + '; '.join(details) + suffix
        )
        print('[VALIDATION QA] Using the explicit final-OOS metrics as the canonical publication domain in memory.')

    # Propagate the canonical mask back into the shared dataframe so every later
    # figure/helper uses exactly the same 20%/20% definition.  This does not modify
    # the source CSV on disk.
    data['43_rolling_origin_validation_by_country.csv'].loc[:, 'validated_20pct'] = literal20.to_numpy(dtype=bool)
    by_country.loc[:, 'validated_20pct'] = literal20.to_numpy(dtype=bool)
    canonical20 = literal20

    if 'fold' not in annual.columns or not annual['fold'].astype(str).eq('2020-2024').any():
        raise RuntimeError('41_rolling_origin_validation_annual.csv has no 2020-2024 final-OOS fold.')

    if {'rule', 'threshold_percent', 'n_countries'}.issubset(coverage.columns):
        z = coverage[(coverage['rule'].astype(str) == 'structural_plus_end_to_end') &
                     np.isclose(pd.to_numeric(coverage['threshold_percent'], errors='coerce'), 20.0)]
        if len(z):
            n20 = int(pd.to_numeric(z['n_countries'], errors='coerce').iloc[0])
            if n20 != int(canonical20.sum()):
                print(
                    f'[VALIDATION QA] WARNING: 44_error_threshold_coverage.csv reports {n20} countries '
                    f'at the 20% rule, while the explicit final-OOS metrics imply {int(canonical20.sum())}. '
                    'The explicit final-OOS metrics are used for all figures.'
                )

    print(f'[VALIDATION QA] final 2020–24 publication domain: {int(canonical20.sum())} countries; explicit-metric contract consistent.')

# =============================================================================
# V143: regenerate the 24-country net-balance-KL matrix from genuine V72/V73
# upstream outputs.  No re-fitting of the scrap model is needed: the historical
# and future country trajectories are unchanged.  Only the publication-domain
# trade solution and its derived Cu coverage are recomputed when required.
# This reproduces the exact V72 coordinate solver and 5-year-prior aggregation.
# =============================================================================

def _v143_prior_matrix(prior: pd.DataFrame, countries: list[str]):
    country_list=sorted(countries)
    nodes=country_list+['Rest of world']
    index={c:i for i,c in enumerate(nodes)}
    z=prior[['exporter','importer','prior_flow_kt']].copy()
    z['exporter']=z['exporter'].map(normalize_country)
    z['importer']=z['importer'].map(normalize_country)
    z['exporter']=z['exporter'].where(z['exporter'].isin(country_list),'Rest of world')
    z['importer']=z['importer'].where(z['importer'].isin(country_list),'Rest of world')
    z['prior_flow_kt']=pd.to_numeric(z['prior_flow_kt'],errors='coerce')
    z=z[(z['exporter']!=z['importer']) & z['prior_flow_kt'].gt(0)]
    z=z.groupby(['exporter','importer'],as_index=False)['prior_flow_kt'].sum()
    observed=np.zeros((len(nodes),len(nodes)),dtype=float)
    for r in z.itertuples(index=False):
        observed[index[r.exporter],index[r.importer]] += float(r.prior_flow_kt)
    pos=observed[observed>0]
    if not len(pos):
        raise RuntimeError('BACI five-year prior has no positive trade flows for the domain.')
    floor=max(float(np.median(pos))*1e-9,float(np.sum(pos))*1e-15,1e-12)
    P=observed.copy()
    mask=~np.eye(len(nodes),dtype=bool)
    P[mask & (P<=0)] = floor
    return P,observed,nodes,floor


def _v143_solve_kl(P: np.ndarray, g: np.ndarray):
    """Same cyclic KL-coordinate update as the source pipeline _solve_netbalance_kl_coordinate_v72."""
    P=np.asarray(P,dtype=float)
    g=np.asarray(g,dtype=float)
    if abs(float(g.sum()))>1e-8*max(1.0,float(np.abs(g).sum())):
        raise ValueError('Net import targets must sum to zero (including rest of world).')
    n=len(g)
    lam=np.zeros(n,float)
    X=P.copy()
    tol=max(1e-7,1e-10*max(1.0,float(np.max(np.abs(g)))))
    converged=False
    for iteration in range(1,20001):
        for i in range(n):
            imports=float(np.sum(X[:,i]))
            exports=float(np.sum(X[i,:]))
            gap=float(g[i])
            if imports<=0 or exports<=0:
                raise FloatingPointError('KL update found zero import/export support')
            disc=float(np.hypot(gap,2*np.sqrt(imports)*np.sqrt(exports)))
            y=(2.0*imports/(disc+gap)) if gap>=0 else ((disc-gap)/(2.0*exports))
            if not np.isfinite(y) or y<=0:
                raise FloatingPointError('Invalid KL coordinate factor')
            lam[i]+=np.log(y)
            X[i,:]*=y
            X[:,i]/=y
            X[i,i]=0.0
        lam-=lam.mean()
        if iteration%25==0:
            L=np.full_like(P,-np.inf)
            nonzero=P>0
            L[nonzero]=np.log(P[nonzero])
            X=np.exp(L + lam[:,None]-lam[None,:]); np.fill_diagonal(X,0.0)
        res=X.sum(axis=0)-X.sum(axis=1)-g
        if float(np.max(np.abs(res)))<=tol:
            converged=True
            break
    if not converged:
        raise RuntimeError(f'KL solve failed after {iteration} sweeps; residual={np.max(np.abs(res)):.3g}')
    return X,int(iteration),float(np.max(np.abs(res))),tol


def _v143_rebuild_trade(data:dict[str,pd.DataFrame]):
    by=data['43_rolling_origin_validation_by_country.csv']
    allowed=sorted(get_validation_country_set(by,'validated_20pct'))
    if not allowed:
        raise RuntimeError(f'Expected 24 validated countries excluding Slovenia; found {len(allowed)}')
    fut=data['22_future_scrap_generation_and_gap_2025_2035.csv'].copy()
    fut=fut[fut.country.isin(allowed)].copy()
    for k in ['scrap_generation_forecast_kt','scrap_use_requirement_forecast_kt']:
        fut[k]=pd.to_numeric(fut[k],errors='coerce')
    if fut[['scrap_generation_forecast_kt','scrap_use_requirement_forecast_kt']].isna().any().any():
        raise RuntimeError('Missing forecast supply/demand for one or more 24-country KL targets')
    fut['gap_kt']=fut['scrap_use_requirement_forecast_kt']-fut['scrap_generation_forecast_kt']
    fut['shortage_kt']=fut['gap_kt'].clip(lower=0)
    fut['surplus_kt']=(-fut['gap_kt']).clip(lower=0)
    fut['net_balance_kt']=-fut['gap_kt']
    fut['target_net_import_kt']=fut['gap_kt']
    fut['scrap_supply_kt']=fut['scrap_generation_forecast_kt']
    fut['scrap_use_kt']=fut['scrap_use_requirement_forecast_kt']
    fut['trade_constraint']='imports_minus_exports_equals_gap'
    fut['scope']='primary20'
    tcols=['scope','country','year','scrap_supply_kt','scrap_use_kt','gap_kt','shortage_kt','surplus_kt','net_balance_kt','target_net_import_kt','trade_constraint']
    targets=fut[tcols].sort_values(['year','country']).reset_index(drop=True)
    expected={int(y) for y in range(2025,2036)}
    years={int(y) for y in targets.year.unique()}
    if not expected.issubset(years):
        raise RuntimeError(f'Forecast targets missing years: {sorted(expected-years)}')
    for year,group in targets.groupby('year'):
        if set(group.country)!=set(allowed):
            raise RuntimeError(f'Forecast targets incomplete for {year}')

    P,observed,nodes,floor=_v143_prior_matrix(data['45_BACI_HS7204_recent_prior.csv'],allowed)
    node_index={n:i for i,n in enumerate(nodes)}
    frows=[];drows=[]
    for year,group in targets.groupby('year',sort=True):
        gap=group.set_index('country').loc[allowed,'gap_kt'].to_numpy(dtype=float)
        target=np.r_[gap,-float(gap.sum())]
        X,it,err,tol=_v143_solve_kl(P,target)
        denom=float(X.sum())
        floor_mask=(observed<=0)&(~np.eye(len(nodes),dtype=bool))
        for i,exporter in enumerate(nodes):
            for j,importer in enumerate(nodes):
                if i==j: continue
                flow=float(X[i,j])
                if flow<=0: continue
                frows.append({
                    'scope':'primary20','year':int(year),'exporter':exporter,'importer':importer,
                    'flow_kt':flow,'prior_flow_kt':float(observed[i,j]),
                    'effective_prior_kt':float(P[i,j]),'used_floor_support':bool(observed[i,j]<=0),
                    'method':'net_balance_minimum_generalized_KL',
                    'is_rest_of_world_edge':exporter=='Rest of world' or importer=='Rest of world',
                })
        drows.append({
            'scope':'primary20','year':int(year),'n_countries':len(allowed),'converged':True,
            'national_surplus_kt':float(np.maximum(-gap,0).sum()),
            'national_shortage_kt':float(np.maximum(gap,0).sum()),
            'rest_of_world_target_net_import_kt':float(target[-1]),
            'rest_of_world_projected_import_kt':float(X[:,-1].sum()),
            'rest_of_world_projected_export_kt':float(X[-1,:].sum()),
            'rest_of_world_projected_net_import_kt':float(X[:,-1].sum()-X[-1,:].sum()),
            'projected_total_flow_kt':denom,
            'prior_observed_total_flow_kt':float(observed.sum()),
            'projected_to_prior_gross_trade_ratio':denom/max(float(observed.sum()),1e-30),
            'support_floor_kt':floor,
            'flow_on_floor_support_kt':float(X[floor_mask].sum()),
            'flow_on_floor_support_share':float(X[floor_mask].sum())/max(denom,1e-30),
            'max_abs_balance_residual_kt':err,'tolerance_kt':tol,
            'coordinate_sweeps':it,
            'iterations':it,'row_error':np.nan,'column_error':np.nan,
            'allocated_trade_kt':denom,'trade_method':'net_balance_minimum_generalized_KL',
        })
    flows=pd.DataFrame(frows)
    cu=data['53_explicit_Cu_estimates_used.csv'].copy()
    cu['country']=cu['country'].map(normalize_country)
    cu['cu_content_pct']=pd.to_numeric(cu['cu_content_pct'],errors='coerce')
    cu=cu.drop_duplicates('country',keep='last')
    cmap=cu.set_index('country')['cu_content_pct'].to_dict()
    smap=cu.set_index('country')['cu_source'].to_dict() if 'cu_source' in cu else {}
    flows['exporter_cu_pct']=flows['exporter'].map(cmap)
    flows['exporter_cu_source']=flows['exporter'].map(smap)
    flows['cu_known']=np.isfinite(flows['exporter_cu_pct'])
    internal=flows[~flows['is_rest_of_world_edge']].copy()
    internal['known_flow_kt']=np.where(internal['cu_known'],internal['flow_kt'],0)
    internal['known_weighted_cu']=np.where(internal['cu_known'],internal['flow_kt']*internal['exporter_cu_pct'],0)
    expo=internal.groupby(['scope','year','importer'],as_index=False).agg(
        total_import_kt=('flow_kt','sum'),known_cu_import_kt=('known_flow_kt','sum'),
        known_cu_weighted_sum=('known_weighted_cu','sum'))
    expo['known_cu_flow_share']=np.divide(expo['known_cu_import_kt'],expo['total_import_kt'],
        out=np.zeros(len(expo)),where=expo['total_import_kt'].to_numpy()>0)
    expo['known_cu_weighted_mean_pct']=np.where(expo['known_cu_import_kt']>0,
        expo['known_cu_weighted_sum']/expo['known_cu_import_kt'],np.nan)
    if set(expo[expo.year==2035].importer)!=set(allowed):
        raise RuntimeError('Rebuilt Cu exposure does not cover the full 24-country modeled system')
    data['48_future_RAS_trade_balance_targets.csv']=targets
    data['49_future_RAS_trade_flows.csv']=flows
    data['52_future_RAS_trade_diagnostics.csv']=pd.DataFrame(drows)
    data['54_Cu_import_exposure.csv']=expo
    print(f'[KL REBUILD] Re-solved 2025–2035 with {len(allowed)} countries + Rest-of-world closure; '
          f'max net-balance residual={max(x["max_abs_balance_residual_kt"] for x in drows):.3g} kt.',flush=True)



# =============================================================================
# V146: explicit external countries, historical net-trade anchors, KL projection
# =============================================================================

def _v146_prepare_global_prior(data: dict[str, pd.DataFrame], baci_dir: Path | None):
    """Use full global BACI 2020-24 mean, optionally extend to 2019-24.

    IMPORTANT: an original global country-pair prior cannot be reconstructed
    from the old 25-country+ROW output, since the ROW aggregation loses the
    identities of external partners. Never silently invent disaggregated flows.
    """
    source=data['45_BACI_HS7204_recent_prior.csv']
    provenance=source.attrs.get('prior_provenance','')
    if provenance=='source_kl_scoped_prior':
        if baci_dir is None:
            raise FileNotFoundError(
                'The upstream 45_BACI_HS7204_recent_prior.csv is absent, and the 49 KL table '
                'only contains an aggregated Rest-of-world node. Individual external countries '
                'cannot be recovered from that table. Restore the original 45_BACI CSV in the '
                'pipeline results or supply BACI_4digits_2020..2024.pk in save2/BACI_ton.')
        pieces=[]
        for year in range(2020,2025):
            a=fig1_load_baci_year(baci_dir,year)
            if a.empty:
                raise FileNotFoundError(f'Global BACI prior absent; cannot reconstruct {year} from {baci_dir}')
            pieces.append(a)
        source=pd.concat(pieces,ignore_index=True).groupby(['exporter','importer'],as_index=False).flow_kt.sum()
        source=source.rename(columns={'flow_kt':'prior_flow_kt'})
        source['prior_flow_kt']/=5
        provenance='reconstructed_global_BACI_2020_2024'
    else:
        source=source[['exporter','importer','prior_flow_kt']].copy()
        provenance='source_global_BACI_2020_2024'
    source['exporter']=source['exporter'].map(fig1_canonical_country)
    source['importer']=source['importer'].map(fig1_canonical_country)
    source['prior_flow_kt']=pd.to_numeric(source['prior_flow_kt'],errors='coerce')
    source=source.dropna(subset=['exporter','importer','prior_flow_kt'])
    source=source[source.exporter.ne(source.importer) & source.prior_flow_kt.gt(0)]
    source=source.groupby(['exporter','importer'],as_index=False)['prior_flow_kt'].sum()
    if source.empty:
        raise ValueError('Empty global BACI historical prior.')
    years=list(range(2020,2025))
    if baci_dir is not None and (baci_dir/'BACI_4digits_2019.pk').is_file():
        d=fig1_load_baci_year(baci_dir,2019)
        if d.empty:
            raise RuntimeError('BACI_4digits_2019.pk exists but has no HS7204 trade.')
        d=d[['exporter','importer','flow_kt']].rename(columns={'flow_kt':'prior_flow_kt'})
        z=pd.concat([source.assign(prior_flow_kt=source.prior_flow_kt*5),d],ignore_index=True)
        source=z.groupby(['exporter','importer'],as_index=False)['prior_flow_kt'].sum()
        source['prior_flow_kt']/=6
        years=list(range(2019,2025))
        provenance='global_BACI_2019_2024_six_year_average'
    else:
        print('[EXTERNAL PRIOR] 2019 BACI raw file unavailable; using actual 2020–2024 five-year mean, NOT claiming 2019–2024.',flush=True)
    source.attrs['prior_provenance']=provenance
    source.attrs['prior_years']=years
    data['45_BACI_HS7204_recent_prior.csv']=source
    print(f'[EXTERNAL PRIOR] {len(source)} global bilateral pairs, {source.prior_flow_kt.sum()/1000:.2f} Mt/y, years={years}.',flush=True)
    return source


def _v146_ext_targets(baseline: np.ndarray, turnover: np.ndarray, total_external_target: float):
    """Minimum weighted quadratic change to historical external net imports.

    Minimize 1/2 sum_j ((b_j - historical_b_j)^2 / gross_turnover_j),
    subject to sum_j b_j = total_external_target and original sign preservation.
    For historically zero-net partners the target stays zero. A 1-kt turnover
    floor only stabilizes the Lagrange multiplier; it does not create exports.
    """
    from scipy.optimize import brentq
    b0=np.asarray(baseline,float); w=np.maximum(np.asarray(turnover,float),1.)
    sign=np.sign(b0)
    if not np.any(sign>0) or not np.any(sign<0):
        raise RuntimeError('External historical net balances lack both importer and exporter groups')
    def project(tau):
        z=b0+tau*w
        return np.where(sign>0,np.maximum(z,0.0),np.where(sign<0,np.minimum(z,0.0),0.0))
    lo,hi=-1.0,1.0
    for _ in range(80):
        if float(np.sum(project(lo)))<=total_external_target:break
        lo*=2
    for _ in range(80):
        if float(np.sum(project(hi)))>=total_external_target:break
        hi*=2
    if not(float(np.sum(project(lo)))<=total_external_target<=float(np.sum(project(hi)))):
        raise RuntimeError('Unable to satisfy exterior global balance while preserving signs')
    tau=brentq(lambda t:float(np.sum(project(t))-total_external_target),lo,hi,xtol=1e-13)
    b=project(tau)
    if abs(float(np.sum(b))-total_external_target)>1e-6:
        raise RuntimeError('External net-balance allocation failed total conservation check')
    return b,float(tau)


def _v146_rebuild_global_trade(data:dict[str,pd.DataFrame], baci_dir:Path|None):
    """Forecast the *24 country balances* only; other countries are scenario nodes.

    Historical external net balances are preserved as a minimum-adjustment
    benchmark, then adjusted only as required by worldwide net conservation.
    Given those balances, the unchanged generalized-KL projection determines
    bilateral volumes. No external future steel/scrap-production model is implied.
    """
    prior=_v146_prepare_global_prior(data,baci_dir)
    by=data['43_rolling_origin_validation_by_country.csv']
    allowed=sorted(get_validation_country_set(by,'validated_20pct'))
    if not allowed:
        raise RuntimeError('Expected 24 fixed model countries excluding Slovenia')
    all_nodes=sorted(set(prior.exporter)|set(prior.importer)|set(allowed))
    ext=sorted(set(all_nodes)-set(allowed)); nodes=allowed+ext
    n=len(nodes); ix={c:i for i,c in enumerate(nodes)}
    observed=np.zeros((n,n),float)
    for r in prior.itertuples(index=False):
        observed[ix[r.exporter],ix[r.importer]]+=float(r.prior_flow_kt)
    positive=observed[observed>0]
    floor=max(float(np.median(positive))*1e-9,float(positive.sum())*1e-15,1e-12)
    P=observed.copy()
    P[(P<=0)&(~np.eye(n,dtype=bool))]=floor
    b0=observed.sum(axis=0)-observed.sum(axis=1)
    gross=observed.sum(axis=0)+observed.sum(axis=1)
    nmod=len(allowed); b_ext0=b0[nmod:]
    fut=data['22_future_scrap_generation_and_gap_2025_2035.csv'].copy()
    fut['country']=fut['country'].map(normalize_country)
    fut=fut[fut.country.isin(allowed)].copy()
    for field in ['scrap_generation_forecast_kt','scrap_use_requirement_forecast_kt']:
        fut[field]=pd.to_numeric(fut[field],errors='coerce')
    if fut[['scrap_generation_forecast_kt','scrap_use_requirement_forecast_kt']].isna().any().any():
        raise RuntimeError('Missing modeled-country future supply or use forecast')
    fut['gap_kt']=fut.scrap_use_requirement_forecast_kt-fut.scrap_generation_forecast_kt
    fut['shortage_kt']=fut.gap_kt.clip(lower=0)
    fut['surplus_kt']=(-fut.gap_kt).clip(lower=0)
    fut['net_balance_kt']=-fut.gap_kt
    fut['target_net_import_kt']=fut.gap_kt
    fut['scrap_supply_kt']=fut.scrap_generation_forecast_kt
    fut['scrap_use_kt']=fut.scrap_use_requirement_forecast_kt
    fut['trade_constraint']='imports_minus_exports_equals_gap'
    fut['scope']='primary20'
    tcols=['scope','country','year','scrap_supply_kt','scrap_use_kt','gap_kt','shortage_kt','surplus_kt','net_balance_kt','target_net_import_kt','trade_constraint']
    targets=fut[tcols].sort_values(['year','country']).reset_index(drop=True)
    if set(targets.year.astype(int))!=set(range(2025,2036)):
        raise RuntimeError('Expected complete 2025–2035 future forecasts')
    cu=data['53_explicit_Cu_estimates_used.csv'].copy()
    cu['country']=cu.country.map(fig1_canonical_country)
    cu['cu_content_pct']=pd.to_numeric(cu['cu_content_pct'],errors='coerce')
    # Use precisely the same literature anchors as the publication map.
    cu=fig4_prepare_native_cu(cu)
    cmap=cu.set_index('country')['cu_content_pct'].to_dict()
    source_map=data['53_explicit_Cu_estimates_used.csv'].copy()
    source_map['country']=source_map.country.map(fig1_canonical_country)
    srcmap=source_map.drop_duplicates('country',keep='last').set_index('country')['cu_source'].to_dict() if 'cu_source' in source_map else {}
    fparts=[];drows=[];erows=[];hrows=[]
    for country in ext:
        j=ix[country]
        hrows.append({'country':country,'historical_net_import_kt':float(b0[j]),'historical_gross_trade_kt':float(gross[j]),
                      'historical_import_kt':float(observed[:,j].sum()),'historical_export_kt':float(observed[j,:].sum()),
                      'historical_sign':'importer' if b0[j]>0 else 'exporter' if b0[j]<0 else 'balanced',
                      'is_forecasted_country':False})
    historical_out=pd.DataFrame(hrows)
    for year,group in targets.groupby('year',sort=True):
        g=group.set_index('country').loc[allowed,'gap_kt'].to_numpy(float)
        ext_total=-float(g.sum())
        target_ext,tau=_v146_ext_targets(b_ext0,gross[nmod:],ext_total)
        b=np.r_[g,target_ext]
        if abs(b.sum())>1e-6:
            raise RuntimeError('Nonzero global net trade demand')
        X,it,err,tol=_v143_solve_kl(P,b)
        if err>max(tol,1e-5):
            raise RuntimeError('KL national net-balance failure')
        # Store genuine observed prior support, plus materially nonzero new links.
        # The omitted floor-supported links below 1e-5 kt per edge are retained
        # in the solver and counted in QA rather than discarded from constraints.
        row,col=np.where((observed>0)|(X>1e-5))
        keep=row!=col
        row,col=row[keep],col[keep]
        f=pd.DataFrame({'scope':'primary20','year':int(year),
                        'exporter':[nodes[i] for i in row], 'importer':[nodes[j] for j in col],
                        'flow_kt':X[row,col], 'prior_flow_kt':observed[row,col],
                        'effective_prior_kt':P[row,col], 'used_floor_support':observed[row,col]<=0,
                        'method':'explicit_external_net_anchor_minKL',
                        'is_rest_of_world_edge':False,
                        'is_external_trade_edge':(row>=nmod)|(col>=nmod)})
        f['exporter_cu_pct']=f.exporter.map(cmap)
        f['exporter_cu_source']=f.exporter.map(srcmap)
        f['cu_known']=np.isfinite(f.exporter_cu_pct)
        fparts.append(f)
        ext_hist_sum=float(b_ext0.sum())
        drows.append({'scope':'primary20','year':int(year),'n_countries':nmod,'n_external_countries':len(ext),
            'converged':True, 'national_surplus_kt':float(np.maximum(-g,0).sum()),
            'national_shortage_kt':float(np.maximum(g,0).sum()),
            'external_historical_net_import_kt':ext_hist_sum,'external_target_net_import_kt':ext_total,
            'external_total_required_adjustment_kt':ext_total-ext_hist_sum,'external_weighted_ls_multiplier':tau,
            'external_sign_flips':int(np.sum((np.sign(target_ext)!=np.sign(b_ext0))&(target_ext!=0))),
            'projected_total_flow_kt':float(X.sum()),'prior_observed_total_flow_kt':float(observed.sum()),
            'projected_to_prior_gross_trade_ratio':float(X.sum()/max(observed.sum(),1e-12)),
            'support_floor_kt':floor,'flow_on_floor_support_kt':float(X[observed<=0].sum()),
            'flow_on_floor_support_share':float(X[observed<=0].sum()/max(X.sum(),1e-12)),
            'unexported_micro_flow_kt':float(X.sum()-f.flow_kt.sum()),
            'max_abs_balance_residual_kt':float(err),'tolerance_kt':float(tol),
            'coordinate_sweeps':it,'iterations':it,'trade_method':'explicit_external_net_anchor_minKL'})
        for country,bi in zip(ext,target_ext):
            j=ix[country]
            erows.append({'scope':'primary20','year':int(year),'country':country,
                          'historical_net_import_kt':float(b0[j]),'target_net_import_kt':float(bi),
                          'adjustment_kt':float(bi-b0[j]),'historical_gross_trade_kt':float(gross[j]),
                          'projected_net_import_kt':float(X[:,j].sum()-X[j,:].sum()),
                          'external_country_has_no_fitted_scrap_forecast':True})
        print(f'[KL 24+external] {year}: 24 modeled + {len(ext)} external, global gap {g.sum()/1000:+.2f} Mt, '
              f'outside adjustment {(ext_total-ext_hist_sum)/1000:+.2f} Mt, residual {err:.2e} kt.',flush=True)
    flows=pd.concat(fparts,ignore_index=True)
    internal=flows[flows.importer.isin(allowed)].copy()
    internal['known_flow_kt']=np.where(internal.cu_known,internal.flow_kt,0.0)
    internal['known_weighted_cu']=np.where(internal.cu_known,internal.flow_kt*internal.exporter_cu_pct,0.0)
    expo=internal.groupby(['scope','year','importer'],as_index=False).agg(
        total_import_kt=('flow_kt','sum'),known_cu_import_kt=('known_flow_kt','sum'),
        known_cu_weighted_sum=('known_weighted_cu','sum'))
    expo['known_cu_flow_share']=np.where(expo.total_import_kt>0,expo.known_cu_import_kt/expo.total_import_kt,0.)
    expo['known_cu_weighted_mean_pct']=np.where(expo.known_cu_import_kt>0,expo.known_cu_weighted_sum/expo.known_cu_import_kt,np.nan)
    if set(expo.loc[expo.year.eq(2035),'importer'])!=set(allowed):
        raise RuntimeError('2035 Cu importer table incomplete for 24 modeled countries')
    data['48_future_RAS_trade_balance_targets.csv']=targets
    data['49_future_RAS_trade_flows.csv']=flows
    data['52_future_RAS_trade_diagnostics.csv']=pd.DataFrame(drows)
    data['54_Cu_import_exposure.csv']=expo
    data['_v146_external_history']=historical_out
    data['_v146_external_targets']=pd.DataFrame(erows)
    data['_v146_trade_note']={
        'history_years':prior.attrs.get('prior_years'),
        'n_model_countries':nmod,'n_external_country_nodes':len(ext),
        'external_baseline_is_forecast':False,
        'external_optimization':'weighted quadratic adjustment of historical net imports with sign preservation, followed by unchanged generalized-KL network projection',
        'external_weight':'historical country gross international trade',
        'limitation':'External export growth is not capacity validated. World balance and trade allocation are conditional scenarios.',
    }
    print(f'[TRADE QA] all 11 years solved; {len(ext)} external countries retained by name, no aggregate ROW; '
          f'max residual={max(x["max_abs_balance_residual_kt"] for x in drows):.3g} kt.',flush=True)


def validate_external_trade_result(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Verify nodal closure, exterior anchoring, and Cu/import consistency.

    The published flow CSV omits micro-edges below 1e-5 kt to keep file sizes
    manageable. Consequently checks on the saved table allow <0.001 kt
    numerical truncation, while solver residuals must satisfy their own
    recorded convergence tolerances.
    """
    flow = data['49_future_RAS_trade_flows.csv']
    targets = data['48_future_RAS_trade_balance_targets.csv']
    exterior = data['_v146_external_targets']
    cu = data['54_Cu_import_exposure.csv']
    history = data['_v146_external_history']
    domain = get_validation_country_set(data['43_rolling_origin_validation_by_country.csv'])
    outside = set(history.country)
    expected_years = set(range(2025, 2036))
    assert bool(domain)
    assert len(outside) > 0 and not (domain & outside)
    assert set(flow.year) == expected_years
    assert set(targets.year) == expected_years
    assert set(exterior.year) == expected_years
    assert set(cu.year) == expected_years
    if 'Rest of world' in set(flow.exporter) | set(flow.importer):
        raise RuntimeError('An aggregate ROW node leaked into the explicit-exterior solution')
    results = []
    for year in sorted(expected_years):
        f = flow.loc[flow.year.eq(year)]
        t = targets.loc[targets.year.eq(year)].set_index('country')
        e = exterior.loc[exterior.year.eq(year)].set_index('country')
        c = cu.loc[cu.year.eq(year)].set_index('importer')
        if set(t.index) != domain or set(e.index) != outside or set(c.index) != domain:
            raise RuntimeError(f'Country-domain mismatch in {year} KL/Cu result')
        imports = f.groupby('importer').flow_kt.sum()
        exports = f.groupby('exporter').flow_kt.sum()
        net = imports.sub(exports, fill_value=0.0)
        modeled_error = (net.reindex(sorted(domain), fill_value=0.) -
                         t.target_net_import_kt.reindex(sorted(domain))).abs().max()
        external_error = (net.reindex(sorted(outside), fill_value=0.) -
                          e.target_net_import_kt.reindex(sorted(outside))).abs().max()
        cu_gross_error = (imports.reindex(sorted(domain), fill_value=0.) -
                          c.total_import_kt.reindex(sorted(domain))).abs().max()
        model_sum = float(t.target_net_import_kt.sum())
        exterior_sum = float(e.target_net_import_kt.sum())
        norm = max(abs(model_sum), abs(exterior_sum), 1.)
        sign = np.sign(e.historical_net_import_kt.to_numpy(float))
        sign_new = np.sign(e.target_net_import_kt.to_numpy(float))
        sign_flips = int(np.sum((sign * sign_new) < 0))
        if abs(model_sum + exterior_sum) > 1e-9 * norm:
            raise RuntimeError(f'Unbalanced global net trade in {year}')
        if max(float(modeled_error), float(external_error), float(cu_gross_error)) > 1e-3:
            raise RuntimeError(f'Published flow/Cu residual too large in {year}: model {modeled_error}, outside {external_error}, Cu {cu_gross_error} kt')
        if sign_flips:
            raise RuntimeError(f'External net-trade sign flips in {year}')
        results.append({'year': year, 'modeled_countries':len(domain),
                        'external_countries':len(outside),
                        'modeled_target_net_import_kt':model_sum,
                        'external_target_net_import_kt':exterior_sum,
                        'external_historical_net_import_kt':float(e.historical_net_import_kt.sum()),
                        'external_total_adjustment_kt':float(e.adjustment_kt.sum()),
                        'published_model_max_balance_error_kt':float(modeled_error),
                        'published_external_max_balance_error_kt':float(external_error),
                        'cu_import_reconciliation_error_kt':float(cu_gross_error),
                        'external_net_sign_flips':sign_flips,
                        'all_partner_gross_to_modeled_kt':float(imports.reindex(sorted(domain),fill_value=0.).sum())})
    result = pd.DataFrame(results)
    print('[GLOBAL TRADE QA] 11 years; explicit external country counts verified; '
          'all model/external balances, sign constraints, and Cu gross imports agree to <0.001 kt.', flush=True)
    return result


def _v146_world_import_baseline(data:dict[str,pd.DataFrame],domain:set[str]):
    """Compare the same worldwide exporter set in observed prior and scenario."""
    domain=set(map(fig1_canonical_country,domain))
    prior=data['45_BACI_HS7204_recent_prior.csv'].copy()
    prior['exporter']=prior.exporter.map(fig1_canonical_country)
    prior['importer']=prior.importer.map(fig1_canonical_country)
    s=prior[prior.importer.isin(domain)&prior.exporter.ne(prior.importer)].copy()
    x=s.groupby('importer',as_index=False).prior_flow_kt.sum().rename(columns={'importer':'country','prior_flow_kt':'current_internal_import_kt'})
    x=pd.DataFrame({'country':sorted(domain)}).merge(x,on='country',how='left').fillna({'current_internal_import_kt':0.0})
    yrs=prior.attrs.get('prior_years',[2020,2021,2022,2023,2024])
    period=f'{min(yrs)}–{max(yrs)}'
    label=f'{min(yrs)}–{str(max(yrs))[-2:]} mean'
    x['baseline_period']=period
    x['baseline_source']='observed_global_BACI_prior'
    x['historical_scope']='all exporter countries to retained model importers'
    coverage={'baseline_label':label,'baseline_period':period,'source':'observed_global_BACI_prior',
       'baseline_internal_trade_kt':float(s.prior_flow_kt.sum()),
       'baseline_all_pairs_kt':float(prior.prior_flow_kt.sum()),
       'baseline_internal_share_of_available_pairs':float(s.prior_flow_kt.sum()/prior.prior_flow_kt.sum()),
       'baseline_all_pairs_is_global':True,'n_model_countries':len(domain),
       'n_internal_pairs_positive':len(s),'baseline_zeros':sorted(x.loc[x.current_internal_import_kt.le(0),'country'])}
    return x,coverage

def _v143_ensure_fixed_domain(data:dict[str,pd.DataFrame]):
    """Use a valid 24-country trade result unchanged, or re-solve an old V72 result."""
    valid=get_validation_country_set(data['43_rolling_origin_validation_by_country.csv'])
    tar=data['48_future_RAS_trade_balance_targets.csv']
    if 'scope' in tar.columns: tar=tar[tar.scope.astype(str).eq('primary20')]
    used=set(tar.country.map(normalize_country).dropna())
    flows=data['49_future_RAS_trade_flows.csv']
    if 'scope' in flows.columns:flows=flows[flows.scope.astype(str).eq('primary20')]
    nonrow=(set(flows.exporter.dropna())|set(flows.importer.dropna()))-{'Rest of world'}
    expo=data['54_Cu_import_exposure.csv']
    if 'scope' in expo.columns:expo=expo[expo.scope.astype(str).eq('primary20')]
    eco=set(expo.importer.dropna())
    is_correct=used==valid and nonrow==valid and eco==valid and bool(valid)
    if is_correct:
        print('[DOMAIN] Reusing internally consistent 24-country KL result from source.',flush=True)
    else:
        print('[DOMAIN] Input upstream result contains obsolete trade domain; rebuilding 24-country KL/Cu from observed prior.',flush=True)
        _v143_rebuild_trade(data)
    validate_fixed_domain_trade_scope(data)


def validate_fixed_domain_trade_scope(data: dict[str, pd.DataFrame]):
    """Verify the canonical 24-country *trade* scope; full 31-country forecasts are allowed.

    File 22 stores future forecasts for all 31 fitted countries, not only the 24
    countries selected for publication.  It is not evidence of country-domain
    leakage.  The KL target/flow tables and Cu summary, on the other hand, must
    represent the 24 validated countries (plus the Rest-of-world closure node
    in the gross trade flow matrix).  This routine checks those tables only.
    """
    by_country = data['43_rolling_origin_validation_by_country.csv'].copy()
    valid = get_validation_country_set(by_country, preferred='validated_20pct')
    if not valid:
        raise RuntimeError('Publication domain is empty.')

    future = data['22_future_scrap_generation_and_gap_2025_2035.csv']
    if not valid.issubset(set(future['country'].dropna().astype(str))):
        raise RuntimeError('Future production forecast cache lacks one or more validated countries.')

    checks = [
        ('48_future_RAS_trade_balance_targets.csv', 'country'),
        ('54_Cu_import_exposure.csv', 'importer' if 'importer' in data['54_Cu_import_exposure.csv'].columns else 'country'),
        ('49_future_RAS_trade_flows.csv', 'exporter'),
        ('49_future_RAS_trade_flows.csv', 'importer'),
    ]
    problems = []
    for key, col in checks:
        df = data[key]
        if 'scope' in df.columns:
            df = df[df['scope'].astype(str).eq('primary20')]
        vals = {normalize_country(v) for v in df[col].dropna().astype(str)}
        allowed = set(valid) | ({'Rest of world'} if '49_future' in key else set())
        extras = sorted(v for v in vals if v not in allowed)
        missing = sorted(v for v in valid if v not in vals)
        if extras or missing:
            problems.append(f'{key}:{col} -> extra={extras}, missing={missing}')
    if problems:
        raise RuntimeError('Fixed-domain trade / Cu QA failed: ' + ' | '.join(problems))
    print('[DOMAIN QA] 24 validated countries, Slovenia excluded from KL trade/Cu tables; full historical/future cache is permitted.')



def save_figure(fig: plt.Figure, outbase: Path):
    _warn_text_overlaps(fig, outbase.name)
    _warn_out_of_canvas(fig, outbase.name)
    fig.savefig(outbase.with_suffix('.png'), facecolor='white', bbox_inches=None)
    fig.savefig(outbase.with_suffix('.pdf'), facecolor='white', bbox_inches=None)
    plt.close(fig)





def _warn_out_of_canvas(fig: plt.Figure, figure_name: str, tolerance_px: float = 2.0):
    """Report text that is actually clipped by the saved figure canvas."""
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        canvas = fig.get_window_extent(renderer=renderer)
        bad = []
        for t in fig.findobj(match=lambda x: isinstance(x, matplotlib.text.Text)):
            if not t.get_visible() or not str(t.get_text()).strip():
                continue
            try:
                bb = t.get_window_extent(renderer=renderer)
            except Exception:
                continue
            if bb.width <= 0 or bb.height <= 0:
                continue
            overflow = max(canvas.x0 - bb.x0, bb.x1 - canvas.x1, canvas.y0 - bb.y0, bb.y1 - canvas.y1, 0.0)
            if overflow > tolerance_px:
                bad.append((overflow, str(t.get_text())))
        if bad:
            bad.sort(reverse=True)
            print(f'[CANVAS QA] {figure_name}: {len(bad)} text items extend outside canvas.')
            for overflow, label in bad[:12]:
                print(f"  outside {overflow:.0f}px: '{label[:80]}'")
        else:
            print(f'[CANVAS QA] {figure_name}: no text outside canvas.')
    except Exception as exc:
        print(f'[CANVAS QA] {figure_name}: skipped ({exc})')


def _warn_text_overlaps(fig: plt.Figure, figure_name: str, min_area_px: float = 20.0):
    """Best-effort layout QA with panel-awareness.

    Earlier versions compared every text object in the whole figure, which produced
    misleading warnings between unrelated panels. This version compares texts when
    they belong to the same axes, to a figure-level text, or to axes whose display
    rectangles actually overlap/touch. It remains diagnostic only.
    """
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_bboxes = {ax: ax.get_window_extent(renderer=renderer) for ax in fig.axes}

        def axes_are_neighbors(ax1, ax2, tolerance_px=4.0):
            if ax1 is None or ax2 is None:
                return True
            if ax1 is ax2:
                return True
            b1, b2 = axes_bboxes.get(ax1), axes_bboxes.get(ax2)
            if b1 is None or b2 is None:
                return False
            # Expanded rectangles: only truly adjacent/overlapping panels are compared.
            x_overlap = min(b1.x1+tolerance_px, b2.x1+tolerance_px) - max(b1.x0-tolerance_px, b2.x0-tolerance_px)
            y_overlap = min(b1.y1+tolerance_px, b2.y1+tolerance_px) - max(b1.y0-tolerance_px, b2.y0-tolerance_px)
            return x_overlap > 0 and y_overlap > 0

        texts = [x for x in fig.findobj(match=Text) if x.get_visible() and str(x.get_text()).strip()]
        boxes = []
        for txt in texts:
            try:
                b = txt.get_window_extent(renderer=renderer)
            except Exception:
                continue
            if b.width > 0 and b.height > 0:
                boxes.append((txt, b, getattr(txt, 'axes', None)))

        warnings = []
        for i in range(len(boxes)):
            ti, bi, ai = boxes[i]
            for j in range(i+1, len(boxes)):
                tj, bj, aj = boxes[j]
                if not axes_are_neighbors(ai, aj):
                    continue
                x0, y0 = max(bi.x0, bj.x0), max(bi.y0, bj.y0)
                x1, y1 = min(bi.x1, bj.x1), min(bi.y1, bj.y1)
                area = max(0.0, x1-x0) * max(0.0, y1-y0)
                if area >= min_area_px:
                    warnings.append((str(ti.get_text()), str(tj.get_text()), area))
        if warnings:
            warnings.sort(key=lambda x: x[2], reverse=True)
            print(f'[LAYOUT QA] {figure_name}: {len(warnings)} text-overlap candidates.')
            for a, b, area in warnings[:12]:
                print(f'  overlap {area:.0f}px²: {a!r} <> {b!r}')
        else:
            print(f'[LAYOUT QA] {figure_name}: no substantial text overlaps detected.')
    except Exception as exc:
        print(f'[LAYOUT QA] {figure_name}: skipped ({exc})')


def panel_label(ax, label: str, x=-0.10, y=1.04):
    ax.text(
        x, y, str(label).lower(),
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE,
        fontweight=PANEL_LABEL_WEIGHT,
        fontfamily=PANEL_LABEL_FONTFAMILY,
        fontstyle=PANEL_LABEL_STYLE,
        va='top', ha='left', clip_on=False,
    )


def panel_label_fig(fig: plt.Figure, ax, label: str, x_ref: float | None = None, dx: float = 0.022, dy: float = 0.008):
    bbox = ax.get_position()
    xa = bbox.x0 if x_ref is None else x_ref
    fig.text(
        xa - dx, bbox.y1 + dy, str(label).lower(),
        fontsize=PANEL_LABEL_SIZE,
        fontweight=PANEL_LABEL_WEIGHT,
        fontfamily=PANEL_LABEL_FONTFAMILY,
        fontstyle=PANEL_LABEL_STYLE,
        ha='left', va='top'
    )



def apply_axis_style(ax, xlabel: str | None = None, ylabel: str | None = None, *,
                     grid_axis: str | None = 'both', tick_pad: float = 2.5):
    """Apply consistent label, tick, and grid styling across panels."""
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=FS_AXIS_LABEL)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=FS_AXIS_LABEL)
    ax.tick_params(axis='both', labelsize=FS_TICK, width=DEFAULT_SPINE_W, pad=tick_pad)
    for spine in ax.spines.values():
        spine.set_linewidth(DEFAULT_SPINE_W)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=GRID_ALPHA)


def add_inline_header(ax, text: str, *, x: float = 0.02, y: float = 0.97, ha: str = 'left'):
    """Small in-panel identifier used instead of verbose subplot titles."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va='top',
            fontsize=FS_INLINE_HEADER, fontweight='bold', color='#222222')


def rolling_mean(y, window=5):
    return pd.Series(y).rolling(window, min_periods=1).mean().to_numpy()


def kt_to_mt(x):
    return np.asarray(x, dtype=float) / 1000.0

AXIS_BREAK_THRESHOLD_PCT = 100.0
AXIS_COMPRESS_SPAN_PCT = 60.0


def compress_above_threshold(values, threshold=AXIS_BREAK_THRESHOLD_PCT, span=AXIS_COMPRESS_SPAN_PCT):
    """Piecewise axis transform: linear up to `threshold`, log-compressed above it."""
    arr = np.asarray(values, dtype=float)
    out = arr.copy()
    mask = np.isfinite(arr) & (arr > threshold)
    out[mask] = threshold + span * np.log10(arr[mask] / threshold)
    return out


def expanded_axis_ticks(max_value, threshold=AXIS_BREAK_THRESHOLD_PCT):
    ticks = [0, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    max_value = float(max_value) if np.isfinite(max_value) else threshold
    return [t for t in ticks if t <= max(max_value * 1.02, threshold)]


def add_axis_break_marker(ax, orientation: str, threshold_plot_value: float):
    """Draw a small double-slash marker on the axis where the scale changes."""
    if orientation == 'x':
        x0, x1 = ax.get_xlim()
        if x1 <= x0:
            return
        frac = (threshold_plot_value - x0) / (x1 - x0)
        if not (0.02 < frac < 0.98):
            return
        kwargs = dict(transform=ax.transAxes, color='#666666', clip_on=False, lw=1.0)
        ax.plot([frac - 0.012, frac - 0.004], [-0.020, 0.018], **kwargs)
        ax.plot([frac + 0.004, frac + 0.012], [-0.020, 0.018], **kwargs)
    elif orientation == 'y':
        y0, y1 = ax.get_ylim()
        if y1 <= y0:
            return
        frac = (threshold_plot_value - y0) / (y1 - y0)
        if not (0.02 < frac < 0.98):
            return
        kwargs = dict(transform=ax.transAxes, color='#666666', clip_on=False, lw=1.0)
        ax.plot([-0.020, 0.018], [frac - 0.012, frac - 0.004], **kwargs)
        ax.plot([-0.020, 0.018], [frac + 0.004, frac + 0.012], **kwargs)


def wape(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    m = np.isfinite(actual) & np.isfinite(pred)
    if not m.any():
        return np.nan
    denom = np.abs(actual[m]).sum()
    if denom == 0:
        return np.nan
    return np.abs(pred[m] - actual[m]).sum() / denom


def crop_trade_map_image(img: Image.Image) -> Image.Image:
    w, h = img.size
    left = int(0.005 * w)
    right = int(0.995 * w)
    top = int(0.105 * h)
    bottom = int(0.99 * h)
    return img.crop((left, top, right, bottom))



def add_forced_explicit_cu_map_labels(ax):
    """Ensure important explicit-Cu exporters remain labeled after map cropping."""
    for country, spec in FORCED_CU_MAP_LABELS.items():
        ax.annotate(
            country,
            xy=spec['xy'], xycoords='axes fraction',
            xytext=spec['xytext'], textcoords='axes fraction',
            ha='left', va='center', fontsize=8.7, color='#222222',
            arrowprops=dict(arrowstyle='-', color='#555555', lw=0.7, shrinkA=2, shrinkB=2),
            bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.78),
            zorder=20,
        )


def get_primary_validation_column(by_country: pd.DataFrame, preferred: tuple[str, ...] = ('validated_20pct', 'expanded_20pct', 'within20', 'primary20', 'validated_15pct')) -> str | None:
    for cand in preferred:
        if cand in by_country.columns:
            series = by_country[cand]
            if bool(pd.Series(series).fillna(False).astype(bool).any()):
                return cand
    return None


def get_validation_mask(by_country: pd.DataFrame, preferred: str = 'validated_20pct') -> pd.Series:
    """Return the main figure-domain inclusion mask, preferring the 20%/20% publication rule."""
    if preferred in by_country.columns:
        mask = by_country[preferred].fillna(False).astype(bool)
        if bool(mask.any()):
            return mask
    fallback = get_primary_validation_column(by_country)
    if fallback is not None:
        return by_country[fallback].fillna(False).astype(bool)
    return pd.Series(False, index=by_country.index)


def get_validation_country_set(by_country: pd.DataFrame, preferred: str = 'validated_20pct') -> set:
    mask = get_validation_mask(by_country, preferred=preferred)
    return set(by_country.loc[mask, 'country'])


def choose_available_scope(df: pd.DataFrame, preferred: tuple[str, ...] = ('primary20', 'sensitivity20', 'expanded_20pct', 'within20', 'primary15', 'legacy15')) -> str | None:
    if 'scope' not in df.columns:
        return None
    scopes = [str(s) for s in df['scope'].dropna().astype(str).unique().tolist()]
    for cand in preferred:
        if cand in scopes:
            return cand
    return scopes[0] if scopes else None


def choose_representatives(by_country: pd.DataFrame) -> list[str]:
    validated = get_validation_country_set(by_country)
    reps = [c for c in REPRESENTATIVE_COUNTRIES if c in validated]
    if len(reps) < 4:
        mask = get_validation_mask(by_country)
        extras = by_country[mask].sort_values('latest_G_kt', ascending=False)['country'].tolist()
        for c in extras:
            if c not in reps:
                reps.append(c)
            if len(reps) >= 4:
                break
    return reps[:4]


def choose_secondary_countries(by_country: pd.DataFrame, curves: pd.DataFrame, exclude: list[str], n: int = 4) -> list[str]:
    validated = get_validation_country_set(by_country)
    curve_ok = {c for c, g in curves.groupby('country') if g['normalized_release_weight'].notna().any()}
    pool = validated & curve_ok
    chosen = []
    for c in SECONDARY_COMPARE_CANDIDATES:
        if c in pool and c not in exclude:
            chosen.append(c)
        if len(chosen) >= n:
            return chosen
    mask = get_validation_mask(by_country)
    extras = by_country[mask & (~by_country['country'].isin(exclude))].sort_values('latest_G_kt', ascending=False)['country'].tolist()
    for c in extras:
        if c in pool and c not in chosen:
            chosen.append(c)
        if len(chosen) >= n:
            break
    return chosen[:n]


def _kernel_mean_lag(curves: pd.DataFrame, country: str) -> float:
    cc = curves[curves['country'] == country].copy()
    cc['normalized_release_weight'] = pd.to_numeric(cc['normalized_release_weight'], errors='coerce')
    cc['lag'] = pd.to_numeric(cc['lag'], errors='coerce')
    cc = cc[cc['normalized_release_weight'].notna() & cc['lag'].notna()]
    weight_sum = float(cc['normalized_release_weight'].sum())
    if cc.empty or weight_sum <= 0:
        return float('nan')
    return float((cc['lag'] * cc['normalized_release_weight']).sum() / weight_sum)


def choose_grouped_remaining_countries(by_country: pd.DataFrame, curves: pd.DataFrame, refit: pd.DataFrame,
                                      exclude: list[str]) -> list[str]:
    """Return the non-representative validated countries in grouped scientific order.

    Ordering rule:
    1) prompt-only validated countries (effective K = 0) first;
    2) all remaining delayed-kernel countries sorted by mean lag ascending.

    Any validated prompt-only systems remain visible despite having no delayed-
    release kernel; all delayed-kernel systems then follow by increasing mean lag.
    """
    validated = get_validation_country_set(by_country, preferred='validated_20pct')
    pool = [c for c in validated if c not in set(exclude)]

    ref_cols = refit.columns
    k_col = 'final_refit_effective_K' if 'final_refit_effective_K' in ref_cols else ('validated_effective_K' if 'validated_effective_K' in ref_cols else None)
    ref_sub = refit[refit['country'].isin(pool)].copy()
    if k_col is None:
        ref_sub['_effective_k'] = np.nan
    else:
        ref_sub['_effective_k'] = pd.to_numeric(ref_sub[k_col], errors='coerce')
    k_map = ref_sub.set_index('country')['_effective_k'].to_dict()

    prompt_only = []
    with_kernel = []
    for c in pool:
        kval = k_map.get(c, np.nan)
        if pd.notna(kval) and int(round(float(kval))) == 0:
            prompt_only.append(c)
        else:
            with_kernel.append(c)

    # Preserve a deterministic and interpretable order for prompt-only systems.
    prompt_order_hint = ['India', 'Slovakia']
    prompt_only = sorted(prompt_only, key=lambda c: (prompt_order_hint.index(c) if c in prompt_order_hint else 999, c))

    with_kernel = sorted(with_kernel, key=lambda c: (_kernel_mean_lag(curves, c), c))
    return prompt_only + with_kernel


def get_kernel_summary(curves: pd.DataFrame, refit_row: pd.Series, country: str) -> dict[str, float | int | bool]:
    cc = curves[curves['country'] == country].sort_values('lag').copy()
    cc['normalized_release_weight'] = pd.to_numeric(cc['normalized_release_weight'], errors='coerce')
    cc['lag'] = pd.to_numeric(cc['lag'], errors='coerce')
    has_kernel = bool(cc['normalized_release_weight'].notna().any()) and float(cc['normalized_release_weight'].fillna(0).sum()) > 0
    if has_kernel:
        mean_lag = float((cc['lag'] * cc['normalized_release_weight']).sum() / max(cc['normalized_release_weight'].sum(), 1e-12))
        peak_idx = cc['normalized_release_weight'].idxmax()
        peak_lag = int(cc.loc[peak_idx, 'lag']) if pd.notna(peak_idx) else -1
    else:
        mean_lag = float('nan')
        peak_lag = -1
    alpha = float(pd.to_numeric(refit_row.get('alpha_production', np.nan), errors='coerce'))
    beta_sum = float(pd.to_numeric(refit_row.get('beta_sum', np.nan), errors='coerce'))
    recovery_rate = beta_sum
    return {
        'has_kernel': has_kernel,
        'mean_lag': mean_lag,
        'peak_lag': peak_lag,
        'recovery_rate': recovery_rate,
    }


def draw_country_kernel_panel(ax, curves: pd.DataFrame, refit_row: pd.Series, country: str, *, show_xlabel: bool):
    summary = get_kernel_summary(curves, refit_row, country)
    if summary['has_kernel']:
        cc = curves[curves['country'] == country].sort_values('lag').copy()
        cc['normalized_release_weight'] = pd.to_numeric(cc['normalized_release_weight'], errors='coerce')
        cc['lag'] = pd.to_numeric(cc['lag'], errors='coerce')
        ax.plot(cc['lag'], cc['normalized_release_weight'], color=COL['validated'], linewidth=1.70)
        ax.fill_between(cc['lag'], 0, cc['normalized_release_weight'], color=COL['band'], alpha=0.8)
        ax.set_xlim(-0.2, 35.5)
        ymax = max(0.05, float(cc['normalized_release_weight'].max()) * 1.15)
        ax.set_ylim(0, ymax)
        apply_axis_style(ax, xlabel='Lag (years)' if show_xlabel else '', ylabel='Normalized weight', grid_axis='both')
        if show_xlabel:
            ax.xaxis.labelpad = 2.0
        txt = (f"Peak lag {summary['peak_lag']} y\n"
               f"Mean lag {summary['mean_lag']:.1f} y\n"
               f"Effective recovery {100*summary['recovery_rate']:.0f}%")
        ax.text(0.03, 0.96, txt, transform=ax.transAxes, ha='left', va='top', fontsize=FS_ANNOT,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.6))
    else:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(DEFAULT_SPINE_W)
            spine.set_color('#666666')
        ax.set_facecolor('white')
        ax.text(0.05, 0.95, 'Prompt-only model', transform=ax.transAxes, ha='left', va='top',
                fontsize=FS_INLINE_HEADER - 0.1, fontweight='bold')
        ax.text(0.05, 0.69,
                'Effective K = 0\nNo delayed-release kernel selected\nEffective recovery 0%',
                transform=ax.transAxes, ha='left', va='top', fontsize=FS_ANNOT,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.6))
        if show_xlabel:
            ax.set_xlabel('Lag (years)', fontsize=FS_AXIS_LABEL, labelpad=2.0)
        ax.set_ylabel('Normalized weight', fontsize=FS_AXIS_LABEL, labelpad=2.5)
        ax.tick_params(axis='both', which='both', length=0)
    ax.text(0.98, 0.97, country, transform=ax.transAxes, ha='right', va='top', fontsize=FS_INLINE_HEADER, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.60, pad=1.2))


def get_oos_series(annual: pd.DataFrame, country: str, start_year: int = 2020, end_year: int = 2024) -> pd.DataFrame:
    sub = annual[(annual['country'] == country) & (annual['year'].between(start_year, end_year))].copy()
    if sub.empty:
        return pd.DataFrame(columns=['year', 'oos_G'])

    # Publication panels must show exactly the same untouched 2020–2024 final-OOS
    # forecast used by the primary applicability criterion.  Prefer the explicit
    # fold label; retain the old role-based ordering only as a defensive fallback.
    if 'fold' in sub.columns:
        final = sub[sub['fold'].astype(str).eq('2020-2024')].copy()
        if not final.empty:
            sub = final
    if 'fold_role' in sub.columns:
        role_order = pd.Categorical(sub['fold_role'], categories=['confirmatory', 'selection'], ordered=True)
        sub = sub.assign(_role_order=role_order).sort_values(['year', '_role_order'])
    else:
        sub = sub.sort_values('year')
    sub = sub.drop_duplicates('year', keep='first')
    return sub[['year', 'end_to_end_G_forecast_kt']].rename(columns={'end_to_end_G_forecast_kt': 'oos_G'})


def build_country_panel_data(raw: pd.DataFrame, future: pd.DataFrame, annual: pd.DataFrame, curves: pd.DataFrame,
                             refit: pd.DataFrame, by_country: pd.DataFrame, country: str, start_year: int = 1990,
                             fit_series: pd.DataFrame | None = None):
    if fit_series is None or fit_series.empty:
        raise ValueError('Exact historical fit series is required; no reconstruction fallback is allowed.')
    sub = fit_series[fit_series['country'] == country].copy()
    if sub.empty:
        raise ValueError(f'No exact saved historical fit series for {country}')
    fit_df = sub.rename(columns={
        'observed_G_kt': 'G',
        'fitted_G_kt': 'fit_G',
        'observed_MA5_kt': 'obs_ma5',
        'fitted_MA5_kt': 'fit_ma5',
    })
    needed = ['year', 'G', 'fit_G', 'obs_ma5', 'fit_ma5']
    missing = [c for c in needed if c not in fit_df.columns]
    if missing:
        raise ValueError(f'Historical fit series is missing columns: {missing}')
    fit_df = fit_df[needed].copy()
    fit_df = fit_df[fit_df['year'].between(start_year, 2024)].sort_values('year')
    fit_df = fit_df.merge(get_oos_series(annual, country, 2020, 2024), on='year', how='left')
    valid_rows = by_country[by_country['country'] == country]
    refit_rows = refit[refit['country'] == country]
    if valid_rows.empty or refit_rows.empty:
        raise ValueError(f'Missing validation/refit summary for {country}')
    valid_row = valid_rows.iloc[0]
    refit_row = refit_rows.iloc[0]
    fut_c = future[(future['country'] == country) & future['year'].between(2025, 2035)].sort_values('year').copy()
    return fit_df, fut_c, valid_row, refit_row


def add_oos_and_forecast_background(ax):
    ax.axvspan(2020.0, 2024.99, color=COL['oos_bg'], alpha=0.95, zorder=0)
    ax.axvspan(2024.99, 2035.5, color=COL['forecast_bg'], alpha=0.95, zorder=0)
    ax.axvline(2020, color='#A0A0A0', linestyle=':', linewidth=0.9)
    ax.axvline(2025, color='#A0A0A0', linestyle=':', linewidth=0.9)


def plot_country_fit(ax, fit_df: pd.DataFrame, fut_c: pd.DataFrame, country: str, valid_row: pd.Series, refit_row: pd.Series):
    add_oos_and_forecast_background(ax)
    x = fit_df['year'].to_numpy()
    obs = fit_df['G'].to_numpy(dtype=float)
    fit = fit_df['fit_G'].to_numpy(dtype=float)
    ax.plot(x, kt_to_mt(obs), color=COL['obs_faint'], linewidth=0.90, label='Observed annual')
    ax.plot(x, kt_to_mt(fit_df['obs_ma5']), color=COL['obs'], linewidth=1.70, label='Observed MA5')
    ax.plot(x, kt_to_mt(fit), color=COL['fit'], linewidth=0.95, label='Fitted annual')
    ax.plot(x, kt_to_mt(fit_df['fit_ma5']), color=COL['fit_ma'], linewidth=1.50, linestyle='--', label='Fitted MA5')
    oos = fit_df[['year', 'oos_G']].dropna()
    if not oos.empty:
        ax.plot(oos['year'], kt_to_mt(oos['oos_G']), color=COL['oos'], linewidth=1.40, marker='o', markersize=2.9, label='2020–24 end-to-end OOS')
    if not fut_c.empty:
        anchor = fit_df.loc[fit_df['year'] == 2024, 'G']
        anchor_v = float(anchor.iloc[-1]) if not anchor.empty else np.nan
        x_f = np.r_[2024, fut_c['year'].to_numpy()]
        y_f = np.r_[anchor_v, fut_c['scrap_generation_forecast_kt'].to_numpy(dtype=float)]
        ax.fill_between(fut_c['year'], kt_to_mt(fut_c['scrap_generation_low_TSU_kt']), kt_to_mt(fut_c['scrap_generation_high_TSU_kt']), color=COL['future_band'], alpha=1.0, label='Future sensitivity band')
        ax.plot(x_f, kt_to_mt(y_f), color=COL['future'], linewidth=1.65, linestyle='--', label='2025–35 forecast')
    all_y = list(kt_to_mt(obs[np.isfinite(obs)])) + list(kt_to_mt(fit[np.isfinite(fit)]))
    if not fut_c.empty:
        all_y += list(kt_to_mt(fut_c['scrap_generation_high_TSU_kt'].to_numpy(dtype=float)))
        all_y += list(kt_to_mt(fut_c['scrap_generation_low_TSU_kt'].to_numpy(dtype=float)))
    if all_y:
        ymin = max(0, min(all_y) * 0.92 if min(all_y) > 0 else min(all_y) * 1.08)
        ymax = max(all_y) * 1.10
        ax.set_ylim(ymin, max(ymax, ymin + 1))
    ax.set_xlim(1990, 2035)
    apply_axis_style(ax, ylabel='Scrap generation (Mt)', grid_axis='both')
    fit_wape = 100 * float(refit_row['full_history_fit_wape'])
    # Derive the displayed error from the exact 2020–24 OOS series drawn in this
    # panel, rather than from a summary alias.  This guarantees visual/numeric
    # agreement even if validation-summary column names change again later.
    oos_eval = fit_df[['year', 'G', 'oos_G']].copy()
    oos_eval = oos_eval[oos_eval['year'].between(2020, 2024)].dropna(subset=['G', 'oos_G'])
    e2e_wape = 100 * wape(oos_eval['G'], oos_eval['oos_G']) if not oos_eval.empty else np.nan
    ax.text(0.98, 0.97, country, transform=ax.transAxes, ha='right', va='top', fontsize=FS_INLINE_HEADER, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.60, pad=1.2))
    ax.text(0.02, 0.97, f'Fit WAPE {fit_wape:.1f}%\nE2E 2020–24 {e2e_wape:.1f}%', transform=ax.transAxes, ha='left', va='top', fontsize=FS_ANNOT, bbox=dict(facecolor='white', edgecolor='none', alpha=0.72, pad=1.8))


def repair_country_encoding(name: str) -> str:
    """Repair common UTF-8-as-Latin1 mojibake in BACI country names.

    Only return a changed string if its bytes decode as valid UTF-8. This
    consolidates e.g. CuraÃ§ao/Curaçao and CÃ´te d'Ivoire/Côte d'Ivoire.
    """
    s = str(name).strip()
    if not any(marker in s for marker in ('Ã', 'Â', 'â')):
        return s
    for encoding in ('latin1', 'cp1252'):
        try:
            fixed = s.encode(encoding).decode('utf-8')
            if fixed and fixed != s:
                return fixed
        except (UnicodeError, ValueError):
            pass
    return s


def normalize_country(name):
    if pd.isna(name):
        return name
    s = repair_country_encoding(name)
    return COUNTRY_ALIAS_LOOKUP.get(s.casefold(), s)


def build_recent_trade_summary(flows: pd.DataFrame) -> pd.DataFrame:
    df = flows.copy()
    df['exporter'] = df['exporter'].map(normalize_country)
    df['importer'] = df['importer'].map(normalize_country)
    imports = df.groupby('importer', as_index=False)['prior_flow_kt'].sum().rename(columns={'importer': 'country', 'prior_flow_kt': 'current_import_kt'})
    exports = df.groupby('exporter', as_index=False)['prior_flow_kt'].sum().rename(columns={'exporter': 'country', 'prior_flow_kt': 'current_export_kt'})
    trade = imports.merge(exports, on='country', how='outer').fillna(0.0)
    trade['current_net_import_kt'] = trade['current_import_kt'] - trade['current_export_kt']
    return trade


def aggregate_system_balance_current(raw: pd.DataFrame, by_country: pd.DataFrame, year: int = 2024) -> dict:
    validated = get_validation_country_set(by_country)
    df = raw[(raw['country'].isin(validated)) & (raw['year'] == year)].copy()
    df = df[np.isfinite(df['G']) & np.isfinite(df['scrap_use_actual'])].copy()
    df['gap'] = df['scrap_use_actual'] - df['G']
    shortage = df[df['gap'] > 0].copy()
    surplus = df[df['gap'] <= 0].copy()
    shortage_generation = float(shortage['G'].sum())
    shortage_use = float(shortage['scrap_use_actual'].sum())
    surplus_generation = float(surplus['G'].sum())
    surplus_use = float(surplus['scrap_use_actual'].sum())
    shortage_need = float((shortage['gap']).sum())
    surplus_exportable = float((surplus['G'] - surplus['scrap_use_actual']).sum())
    balancing_trade = min(shortage_need, surplus_exportable)
    residual_surplus = max(surplus_exportable - balancing_trade, 0.0)
    return {
        'year': year,
        'scope_label': 'validated forecasting domain',
        'surplus_generation': surplus_generation,
        'shortage_generation': shortage_generation,
        'surplus_use': surplus_use,
        'shortage_use': shortage_use,
        'balancing_trade': balancing_trade,
        'residual_surplus': residual_surplus,
        'total_generation': float(df['G'].sum()),
        'total_use': float(df['scrap_use_actual'].sum()),
    }


def aggregate_system_balance_future(future: pd.DataFrame, by_country: pd.DataFrame, year: int = 2035) -> dict:
    validated = get_validation_country_set(by_country)
    df = future[(future['country'].isin(validated)) & (future['year'] == year)].copy()
    df['generation'] = df['scrap_generation_forecast_kt']
    df['use'] = df['scrap_use_requirement_forecast_kt']
    df['gap'] = df['use'] - df['generation']
    shortage = df[df['gap'] > 0].copy()
    surplus = df[df['gap'] <= 0].copy()
    shortage_generation = float(shortage['generation'].sum())
    shortage_use = float(shortage['use'].sum())
    surplus_generation = float(surplus['generation'].sum())
    surplus_use = float(surplus['use'].sum())
    shortage_need = float(shortage['gap'].sum())
    surplus_exportable = float((surplus['generation'] - surplus['use']).sum())
    balancing_trade = min(shortage_need, surplus_exportable)
    residual_surplus = max(surplus_exportable - balancing_trade, 0.0)
    return {
        'year': year,
        'scope_label': 'validated forecasting domain',
        'surplus_generation': surplus_generation,
        'shortage_generation': shortage_generation,
        'surplus_use': surplus_use,
        'shortage_use': shortage_use,
        'balancing_trade': balancing_trade,
        'residual_surplus': residual_surplus,
        'total_generation': float(df['generation'].sum()),
        'total_use': float(df['use'].sum()),
    }


def _draw_flow(ax, x0, x1, y0a, y0b, y1a, y1b, color, alpha=0.8):
    verts = [
        (x0, y0a),
        (x0 + 0.18 * (x1 - x0), y0a),
        (x1 - 0.18 * (x1 - x0), y1a),
        (x1, y1a),
        (x1, y1b),
        (x1 - 0.18 * (x1 - x0), y1b),
        (x0 + 0.18 * (x1 - x0), y0b),
        (x0, y0b),
        (x0, y0a),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    path = MplPath(verts, codes)
    patch = PathPatch(path, facecolor=color, edgecolor='none', alpha=alpha)
    ax.add_patch(patch)


def draw_system_sankey(ax, stats: dict, title: str):
    vals_src = {
        'Surplus-country\ngeneration': stats['surplus_generation'],
        'Shortage-country\ngeneration': stats['shortage_generation'],
    }
    vals_dst = {
        'Domestic use in\nsurplus countries': stats['surplus_use'],
        'Domestic use in\nshortage countries': stats['shortage_use'],
        'Residual surplus /\nexternal exports': stats['residual_surplus'],
    }
    total = max(sum(vals_src.values()), sum(vals_dst.values()), 1.0)
    usable_h = 0.80
    top = 0.90
    pad = 0.06
    src_heights = {k: usable_h * v / total for k, v in vals_src.items()}
    dst_heights = {k: usable_h * v / total for k, v in vals_dst.items()}

    src_pos = {}
    y = top
    for k in vals_src:
        h = src_heights[k]
        src_pos[k] = (y - h, y)
        y -= h + pad
    dst_pos = {}
    y = top
    for k in vals_dst:
        h = dst_heights[k]
        dst_pos[k] = (y - h, y)
        y -= h + pad

    x0, x1 = 0.05, 0.16
    xr0, xr1 = 0.84, 0.95
    for k, (ya, yb) in src_pos.items():
        ax.add_patch(Rectangle((x0, ya), x1 - x0, yb - ya, facecolor='#C8D5E6', edgecolor='white', linewidth=1.0))
        ax.text(x0 - 0.015, 0.5 * (ya + yb), k, ha='right', va='center', fontsize=9.2)
        ax.text(x1 + 0.01, 0.5 * (ya + yb), f"{kt_to_mt(vals_src[k]):.1f} Mt", ha='left', va='center', fontsize=8.9)
    for k, (ya, yb) in dst_pos.items():
        ax.add_patch(Rectangle((xr0, ya), xr1 - xr0, yb - ya, facecolor='#E6E6E6', edgecolor='white', linewidth=1.0))
        ax.text(xr0 - 0.01, 0.5 * (ya + yb), f"{kt_to_mt(vals_dst[k]):.1f} Mt", ha='right', va='center', fontsize=8.9)
        ax.text(xr1 + 0.015, 0.5 * (ya + yb), k, ha='left', va='center', fontsize=9.2)

    flows = [
        ('Surplus-country\ngeneration', 'Domestic use in\nsurplus countries', stats['surplus_use'], COL['validated'], 0.65),
        ('Surplus-country\ngeneration', 'Domestic use in\nshortage countries', stats['balancing_trade'], COL['future'], 0.82),
        ('Surplus-country\ngeneration', 'Residual surplus /\nexternal exports', stats['residual_surplus'], COL['surplus'], 0.72),
        ('Shortage-country\ngeneration', 'Domestic use in\nshortage countries', stats['shortage_generation'], COL['shortage'], 0.60),
    ]
    src_cursor = {k: src_pos[k][0] for k in src_pos}
    dst_cursor = {k: dst_pos[k][0] for k in dst_pos}
    for s, d, val, color, alpha in flows:
        if val <= 0:
            continue
        h = usable_h * val / total
        y0a, y0b = src_cursor[s], src_cursor[s] + h
        y1a, y1b = dst_cursor[d], dst_cursor[d] + h
        _draw_flow(ax, x1, xr0, y0a, y0b, y1a, y1b, color=color, alpha=alpha)
        src_cursor[s] += h
        dst_cursor[d] += h
        if d == 'Domestic use in\nshortage countries' and s == 'Surplus-country\ngeneration':
            ax.text(0.50, 0.5 * ((y0a + y0b + y1a + y1b) / 2), f"Balancing trade\n{kt_to_mt(val):.1f} Mt", ha='center', va='center', fontsize=8.8, color='#234',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.72))

    ax.text(0.50, 0.985, f"Total generation: {kt_to_mt(stats['total_generation']):.1f} Mt    Total use: {kt_to_mt(stats['total_use']):.1f} Mt", ha='center', va='top', fontsize=9.2)
    ax.set_title(title, pad=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')


# =============================================================================
# Publication Figure 1 replacement: global steel-scrap generation and trade structure
# =============================================================================

FIG1_HISTORY_START = 2000
FIG1_HISTORY_END = 2024
FIG1_REGION_ORDER = ['Asia', 'Europe', 'North America', 'Other regions']
FIG1_REGION_COLORS = {
    'Asia': '#3B82C4',
    'Europe': '#E17C05',
    'North America': '#4DAF4A',
    'Other regions': '#9B59B6',
}
FIG1_DARK_OVERLAY = '#222222'
FIG1_TEXT_DARK = '#222222'
FIG1_TEXT_MID = '#5A5A5A'
FIG1_GRID = '#D0D0D0'
FIG1_COUNTRY_REGION_OVERRIDE = {
    'China': 'Asia', 'India': 'Asia', 'Japan': 'Asia', 'South Korea': 'Asia',
    'Vietnam': 'Asia', 'Thailand': 'Asia', 'Indonesia': 'Asia', 'Taiwan': 'Asia',
    'Malaysia': 'Asia', 'Pakistan': 'Asia', 'Bangladesh': 'Asia', 'Singapore': 'Asia',
    'Other Asia, nes': 'Asia', 'Other Asia': 'Asia',
    'Türkiye': 'Europe', 'Germany': 'Europe', 'Italy': 'Europe', 'France': 'Europe',
    'United Kingdom': 'Europe', 'Spain': 'Europe', 'Poland': 'Europe', 'Sweden': 'Europe',
    'Austria': 'Europe', 'Belgium': 'Europe', 'Netherlands': 'Europe',
    'Czech Republic': 'Europe', 'Russia': 'Europe', 'Romania': 'Europe', 'Ukraine': 'Europe',
    'Slovakia': 'Europe', 'Luxembourg': 'Europe', 'Hungary': 'Europe', 'Norway': 'Europe',
    'Portugal': 'Europe', 'Switzerland': 'Europe', 'Slovenia': 'Europe', 'Other Europe, nes': 'Europe',
    'United States': 'North America', 'Canada': 'North America', 'Mexico': 'North America',
    'Other North America, nes': 'North America',
    'Other Africa, nes': 'Other regions', 'Other Oceania, nes': 'Other regions',
    'Other America, nes': 'Other regions', 'Other Americas, nes': 'Other regions',
    'Brazil': 'Other regions', 'South Africa': 'Other regions', 'Australia': 'Other regions',
    'Egypt': 'Other regions', 'Iran': 'Other regions', 'Saudi Arabia': 'Other regions',
}


def fig1_canonical_country(x):
    if pd.isna(x):
        return x
    s = repair_country_encoding(x)
    sl = s.casefold()
    extra = {
        'republic of korea': 'South Korea',
        'rep. of korea': 'South Korea',
        'korea, rep.': 'South Korea',
        'korea, republic of': 'South Korea',
        'korea rep.': 'South Korea',
        'korea': 'South Korea',
        'united states of america': 'United States',
        'usa': 'United States',
        'russian federation': 'Russia',
        'viet nam': 'Vietnam',
        'uk': 'United Kingdom',
        'turkey': 'Türkiye',
        'turkiye': 'Türkiye',
        'türkiye': 'Türkiye',
        'tã¼rkiye': 'Türkiye',
        'tÃ¼rkiye'.casefold(): 'Türkiye',
    }
    if sl in extra:
        return extra[sl]
    return COUNTRY_ALIAS_LOOKUP.get(sl, s)


def resolve_baci_dir(explicit: str | None) -> Optional[Path]:
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    candidates.extend([
        (ROOT.parent / 'save2' / 'BACI_ton').resolve(),
        (ROOT.parent.parent / 'save2' / 'BACI_ton').resolve(),
        (Path.cwd().resolve().parent / 'save2' / 'BACI_ton').resolve(),
    ])
    for p in candidates:
        if p.is_dir() and any(p.glob('BACI_4digits_*.pk')):
            return p
    return None


def fig1_normalize_region(continent, country: str) -> str:
    country = fig1_canonical_country(country)
    if country in FIG1_COUNTRY_REGION_OVERRIDE:
        return FIG1_COUNTRY_REGION_OVERRIDE[country]
    c = '' if pd.isna(continent) else str(continent).strip().casefold()
    if 'asia' in c:
        return 'Asia'
    if 'europe' in c:
        return 'Europe'
    if 'north america' in c or c in {'northern america', 'america, north'}:
        return 'North America'
    return 'Other regions'


def complete_historical_scrap_gaps(raw: pd.DataFrame) -> pd.DataFrame:
    """Plotting-only completion of isolated gaps; never modify model inputs.

    Use the arithmetic mean of the two adjacent calendar years for missing S,
    then reconstruct missing G = S + E - I with that year's national trade.
    No extrapolation, no interpolation across multi-year gaps, and no fabricated
    trade. An existing finite value is never replaced. Decisions use the original
    series, not previously filled values.
    """
    df = raw.copy().reset_index(drop=True)
    df['year'] = pd.to_numeric(df['year'], errors='coerce').astype('Int64')
    cols = ['G', 'scrap_use_actual', 'scrap_import_kt', 'scrap_export_kt']
    if not set(cols).issubset(df.columns):
        raise RuntimeError('Historical completion requires G, S and national trade columns')
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    if df.duplicated(['country', 'year']).any():
        raise RuntimeError('Duplicate country-year in historical aggregation')
    df['historical_gap_filled'] = False
    df['historical_gap_method'] = ''
    df['historical_use_before_kt'] = np.nan
    df['historical_use_after_kt'] = np.nan
    for country, g in df.groupby('country', sort=False):
        original = g.set_index('year')
        for idx in g.index[~np.isfinite(g[['G', 'scrap_use_actual']]).all(axis=1)]:
            year = int(df.at[idx, 'year'])
            if not {year - 1, year + 1}.issubset(original.index):
                continue
            # Complete only isolated gaps in the paired historical series.
            adjacent = original.loc[[year - 1, year + 1], ['G', 'scrap_use_actual']].to_numpy(float)
            if not np.isfinite(adjacent).all() or (adjacent < 0).any():
                continue
            imp, exp = df.loc[idx, ['scrap_import_kt', 'scrap_export_kt']].to_numpy(float)
            if not np.isfinite([imp, exp]).all() or min(imp, exp) < 0:
                continue
            old_s, old_g = df.loc[idx, ['scrap_use_actual', 'G']].to_numpy(float)
            s_val = float(old_s) if np.isfinite(old_s) else float(adjacent[:, 1].mean())
            g_val = s_val + exp - imp
            if not np.isfinite([s_val, g_val]).all() or min(s_val, g_val) < 0:
                continue
            if np.isfinite(old_g) and not np.isclose(old_g, g_val, rtol=1e-10, atol=1e-6):
                continue
            if not np.isfinite(old_s):
                df.at[idx, 'scrap_use_actual'] = s_val
            if not np.isfinite(old_g):
                df.at[idx, 'G'] = g_val
            df.at[idx, 'historical_gap_filled'] = True
            df.at[idx, 'historical_gap_method'] = ('adjacent_year_mean_use_then_mass_balance'
                                                   if not np.isfinite(old_s) else 'mass_balance_observed_use')
            df.at[idx, 'historical_use_before_kt'] = adjacent[0, 1]
            df.at[idx, 'historical_use_after_kt'] = adjacent[1, 1]
    return df


def historical_gap_audit(hist: pd.DataFrame) -> pd.DataFrame:
    cols = ['country','year','G','scrap_use_actual','scrap_import_kt','scrap_export_kt',
            'historical_use_before_kt','historical_use_after_kt','historical_gap_method']
    return hist.loc[hist.historical_gap_filled, cols].sort_values(['country','year']).copy()


def fig1_read_hist(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df['country'] = df['country'].map(fig1_canonical_country)
    df['year'] = pd.to_numeric(df['year'], errors='coerce').astype('Int64')
    # Include adjacent years outside the plotting interval for isolated-gap checks.
    df = df[df.year.between(FIG1_HISTORY_START-1, FIG1_HISTORY_END+1)].copy()
    df = complete_historical_scrap_gaps(df)
    if 'continent' in df.columns:
        df['region4'] = [fig1_normalize_region(ct, c) for ct, c in zip(df['continent'], df['country'])]
    else:
        df['region4'] = [fig1_normalize_region(None, c) for c in df['country']]
    df = df[df.year.between(FIG1_HISTORY_START, FIG1_HISTORY_END)].copy()
    df['fig1_gap_filled'] = df['historical_gap_filled']
    valid = np.isfinite(df[['G','scrap_use_actual']]).all(axis=1)
    complete = df.loc[valid].groupby('country').year.nunique()
    cohort = set(complete[complete == FIG1_HISTORY_END-FIG1_HISTORY_START+1].index)
    if not cohort:
        raise RuntimeError('No complete historical country cohort for Fig1')
    return df[df.country.isin(cohort)].copy()


def fig1_hs4_string(x) -> str:
    s = str(x).strip()
    try:
        s = str(int(float(s)))
    except Exception:
        pass
    return s.zfill(4)[-4:]


def fig1_load_baci_year(baci_dir: Path, year: int, scale: float = 0.001) -> pd.DataFrame:
    p = baci_dir / f'BACI_4digits_{int(year)}.pk'
    if not p.exists():
        return pd.DataFrame(columns=['exporter', 'importer', 'year', 'flow_kt'])
    with p.open('rb') as f:
        obj = pickle.load(f)
    rows = []
    if isinstance(obj, dict):
        for hs, od in obj.items():
            if fig1_hs4_string(hs) != '7204' or not isinstance(od, dict):
                continue
            for src, inner in od.items():
                if not isinstance(inner, dict):
                    continue
                s = fig1_canonical_country(src)
                for dst, val in inner.items():
                    d = fig1_canonical_country(dst)
                    try:
                        w = float(val) * float(scale)
                    except Exception:
                        continue
                    if s and d and s != d and np.isfinite(w) and w > 0:
                        rows.append((s, d, int(year), w))
    if not rows:
        return pd.DataFrame(columns=['exporter', 'importer', 'year', 'flow_kt'])
    z = pd.DataFrame(rows, columns=['exporter', 'importer', 'year', 'flow_kt'])
    return z.groupby(['exporter', 'importer', 'year'], as_index=False)['flow_kt'].sum()


def fig1_load_trade_snapshot(base_dir: Path, data: dict[str, pd.DataFrame], baci_dir: Optional[Path], year: int):
    if baci_dir is not None:
        d = fig1_load_baci_year(baci_dir, year)
        if len(d):
            return d, f'BACI HS7204, {year}'
    raise FileNotFoundError(f'Fig1 requires actual annual BACI HS7204 for {year}; supply BACI_4digits_{year}.pk via --baci-dir')


def fig1_build_region_map(hist: pd.DataFrame) -> dict[str, str]:
    z = (
        hist[['country', 'region4', 'year']]
        .dropna()
        .sort_values(['country', 'year'])
        .groupby('country')
        .tail(1)
    )
    m = dict(zip(z['country'], z['region4']))
    return m


def fig1_observed_region(hist: pd.DataFrame, year: int) -> pd.DataFrame:
    d = hist[hist['year'].eq(year)][['region4', 'G', 'scrap_use_actual']].copy()
    return (
        d.groupby('region4', as_index=False)[['G', 'scrap_use_actual']]
        .sum()
        .set_index('region4')
        .reindex(FIG1_REGION_ORDER)
        .fillna(0)
        .reset_index()
    )


def fig1_trade_region_table(trade: pd.DataFrame, region_map: dict[str, str]) -> pd.DataFrame:
    if trade.empty:
        return pd.DataFrame(columns=['src_region', 'dst_region', 'flow_kt'])
    d = trade[trade.exporter.isin(region_map) & trade.importer.isin(region_map)].copy()
    d['src_region'] = d['exporter'].map(lambda c: region_map.get(c, FIG1_COUNTRY_REGION_OVERRIDE.get(c, 'Other regions')))
    d['dst_region'] = d['importer'].map(lambda c: region_map.get(c, FIG1_COUNTRY_REGION_OVERRIDE.get(c, 'Other regions')))
    return d.groupby(['src_region', 'dst_region'], as_index=False)['flow_kt'].sum()


def fig1_region_trade_totals(rt: pd.DataFrame) -> pd.DataFrame:
    ex = rt.groupby('src_region', as_index=False)['flow_kt'].sum().rename(columns={'src_region': 'region4', 'flow_kt': 'exports_kt'})
    im = rt.groupby('dst_region', as_index=False)['flow_kt'].sum().rename(columns={'dst_region': 'region4', 'flow_kt': 'imports_kt'})
    out = pd.DataFrame({'region4': FIG1_REGION_ORDER}).merge(ex, on='region4', how='left').merge(im, on='region4', how='left').fillna(0)
    return out


def fig1_rgba(hex_color: str, alpha: float):
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)) + (alpha,)


def fig1_draw_ribbon(ax, x0, x1, y0a, y0b, y1a, y1b, color, alpha=0.55, zorder=1):
    dx = x1 - x0
    verts = [
        (x0, y0a),
        (x0 + 0.36*dx, y0a),
        (x1 - 0.36*dx, y1a),
        (x1, y1a),
        (x1, y1b),
        (x1 - 0.36*dx, y1b),
        (x0 + 0.36*dx, y0b),
        (x0, y0b),
        (x0, y0a),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=fig1_rgba(color, alpha), edgecolor='none', zorder=zorder))


def fig1_system_positions(values: dict[str, float], common_total: float, *, top=0.765, bottom=0.090, gap=0.017):
    usable = top - bottom - gap * (len(FIG1_REGION_ORDER) - 1)
    scale = usable / max(common_total, 1e-9)
    pos = {}
    y = top
    for reg in FIG1_REGION_ORDER:
        h = max(float(values.get(reg, 0.0)), 0.0) * scale
        pos[reg] = (y - h, y)
        y -= h + gap
    return pos


def fig1_region_label_text(reg: str) -> str:
    return 'N. America' if reg == 'North America' else reg


def fig1_draw_history_panel(ax: plt.Axes, hist: pd.DataFrame):
    d = (
        hist.groupby(['year', 'region4'], as_index=False)['G']
        .sum()
        .pivot(index='year', columns='region4', values='G')
        .reindex(columns=FIG1_REGION_ORDER)
        .fillna(0)
    )
    d = d.loc[(d.index >= FIG1_HISTORY_START) & (d.index <= FIG1_HISTORY_END)]
    ax.stackplot(
        d.index,
        *[(d[r] / 1000.0).values for r in FIG1_REGION_ORDER],
        colors=[FIG1_REGION_COLORS[r] for r in FIG1_REGION_ORDER],
        labels=FIG1_REGION_ORDER,
        alpha=0.95,
        linewidth=0.0,
    )
    # Keep the reference lines below the legend zone so they do not cut through legend entries such as North America.
    for x in [2000, 2024]:
        ax.axvline(x, ymin=0.0, ymax=0.84, color=FIG1_TEXT_MID, lw=FIG1_REF_LINE_W, ls=(0, (2.8, 2.4)), alpha=0.95, zorder=5)
    ax.set_xlim(FIG1_HISTORY_START, FIG1_HISTORY_END+0.60)
    ax.margins(x=0)
    ax.set_ylim(bottom=0)
    ax.set_xticks(sorted(set([FIG1_HISTORY_START, *[y for y in range(1990,2025,5) if FIG1_HISTORY_START<=y<=FIG1_HISTORY_END], FIG1_HISTORY_END])))
    ax.set_xlabel('Year', labelpad=1)
    ax.set_ylabel('Steel scrap generation (Mt)', labelpad=1.0)
    ax.yaxis.set_label_coords(-0.040, 0.5)
    ax.tick_params(axis='both', labelsize=FS_TICK, pad=2.0)
    ax.grid(axis='y', color=FIG1_GRID, alpha=0.34, linewidth=0.45)
    ax.set_axisbelow(True)
    ax.legend(
        ncol=4, frameon=False, loc='upper left',
        bbox_to_anchor=(0.005, 0.995), borderaxespad=0.0,
        handlelength=1.7, columnspacing=1.25,
    )
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


def fig1_draw_structure_trade_snapshot(ax: plt.Axes, hist: pd.DataFrame, trade: pd.DataFrame, year: int):
    ro = fig1_observed_region(hist, year).set_index('region4')
    region_map = fig1_build_region_map(hist)
    rt = fig1_trade_region_table(trade, region_map)
    tt = fig1_region_trade_totals(rt).set_index('region4') if len(rt) else pd.DataFrame(index=FIG1_REGION_ORDER, data={'exports_kt': 0.0, 'imports_kt': 0.0})

    gen = {r: float(ro.loc[r, 'G']) for r in FIG1_REGION_ORDER}
    use = {r: float(ro.loc[r, 'scrap_use_actual']) for r in FIG1_REGION_ORDER}
    ex = {r: float(tt.loc[r, 'exports_kt']) for r in FIG1_REGION_ORDER}
    im = {r: float(tt.loc[r, 'imports_kt']) for r in FIG1_REGION_ORDER}

    total_gen = sum(gen.values())
    total_use = sum(use.values())
    if any(ex[r]>gen[r]+1e-9 or im[r]>use[r]+1e-9 for r in FIG1_REGION_ORDER):
        raise RuntimeError(f'Fig1 {year}: gross trade exceeds corresponding block, refusing to clip ribbons')
    common_total = max(total_gen, total_use, 1e-9)

    y_top = 0.790
    y_bottom = 0.055
    y_gap = 0.016
    gen_pos = fig1_system_positions(gen, common_total, top=y_top, bottom=y_bottom, gap=y_gap)
    use_pos = fig1_system_positions(use, common_total, top=y_top, bottom=y_bottom, gap=y_gap)
    xg0, xg1 = 0.035, 0.335
    xu0, xu1 = 0.665, 0.965

    usable = y_top - y_bottom - y_gap * (len(FIG1_REGION_ORDER) - 1)
    scale = usable / common_total
    export_seg = {}
    import_seg = {}

    for reg in FIG1_REGION_ORDER:
        color = FIG1_REGION_COLORS[reg]
        gy0, gy1 = gen_pos[reg]
        uy0, uy1 = use_pos[reg]
        ax.add_patch(Rectangle((xg0, gy0), xg1-xg0, gy1-gy0, facecolor=color, edgecolor='white', lw=0.60, alpha=0.96, zorder=3))
        ax.add_patch(Rectangle((xu0, uy0), xu1-xu0, uy1-uy0, facecolor=color, edgecolor='white', lw=0.60, alpha=0.96, zorder=3))
        eh = min(max(ex[reg], 0.0) * scale, max(gy1-gy0, 0.0))
        ih = min(max(im[reg], 0.0) * scale, max(uy1-uy0, 0.0))
        export_seg[reg] = (gy0, gy0 + eh)
        import_seg[reg] = (uy0, uy0 + ih)
        if eh > 0:
            ax.add_patch(Rectangle((xg0, gy0), xg1-xg0, eh, facecolor=FIG1_DARK_OVERLAY, alpha=0.27, edgecolor='none', zorder=4))
        if ih > 0:
            ax.add_patch(Rectangle((xu0, uy0), xu1-xu0, ih, facecolor=FIG1_DARK_OVERLAY, alpha=0.27, edgecolor='none', zorder=4))

    src_cursor = {r: export_seg[r][0] for r in FIG1_REGION_ORDER}
    dst_cursor = {r: import_seg[r][0] for r in FIG1_REGION_ORDER}
    if len(rt):
        z = rt.copy()
        z['same_region'] = z['src_region'].eq(z['dst_region'])
        z = z.sort_values(['same_region', 'flow_kt'], ascending=[False, True])
        for rr in z.itertuples(index=False):
            src, dst, flow = rr.src_region, rr.dst_region, float(rr.flow_kt)
            if src not in FIG1_REGION_ORDER or dst not in FIG1_REGION_ORDER or flow <= 0:
                continue
            h = flow * scale
            s0 = src_cursor[src]
            d0 = dst_cursor[dst]
            s1 = min(s0 + h, export_seg[src][1])
            d1 = min(d0 + h, import_seg[dst][1])
            actual_h = min(s1-s0, d1-d0)
            if actual_h <= 0:
                continue
            s1, d1 = s0 + actual_h, d0 + actual_h
            alpha = 0.16 if src == dst else 0.56
            fig1_draw_ribbon(ax, xg1, xu0, s0, s1, d0, d1, FIG1_REGION_COLORS[src], alpha=alpha, zorder=2)
            src_cursor[src] = s1
            dst_cursor[dst] = d1

    def _draw_region_label(reg: str, x0: float, x1: float, y0: float, y1: float, side: str):
        h = y1 - y0
        name = fig1_region_label_text(reg)
        xc = (x0 + x1) / 2
        yc = (y0 + y1) / 2
        if reg == 'Other regions':
            ax.text(xc, max(y0 - 0.010, 0.020), 'Other regions', ha='center', va='top', fontsize=FIG1_GLOBAL_REST_FS, color=FIG1_TEXT_DARK, fontweight='bold', zorder=7, clip_on=False)
            return
        if h >= 0.050:
            ax.text(xc, yc, name, ha='center', va='center', fontsize=FIG1_REGION_FS, color='white', fontweight='bold', zorder=7)
        else:
            if side == 'left':
                ax.plot([x0-0.010, x0], [yc, yc], color=FIG1_REGION_COLORS[reg], lw=0.55, alpha=0.80, zorder=7)
                ax.text(x0-0.013, yc, name, ha='right', va='center', fontsize=FIG1_REGION_EXT_FS, color=FIG1_TEXT_DARK, fontweight='bold', zorder=7)
            else:
                ax.plot([x1, x1+0.010], [yc, yc], color=FIG1_REGION_COLORS[reg], lw=0.55, alpha=0.80, zorder=7)
                ax.text(x1+0.013, yc, name, ha='left', va='center', fontsize=FIG1_REGION_EXT_FS, color=FIG1_TEXT_DARK, fontweight='bold', zorder=7)

    for reg in FIG1_REGION_ORDER:
        _draw_region_label(reg, xg0, xg1, *gen_pos[reg], side='left')
        _draw_region_label(reg, xu0, xu1, *use_pos[reg], side='right')

    ax.text(0.500, 0.986, str(year), ha='center', va='top', fontsize=8.8, fontweight='bold')
    ax.text((xg0+xg1)/2, 0.870, 'Steel scrap generation', ha='center', va='top', fontsize=FIG1_HEADER_FS, fontweight='bold', color=FIG1_TEXT_DARK)
    ax.text((xu0+xu1)/2, 0.870, 'Steel scrap use', ha='center', va='top', fontsize=FIG1_HEADER_FS, fontweight='bold', color=FIG1_TEXT_DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')


def fig1_write_region_qa(outdir: Path, hist: pd.DataFrame, trade_map: dict[int, tuple[pd.DataFrame, str]]):
    rows = []
    region_map = fig1_build_region_map(hist)
    for year in [2000, 2024]:
        ro = fig1_observed_region(hist, year).set_index('region4')
        trade, source = trade_map.get(year, (pd.DataFrame(), 'not available'))
        rt = fig1_trade_region_table(trade, region_map)
        tt = fig1_region_trade_totals(rt).set_index('region4') if len(rt) else pd.DataFrame(index=FIG1_REGION_ORDER, data={'exports_kt': 0.0, 'imports_kt': 0.0})
        for reg in FIG1_REGION_ORDER:
            g = float(ro.loc[reg, 'G'])
            u = float(ro.loc[reg, 'scrap_use_actual'])
            ex = float(tt.loc[reg, 'exports_kt'])
            im = float(tt.loc[reg, 'imports_kt'])
            rows.append({
                'year': year,
                'region': reg,
                'generation_kt': g,
                'use_kt': u,
                'gross_exports_kt': ex,
                'gross_imports_kt': im,
                'export_intensity_pct': 100*ex/g if g > 0 else np.nan,
                'import_intensity_pct': 100*im/u if u > 0 else np.nan,
                'trade_source': source,
                'n_cohort_countries':int(hist.country.nunique()),
                'n_region_countries':int(hist.loc[hist.region4.eq(reg),'country'].nunique()),
                'trade_scope':'both endpoints in fixed cohort',
                'BACI_net_import_minus_accounting_kt':(im-ex)-(u-g),
                'overlay_would_clip':bool(ex>g+1e-9 or im>u+1e-9),
            })
    pd.DataFrame(rows).to_csv(outdir / 'Fig1_regional_values_QA.csv', index=False)


def create_main_fig1_trade_structure(base_dir: Path, data: dict[str, pd.DataFrame], outdir: Path, baci_dir: Optional[Path] = None):
    raw = data['01_country_year_raw_drivers.csv']
    hist = fig1_read_hist(raw)
    if '43_rolling_origin_validation_by_country.csv' in data:
        retained = get_validation_country_set(data['43_rolling_origin_validation_by_country.csv'])
        missing = retained - set(hist.country)
        if missing:
            raise RuntimeError(f'Fig1 historical cohort excludes retained countries: {sorted(missing)}')
    hist[['country','region4']].drop_duplicates().sort_values('country').to_csv(outdir/'Fig1_fixed_cohort_QA.csv',index=False)
    filled = historical_gap_audit(hist)
    filled.to_csv(outdir/'Fig1_interpolated_gaps_QA.csv', index=False)
    available=raw.copy()
    available['country']=available.country.map(fig1_canonical_country)
    available['year']=pd.to_numeric(available.year,errors='coerce')
    available=complete_historical_scrap_gaps(available[available.year.between(FIG1_HISTORY_START-1,FIG1_HISTORY_END+1)])
    available=available[available.year.between(FIG1_HISTORY_START,FIG1_HISTORY_END)&np.isfinite(available.G)]
    all_year=available.groupby('year').agg(available_countries=('country','nunique'),available_generation_kt=('G','sum'))
    cohort_year=hist.groupby('year').agg(cohort_countries=('country','nunique'),cohort_generation_kt=('G','sum'))
    coverage=cohort_year.join(all_year,how='left')
    coverage['coverage_pct']=100*coverage.cohort_generation_kt/coverage.available_generation_kt
    coverage.to_csv(outdir/'Fig1_fixed_cohort_coverage_QA.csv')
    hist.groupby(['year','region4'],as_index=False).agg(generation_kt=('G','sum'),use_kt=('scrap_use_actual','sum'),n_countries=('country','nunique')).to_csv(outdir/'Fig1_annual_fixed_cohort_QA.csv',index=False)
    trade_map = {
        2000: fig1_load_trade_snapshot(base_dir, data, baci_dir, 2000),
        2024: fig1_load_trade_snapshot(base_dir, data, baci_dir, 2024),
    }

    fig1_write_region_qa(outdir, hist, trade_map)
    fig = plt.figure(figsize=FIGSIZE['fig1'])
    # One wide upper rectangle (A) and two equal lower rectangles (B,C).  The
    # lower row is allowed to start slightly farther left because it has no y-axis
    # label; this balances the *visible* outer boxes rather than merely aligning
    # the raw Axes origins.  The 0.090 inter-row gap is reserved for A's ticks and
    # x label, so the lower panel letters cannot collide with 'Year'.
    a_left, a_right = 0.072, 0.982
    bc_left, bc_right = 0.050, 0.982
    top, bottom = 0.948, 0.018
    mid_gap = 0.028
    row_gap = 0.104
    a_h = 0.305
    a_bottom = top - a_h
    bc_bottom = bottom
    bc_top = a_bottom - row_gap
    bc_h = bc_top - bc_bottom
    bc_w = (bc_right - bc_left - mid_gap) / 2.0

    ax_a = fig.add_axes([a_left, a_bottom, a_right - a_left, a_h])
    fig1_draw_history_panel(ax_a, hist)
    ax_b = fig.add_axes([bc_left, bc_bottom, bc_w, bc_h])
    ax_c = fig.add_axes([bc_left + bc_w + mid_gap, bc_bottom, bc_w, bc_h])

    for ax, year in [(ax_b, 2000), (ax_c, 2024)]:
        trade, label = trade_map.get(year, (pd.DataFrame(), 'not available'))
        if trade.empty:
            ax.text(0.500, 0.986, str(year), ha='center', va='top', fontsize=8.8, fontweight='bold')
            ax.text(0.5, 0.50, f'{year} BACI HS7204 trade unavailable', ha='center', va='center', fontsize=6.8)
            ax.text(0.5, 0.43, f'Provide BACI_4digits_{year}.pk via --baci-dir', ha='center', va='center', fontsize=5.4, color=FIG1_TEXT_MID)
            ax.axis('off')
        else:
            fig1_draw_structure_trade_snapshot(ax, hist, trade, year)

    panel_label(ax_a, 'A', x=-0.018, y=1.095)
    panel_label(ax_b, 'B', x=0.000, y=1.022)
    panel_label(ax_c, 'C', x=0.000, y=1.022)

    save_figure(fig, outdir / 'Fig1_global_steel_scrap_generation_and_trade_structure')


def create_main_fig1_sankey(data: dict[str, pd.DataFrame], outdir: Path):
    """Legacy name kept for backward compatibility. Use create_main_fig1_trade_structure in main()."""
    raise RuntimeError('create_main_fig1_sankey has been replaced. Call create_main_fig1_trade_structure(base_dir, data, outdir, baci_dir).')


def create_fig1(data: dict[str, pd.DataFrame], outdir: Path):
    raw = data['01_country_year_raw_drivers.csv']
    future = data['22_future_scrap_generation_and_gap_2025_2035.csv']
    annual = data['41_rolling_origin_validation_annual.csv']
    curves = data['19_final_effective_release_curves.csv']
    refit = data['17_final_full_history_scrap_refit.csv']
    by_country = data['43_rolling_origin_validation_by_country.csv']
    reps = choose_representatives(by_country)

    fig = plt.figure(figsize=FIGSIZE['supp_rep'])
    axA = fig.add_axes([0.082, 0.730, 0.900, 0.220])
    panel_label(axA, 'A', x=0, y=1.1)
    styles = ['-', '--', '-.', ':']
    for c, ls in zip(reps, styles):
        cc = curves[curves['country'] == c].sort_values('lag')
        axA.plot(cc['lag'], cc['normalized_release_weight'], label=c, linestyle=ls, linewidth=1.80)
    apply_axis_style(axA, xlabel='Lag from steel use to scrap release (years)', ylabel='Normalized release weight', grid_axis='both')
    axA.set_xlim(-0.2, 35.5)
    axA.legend(frameon=False, ncol=2, loc='upper right', fontsize=FS_LEGEND)

    axes = [
        fig.add_axes([0.082, 0.395, 0.420, 0.235]),
        fig.add_axes([0.570, 0.395, 0.412, 0.235]),
        fig.add_axes([0.082, 0.110, 0.420, 0.205]),
        fig.add_axes([0.570, 0.110, 0.412, 0.205]),
    ]
    letters = ['b', 'c', 'd', 'e']
    handles = None
    labels = None
    fit_source = data['19a_historical_scrap_fit_series_1990_2024.csv']
    for ax, c, letter in zip(axes, reps, letters):
        panel_label(ax, letter, x=0, y=1.1)
        fit_df, fut_c, valid_row, refit_row = build_country_panel_data(raw, future, annual, curves, refit, by_country, c, start_year=1990, fit_series=fit_source)
        plot_country_fit(ax, fit_df, fut_c, c, valid_row, refit_row)
        ax.set_xlabel('Year', fontsize=FS_AXIS_LABEL)
        handles, labels = ax.get_legend_handles_labels()

    if handles and labels:
        fig.legend(handles, labels, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.53, -0.01),
                   fontsize=FS_LEGEND, columnspacing=0.85, handletextpad=0.35, labelspacing=0.22)
    save_figure(fig, outdir / 'Fig1_representative_fits_kernels_and_future')



def kernel_summary(curves: pd.DataFrame, refit: pd.DataFrame, by_country: pd.DataFrame) -> pd.DataFrame:
    rows = []
    valid_col = get_primary_validation_column(by_country) or 'validated_15pct'
    valid = by_country[['country', 'latest_G_kt', 'confirmatory_end_to_end_scrap_wape', valid_col]].copy()
    valid = valid.rename(columns={valid_col: 'validated_main'})
    refit_small = refit[['country', 'alpha_production', 'beta_sum']].copy()
    for c, cc in curves.groupby('country'):
        cc = cc.sort_values('lag')
        w = cc['normalized_release_weight'].to_numpy(dtype=float)
        lag = cc['lag'].to_numpy(dtype=float)
        total = np.nansum(w)
        mean_lag = np.nansum(lag * w) / total if total > 0 else np.nan
        p50_idx = np.where(np.cumsum(w) >= 0.5 * total)[0]
        median_lag = float(lag[p50_idx[0]]) if len(p50_idx) else np.nan
        rows.append({'country': c, 'kernel_mean_lag': mean_lag, 'kernel_median_lag': median_lag})
    ks = pd.DataFrame(rows)
    out = valid.merge(refit_small, on='country', how='left').merge(ks, on='country', how='left')
    out['prompt_share_of_total'] = out['alpha_production'] / (out['alpha_production'] + out['beta_sum'])
    out['latest_G_mt'] = kt_to_mt(out['latest_G_kt'])
    return out


def create_fig2(data: dict[str, pd.DataFrame], outdir: Path):
    raw = data['01_country_year_raw_drivers.csv']
    future = data['22_future_scrap_generation_and_gap_2025_2035.csv']
    annual = data['41_rolling_origin_validation_annual.csv']
    curves = data['19_final_effective_release_curves.csv']
    refit = data['17_final_full_history_scrap_refit.csv']
    by_country = data['43_rolling_origin_validation_by_country.csv']

    primary = choose_representatives(by_country)
    countries = choose_secondary_countries(by_country, curves, exclude=primary, n=4)

    fig = plt.figure(figsize=FIGSIZE['supp_more'])
    gs = GridSpec(len(countries), 2, figure=fig, width_ratios=[1.85, 1.0], hspace=0.34, wspace=0.22)

    fit_handles = None
    fit_labels = None
    kernel_handles = None
    kernel_labels = None
    letters = list('abcdefgh')
    fit_source = data['19a_historical_scrap_fit_series_1990_2024.csv']

    for i, country in enumerate(countries):
        ax_fit = fig.add_subplot(gs[i, 0])
        ax_kernel = fig.add_subplot(gs[i, 1])
        panel_label(ax_fit, letters[2 * i], x=0, y=1.1)
        panel_label(ax_kernel, letters[2 * i + 1], x=0, y=1.1)

        fit_df, fut_c, valid_row, refit_row = build_country_panel_data(raw, future, annual, curves, refit, by_country, country, start_year=1990, fit_series=fit_source)
        plot_country_fit(ax_fit, fit_df, fut_c, country, valid_row, refit_row)
        if i == len(countries) - 1:
            ax_fit.set_xlabel('Year', fontsize=FS_AXIS_LABEL, labelpad=2.0)
        else:
            ax_fit.set_xlabel('')
        fit_handles, fit_labels = ax_fit.get_legend_handles_labels()

        cc = curves[curves['country'] == country].sort_values('lag')
        ax_kernel.plot(cc['lag'], cc['normalized_release_weight'], color=COL['validated'], linewidth=1.70)
        ax_kernel.fill_between(cc['lag'], 0, cc['normalized_release_weight'], color=COL['band'], alpha=0.8)
        ax_kernel.set_xlim(-0.2, 35.5)
        ymax = max(0.05, float(cc['normalized_release_weight'].max()) * 1.15)
        ax_kernel.set_ylim(0, ymax)
        apply_axis_style(ax_kernel, xlabel='Lag (years)' if i == len(countries) - 1 else '',
                         ylabel='Normalized weight', grid_axis='both')
        mean_lag = float((cc['lag'] * cc['normalized_release_weight']).sum() / max(cc['normalized_release_weight'].sum(), 1e-12))
        peak_idx = cc['normalized_release_weight'].idxmax()
        peak_lag = int(cc.loc[peak_idx, 'lag']) if pd.notna(peak_idx) else -1
        recovery_rate = float(refit_row['beta_sum'])
        ax_kernel.text(0.03, 0.96, f'Peak lag {peak_lag} y\nMean lag {mean_lag:.1f} y\nEffective recovery {100*recovery_rate:.0f}%',
                       transform=ax_kernel.transAxes, ha='left', va='top', fontsize=FS_ANNOT,
                       bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.6))
        ax_kernel.text(0.98, 0.97, country, transform=ax_kernel.transAxes, ha='right', va='top', fontsize=FS_INLINE_HEADER, fontweight='bold',
                       bbox=dict(facecolor='white', edgecolor='none', alpha=0.60, pad=1.2))
        kernel_handles = [Line2D([0], [0], color=COL['validated'], lw=1.7),
                          Line2D([0], [0], color=COL['band'], lw=7, alpha=0.8)]
        kernel_labels = ['Kernel profile', 'Area under kernel']

    if fit_handles and fit_labels:
        fig.legend(fit_handles, fit_labels, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.39, 0.005),
                   fontsize=FS_LEGEND, columnspacing=0.75, handletextpad=0.32, labelspacing=0.20)
    if kernel_handles and kernel_labels:
        fig.legend(kernel_handles, kernel_labels, frameon=False, ncol=1, loc='lower center', bbox_to_anchor=(0.84, 0.005),
                   fontsize=FS_LEGEND, handletextpad=0.32, labelspacing=0.20)

    fig.subplots_adjust(left=0.082, right=0.988, top=0.972, bottom=0.102)
    save_figure(fig, outdir / 'Fig2_additional_country_fits_and_kernels')








# =============================================================================
# NEW MAIN FIGURE 2, PANEL B
# Three representative countries, with two layouts tuned for final assembly:
#   (1) BELOW: full two-column width below the conceptual schematic Panel A.
#   (2) RIGHT: compact three-row block intended to sit to the right of Panel A.
# Both layouts deliberately omit validation-error numerics/backtest annotations.
# =============================================================================

FIG2B_COUNTRY_ORDER = ['China', 'United States', 'Germany']
FIG2B_COUNTRY_LABELS = {
    'China': 'China',
    'United States': 'United States',
    'Germany': 'Germany',
}
FIG2B_KERNEL_COLORS = {
    'China': '#2C7FB8',
    'United States': '#D95F02',
    'Germany': '#5E3C99',
}
# Fig. 2b uses the same semantic color language as the regional balance figure:
# generation = blue, use / requirement = red; solid = observed, dotted = fitted, dashed = projected.
FIG2B_GEN_COLOR = COL['surplus']      # #2166AC
FIG2B_GEN_FIT_COLOR = '#5B8FC0'       # slightly lighter blue for the historical fitted curve
FIG2B_USE_COLOR = COL['shortage']      # #B2182B
FIG2B_BAND_COLOR = COL['band']         # pale blue uncertainty/sensitivity band


# These are local typography profiles rather than changing the global figure style.
# The BELOW candidate is drawn at its intended final two-column width (7.10 in).
# The RIGHT candidate is drawn close to its intended final footprint next to Panel A,
# so it should not be generated huge and then shrunk (the cause of the tiny text in v139).
FIG2B_FONT_BELOW = dict(axis=8.3, tick=7.2, header=8.6, legend=6.6, panel=9.6)
FIG2B_FONT_RIGHT = dict(axis=8.4, tick=7.4, header=8.8, legend=6.4, panel=10.0)
FIG2B_FONT_MAIN = dict(axis=10.0, tick=8.6, header=9.8, legend=8.25, panel=12.3)
FIG2B_FONT_SIDE = dict(axis=9.2, tick=8.0, header=9.2, legend=7.4, panel=11.5)


def choose_main_fig2b_countries(by_country: pd.DataFrame, curves: pd.DataFrame, n: int = 3) -> list[str]:
    """Choose a stable three-country set for the new Fig. 2B."""
    validated = get_validation_country_set(by_country, preferred='validated_20pct')
    curve_ok = {
        c for c, g in curves.groupby('country')
        if pd.to_numeric(g['normalized_release_weight'], errors='coerce').notna().any()
    }
    pool = validated & curve_ok

    chosen = [c for c in FIG2B_COUNTRY_ORDER if c in pool]
    if len(chosen) < n:
        fallback = choose_representatives(by_country)
        fallback += choose_secondary_countries(by_country, curves, exclude=chosen, n=max(6, n))
        for c in fallback:
            if c in pool and c not in chosen:
                chosen.append(c)
            if len(chosen) >= n:
                break
    return chosen[:n]


def _fig2b_fit_series(data: dict[str, pd.DataFrame], country: str, start_year: int = 1995) -> pd.DataFrame:
    """Return the exact saved historical observed/fitted generation series."""
    if '19a_historical_scrap_fit_series_1990_2024.csv' not in data:
        raise RuntimeError(
            'New Fig. 2B requires 19a_historical_scrap_fit_series_1990_2024.csv. '
            'The plotting layer does not reconstruct historical fits.'
        )
    z = data['19a_historical_scrap_fit_series_1990_2024.csv'].copy()
    z = z[z['country'] == country].copy()
    if z.empty:
        raise RuntimeError(f'No saved historical fit series for Fig. 2B country: {country}')

    required = ['year', 'observed_G_kt', 'fitted_G_kt']
    missing = [c for c in required if c not in z.columns]
    if missing:
        raise RuntimeError(f'Historical fit series is missing columns required by Fig. 2B: {missing}')

    z['year'] = pd.to_numeric(z['year'], errors='coerce')
    z['observed_G_kt'] = pd.to_numeric(z['observed_G_kt'], errors='coerce')
    z['fitted_G_kt'] = pd.to_numeric(z['fitted_G_kt'], errors='coerce')
    z = z[z['year'].between(start_year, 2024)].sort_values('year')

    if 'observed_MA5_kt' in z.columns:
        z['obs_display_kt'] = pd.to_numeric(z['observed_MA5_kt'], errors='coerce')
    else:
        z['obs_display_kt'] = z['observed_G_kt'].rolling(5, min_periods=1).mean()

    if 'fitted_MA5_kt' in z.columns:
        z['fit_display_kt'] = pd.to_numeric(z['fitted_MA5_kt'], errors='coerce')
    else:
        z['fit_display_kt'] = z['fitted_G_kt'].rolling(5, min_periods=1).mean()
    return z


def _fig2b_historical_use_series(data: dict[str, pd.DataFrame], country: str, start_year: int = 1995) -> pd.DataFrame:
    """Historical observed scrap use used only as context for future requirement.

    This is intentionally labelled as *observed scrap use*, not historical
    'requirement', because the future route-based requirement is a modeled quantity.
    """
    raw = data['01_country_year_raw_drivers.csv'].copy()
    z = raw[(raw['country'] == country) & raw['year'].between(start_year, 2024)].copy()
    if z.empty or 'scrap_use_actual' not in z.columns:
        return pd.DataFrame(columns=['year', 'scrap_use_actual'])
    z['year'] = pd.to_numeric(z['year'], errors='coerce')
    z['scrap_use_actual'] = pd.to_numeric(z['scrap_use_actual'], errors='coerce')
    z = z[['year', 'scrap_use_actual']].dropna().sort_values('year')
    # Display-only MA5, matching the historical generation curves used in this panel.
    z['use_display_kt'] = z['scrap_use_actual'].rolling(5, min_periods=1).mean()
    return z


def _fig2b_future_series(future: pd.DataFrame, country: str) -> pd.DataFrame:
    z = future[(future['country'] == country) & future['year'].between(2025, 2035)].copy()
    z = z.sort_values('year')
    for c in [
        'year', 'scrap_generation_forecast_kt',
        'scrap_generation_low_TSU_kt', 'scrap_generation_high_TSU_kt',
        'scrap_use_requirement_forecast_kt',
    ]:
        if c in z.columns:
            z[c] = pd.to_numeric(z[c], errors='coerce')
    return z


def _fig2b_finish_axis(ax: plt.Axes, font: dict, *, xlabel: str = '', ylabel: str = ''):
    """Apply the normal publication axis style, then override local Fig.2B sizing."""
    apply_axis_style(ax, xlabel=xlabel, ylabel=ylabel, grid_axis='both', tick_pad=1.4)
    ax.tick_params(axis='both', labelsize=font['tick'], width=DEFAULT_SPINE_W, pad=1.4)
    ax.xaxis.label.set_size(font['axis'])
    ax.yaxis.label.set_size(font['axis'])


def draw_main_fig2b_kernel(
    ax: plt.Axes,
    curves: pd.DataFrame,
    countries: list[str],
    *,
    font: dict,
    show_header: bool = True,
    legend_ncol: int = 3,
):
    """Overlay representative release kernels in one comparison panel."""
    for country in countries:
        cc = curves[curves['country'] == country].copy()
        cc['lag'] = pd.to_numeric(cc['lag'], errors='coerce')
        cc['normalized_release_weight'] = pd.to_numeric(cc['normalized_release_weight'], errors='coerce')
        cc = cc.dropna(subset=['lag', 'normalized_release_weight']).sort_values('lag')
        if cc.empty:
            continue
        ax.plot(
            cc['lag'], cc['normalized_release_weight'],
            color=FIG2B_KERNEL_COLORS.get(country, COL['validated']),
            lw=1.55,
            label=FIG2B_COUNTRY_LABELS.get(country, country),
        )

    _fig2b_finish_axis(ax, font, xlabel='Cohort age, τ (years)', ylabel='Release weight')
    ax.set_xlim(-0.2, 35.5)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='upper'))
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
    if show_header:
        ax.text(0.02, 0.96, 'Scrap release kernels', transform=ax.transAxes,
                ha='left', va='top', fontsize=font['header'], fontweight='bold', color='#222222')
    ax.legend(
        frameon=False, ncol=legend_ncol, loc='upper right',
        fontsize=font['legend'], handlelength=1.7,
        columnspacing=0.72, handletextpad=0.30, borderaxespad=0.2,
    )


def draw_main_fig2b_single_kernel(
    ax: plt.Axes,
    curves: pd.DataFrame,
    country: str,
    *,
    font: dict,
    show_xlabel: bool,
    show_ylabel: bool,
    show_header: bool,
):
    cc = curves[curves['country'] == country].copy()
    cc['lag'] = pd.to_numeric(cc['lag'], errors='coerce')
    cc['normalized_release_weight'] = pd.to_numeric(cc['normalized_release_weight'], errors='coerce')
    cc = cc.dropna(subset=['lag', 'normalized_release_weight']).sort_values('lag')
    if not cc.empty:
        ax.plot(
            cc['lag'], cc['normalized_release_weight'],
            color=FIG2B_KERNEL_COLORS.get(country, COL['validated']), lw=1.50,
        )
    _fig2b_finish_axis(
        ax, font,
        xlabel='Cohort age, τ (years)' if show_xlabel else '',
        ylabel='Release weight' if show_ylabel else '',
    )
    ax.set_xlim(-0.2, 35.5)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune='upper'))
    ax.set_xticks([0, 10, 20, 30])
    if not show_xlabel:
        ax.tick_params(axis='x', labelbottom=False)
    if show_header:
        ax.text(0.03, 0.95, 'Release kernel', transform=ax.transAxes,
                ha='left', va='top', fontsize=font['header'], fontweight='bold', color='#222222')


def draw_main_fig2b_country_path(
    ax: plt.Axes,
    data: dict[str, pd.DataFrame],
    future: pd.DataFrame,
    country: str,
    *,
    show_ylabel: bool,
    show_xlabel: bool = True,
    font: dict = FIG2B_FONT_BELOW,
    show_historical_use: bool = True,
    country_label_mode: str = 'inside',
):
    """Observed/fitted generation, historical use, and 2025–35 projections.

    The historical red line is observed scrap *use*.  The dotted red future line is
    the route-based projected scrap *requirement*.  They are intentionally named
    differently to avoid implying that the historical series is itself a modeled
    requirement.
    """
    hist = _fig2b_fit_series(data, country, start_year=1995)
    hist_use = _fig2b_historical_use_series(data, country, start_year=1995)
    fut = _fig2b_future_series(future, country)

    ax.plot(
        hist['year'], kt_to_mt(hist['obs_display_kt']),
        color=FIG2B_GEN_COLOR, lw=1.65, ls='-', label='Observed generation', zorder=5,
    )
    ax.plot(
        hist['year'], kt_to_mt(hist['fit_display_kt']),
        color=FIG2B_GEN_FIT_COLOR, lw=1.60, ls=':', label='Fitted generation', zorder=4,
    )

    if show_historical_use and not hist_use.empty:
        ax.plot(
            hist_use['year'], kt_to_mt(hist_use['use_display_kt']),
            color=FIG2B_USE_COLOR, lw=1.35, ls='-', alpha=0.95,
            label='Observed scrap use', zorder=3,
        )

    if not fut.empty:
        # Anchor to the actual reconstructed 2024 value, not the MA5 display.
        x_future = fut['year'].to_numpy(dtype=float)
        y_future = fut['scrap_generation_forecast_kt'].to_numpy(dtype=float)
        h24 = hist.loc[hist.year.eq(2024), 'observed_G_kt']
        if not h24.empty and np.isfinite(float(h24.iloc[-1])):
            x_future = np.r_[2024, x_future]
            y_future = np.r_[float(h24.iloc[-1]), y_future]

        if {'scrap_generation_low_TSU_kt', 'scrap_generation_high_TSU_kt'}.issubset(fut.columns):
            ax.fill_between(
                fut['year'],
                kt_to_mt(fut['scrap_generation_low_TSU_kt']),
                kt_to_mt(fut['scrap_generation_high_TSU_kt']),
                color=FIG2B_BAND_COLOR, alpha=0.70, linewidth=0, zorder=1,
                label='TSU sensitivity',
            )
        ax.plot(
            x_future, kt_to_mt(y_future),
            color=FIG2B_GEN_COLOR, lw=1.65, ls='--', zorder=6,
            label='Projected generation',
        )

        if 'scrap_use_requirement_forecast_kt' in fut.columns:
            req = fut['scrap_use_requirement_forecast_kt'].to_numpy(dtype=float)
            if np.isfinite(req).any():
                # Start the dotted projected-requirement segment at the final observed
                # use value only to make the historical-to-future transition visually
                # readable.  The linestyle change still marks the change in quantity.
                if show_historical_use and not hist_use.empty:
                    h24 = hist_use[hist_use['year'].eq(2024)]
                    if not h24.empty and np.isfinite(float(h24['use_display_kt'].iloc[-1])):
                        req_x = np.r_[2024, fut['year'].to_numpy(dtype=float)]
                        req_y = np.r_[float(h24['use_display_kt'].iloc[-1]), req]
                    else:
                        req_x = fut['year'].to_numpy(dtype=float)
                        req_y = req
                else:
                    req_x = fut['year'].to_numpy(dtype=float)
                    req_y = req
                ax.plot(
                    req_x, kt_to_mt(req_y),
                    color=FIG2B_USE_COLOR, lw=1.40, ls='--', zorder=4,
                    label='Projected requirement',
                )

    ax.axvline(2024.5, color='#8B8B8B', ls=':', lw=0.70, zorder=2)
    ax.axvspan(2024.5, 2035.5, color=COL['forecast_bg'], alpha=0.80, zorder=0)
    ax.set_xlim(1995, 2035)
    ax.set_xticks([2000, 2010, 2020, 2030])

    vals = list(kt_to_mt(hist['obs_display_kt'].dropna().to_numpy(dtype=float)))
    vals += list(kt_to_mt(hist['fit_display_kt'].dropna().to_numpy(dtype=float)))
    if show_historical_use and not hist_use.empty:
        vals += list(kt_to_mt(hist_use['use_display_kt'].dropna().to_numpy(dtype=float)))
    if not fut.empty:
        for c in ['scrap_generation_low_TSU_kt', 'scrap_generation_high_TSU_kt',
                  'scrap_generation_forecast_kt', 'scrap_use_requirement_forecast_kt']:
            if c in fut.columns:
                vals += list(kt_to_mt(fut[c].dropna().to_numpy(dtype=float)))
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(vals):
        vmin, vmax = float(vals.min()), float(vals.max())
        span = max(vmax - vmin, max(abs(vmax), 1.0) * 0.10)
        ax.set_ylim(max(0.0, vmin - 0.10 * span), vmax + 0.12 * span)

    _fig2b_finish_axis(
        ax, font,
        xlabel='Year' if show_xlabel else '',
        ylabel='Scrap (Mt)' if show_ylabel else '',
    )
    if not show_xlabel:
        ax.tick_params(axis='x', labelbottom=False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune='both'))
    label = FIG2B_COUNTRY_LABELS.get(country, country)
    if country_label_mode == 'inside':
        ax.text(0.03, 0.96, label,
                transform=ax.transAxes, ha='left', va='top',
                fontsize=font['header'], fontweight='bold', color='#222222',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.58, pad=0.8))
    elif country_label_mode == 'outside':
        ax.set_title(label, loc='left', pad=2.0, fontsize=font['header'], fontweight='bold', color='#222222')


def _fig2b_path_legend_handles(include_historical_use: bool = True):
    handles = [
        Line2D([0], [0], color=FIG2B_GEN_COLOR, lw=1.65, ls='-', label='Observed generation'),
        Line2D([0], [0], color=FIG2B_GEN_FIT_COLOR, lw=1.60, ls=':', label='Fitted generation'),
    ]
    if include_historical_use:
        handles.append(
            Line2D([0], [0], color=FIG2B_USE_COLOR, lw=1.35, ls='-', alpha=0.95, label='Observed scrap use')
        )
    handles += [
        Line2D([0], [0], color=FIG2B_GEN_COLOR, lw=1.65, ls='--', label='Projected generation'),
        Line2D([0], [0], color=FIG2B_USE_COLOR, lw=1.40, ls='--', label='Projected requirement'),
        Patch(facecolor=FIG2B_BAND_COLOR, edgecolor='none', label='TSU sensitivity'),
    ]
    return handles


def _save_main_fig2b_below_compact(
    data: dict[str, pd.DataFrame],
    future: pd.DataFrame,
    countries: list[str],
    outbase: Path,
):
    """Compact horizontal strip for placement directly BELOW panel a.

    The strip is deliberately shallow: the combined a+b figure can therefore be
    inserted at roughly 55--65% of text width without occupying most of a page.
    Typography is enlarged relative to earlier drafts so that, after the final
    combined figure is scaled, ticks and labels remain comparable to panel a.
    """
    font = FIG2B_FONT_MAIN
    fig = plt.figure(figsize=(JOURNAL_TWO_COL_IN, 2.05))
    gs = GridSpec(1, 3, figure=fig, wspace=0.24)

    for j, country in enumerate(countries):
        ax = fig.add_subplot(gs[0, j])
        draw_main_fig2b_country_path(
            ax, data, future, country,
            show_ylabel=(j == 0), show_xlabel=True,
            font=font, show_historical_use=True, country_label_mode='outside',
        )
        ax.set_xlabel('')
        ax.set_title(
            FIG2B_COUNTRY_LABELS.get(country, country),
            loc='left', pad=3.0, fontsize=font['header'],
            fontweight='bold', color='#222222',
        )
        ax.tick_params(axis='x', labelsize=font['tick'])

    # Panel letter and one shared x-axis label.
    fig.text(0.010, 0.985, 'b', fontsize=font['panel'], fontweight='bold', ha='left', va='top')
    fig.text(0.515, 0.195, 'Year', fontsize=font['axis'], ha='center', va='center')

    # Two-row legend: larger and easier to read than the previous six-item single row.
    fig.legend(
        handles=_fig2b_path_legend_handles(True),
        frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.03),
        fontsize=font['legend'], columnspacing=0.78, handlelength=1.48,
        handletextpad=0.28, labelspacing=0.20,
    )
    fig.subplots_adjust(left=0.075, right=0.995, top=0.80, bottom=0.38)
    save_figure(fig, outbase)


def _save_main_fig2b_right_compact(
    data: dict[str, pd.DataFrame],
    future: pd.DataFrame,
    countries: list[str],
    outbase: Path,
):
    """Compact vertical block for placement to the RIGHT of panel a.

    All three country plots are stacked.  Only the bottom row carries x tick labels,
    and the y-axis title is shared at figure level.  This avoids repeated typography
    and permits a side-by-side a+b assembly with a balanced ~70:30 width split.
    """
    font = FIG2B_FONT_SIDE
    fig = plt.figure(figsize=(3.25, 4.05))
    gs = GridSpec(3, 1, figure=fig, hspace=0.47)

    for i, country in enumerate(countries):
        ax = fig.add_subplot(gs[i, 0])
        draw_main_fig2b_country_path(
            ax, data, future, country,
            show_ylabel=False, show_xlabel=(i == len(countries) - 1),
            font=font, show_historical_use=True, country_label_mode='outside',
        )
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_title(
            FIG2B_COUNTRY_LABELS.get(country, country),
            loc='left', pad=2.6, fontsize=font['header'],
            fontweight='bold', color='#222222',
        )
        if i != len(countries) - 1:
            ax.tick_params(axis='x', labelbottom=False)

    fig.text(0.018, 0.988, 'b', fontsize=font['panel'], fontweight='bold', ha='left', va='top')
    fig.text(0.030, 0.575, 'Scrap (Mt)', rotation=90, fontsize=font['axis'], ha='center', va='center')
    fig.text(0.555, 0.205, 'Year', fontsize=font['axis'], ha='center', va='center')

    fig.legend(
        handles=_fig2b_path_legend_handles(True),
        frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.55, -0.004),
        fontsize=font['legend'], columnspacing=0.80, handlelength=1.40,
        handletextpad=0.28, labelspacing=0.18,
    )
    fig.subplots_adjust(left=0.19, right=0.985, top=0.94, bottom=0.27)
    save_figure(fig, outbase)


def create_main_fig2B_representative_panel(data: dict[str, pd.DataFrame], outdir: Path):
    """Create two no-kernel Panel b layouts matched to the conceptual panel a.

    * Fig2B_candidate_below_compact: same-width strip for placement below panel a.
    * Fig2B_candidate_right_compact: stacked block for placement to the right of a.

    The canonical Fig2B filename points to the below layout.  Actual country-specific
    kernels remain available in the existing supplementary figures (FigS5/S6).
    """
    future = data['22_future_scrap_generation_and_gap_2025_2035.csv'].copy()
    curves = data['19_final_effective_release_curves.csv'].copy()
    by_country = data['43_rolling_origin_validation_by_country.csv'].copy()

    countries = choose_main_fig2b_countries(by_country, curves, n=3)
    if len(countries) < 3:
        raise RuntimeError('New Fig. 2b requires three validated countries with usable release kernels.')

    _save_main_fig2b_below_compact(
        data, future, countries,
        outdir / 'Fig2B_representative_kernels_and_generation_paths',
    )
    _save_main_fig2b_below_compact(
        data, future, countries,
        outdir / 'Fig2B_candidate_below_compact',
    )
    _save_main_fig2b_right_compact(
        data, future, countries,
        outdir / 'Fig2B_candidate_right_compact',
    )

    pd.DataFrame({'country': countries}).to_csv(
        outdir / 'Fig2B_representative_countries_QA.csv', index=False
    )


def create_main_fig2_validation(data: dict[str, pd.DataFrame], outdir: Path):
    by_country = data['43_rolling_origin_validation_by_country.csv'].copy()
    thresholds = data['44_error_threshold_coverage.csv'].copy()
    annual = data['41_rolling_origin_validation_annual.csv'].copy()

    # Use explicit final-OOS columns when present. The patched V71 pipeline also
    # aliases confirmatory_* to these values, but preferring the explicit names
    # makes the publication criterion unambiguous in this plotting layer.
    cond_col = ('final_2020_2024_conditional_scrap_wape'
                if 'final_2020_2024_conditional_scrap_wape' in by_country.columns
                else 'confirmatory_conditional_scrap_wape')
    e2e_col = ('final_2020_2024_end_to_end_scrap_wape'
               if 'final_2020_2024_end_to_end_scrap_wape' in by_country.columns
               else 'confirmatory_end_to_end_scrap_wape')
    by_country['cond_pct'] = 100.0 * pd.to_numeric(by_country[cond_col], errors='coerce')
    by_country['e2e_pct'] = 100.0 * pd.to_numeric(by_country[e2e_col], errors='coerce')
    by_country['within20'] = (by_country['cond_pct'] <= 20.0) & (by_country['e2e_pct'] <= 20.0)
    by_country['class'] = np.where(by_country['within20'], 'within20', 'outside20')

    fig = plt.figure(figsize=FIGSIZE['fig2'])
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 0.88, 1.00], wspace=FIG2_PANEL_GAP)
    axA, axB, axC = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    panel_label(axA, 'A', x=0.00, y=1.075)
    panel_label(axB, 'B', x=0.00, y=1.075)
    panel_label(axC, 'C', x=0.00, y=1.075)

    marker_size = 13.0
    for cl, color, alpha, z in [
        ('outside20', COL['limited'], 0.55, 3),
        ('within20', COL['validated'], 0.88, 4),
    ]:
        sub = by_country[by_country['class'] == cl]
        axA.scatter(sub['cond_pct'], sub['e2e_pct'], s=marker_size, color=color, alpha=alpha,
                    edgecolor='white', linewidth=0.35, zorder=z)
    axA.axvline(20, color='#777777', linestyle='--', linewidth=0.9)
    axA.axhline(20, color='#777777', linestyle='--', linewidth=0.9)
    apply_axis_style(axA, xlabel='Conditional WAPE, 2020–24 (%)', ylabel='End-to-end WAPE, 2020–24 (%)', grid_axis='both', tick_pad=1.8)
    axA.legend(handles=[
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COL['validated'], markeredgecolor='white', markersize=4.8, label='Within 20% on both axes'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COL['limited'], markeredgecolor='white', markersize=4.8, label='Outside 20%'),
    ], frameon=False, loc='upper left', fontsize=FS_LEGEND, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)

    valid = set(by_country.loc[by_country['within20'], 'country'])
    final_oos = annual[(annual['fold'].astype(str) == '2020-2024') & (annual['country'].isin(valid))].copy()
    vals = {
        'Cond.': 100 * wape(final_oos['actual_G_kt'], final_oos['conditional_G_forecast_kt']),
        'E2E': 100 * wape(final_oos['actual_G_kt'], final_oos['end_to_end_G_forecast_kt']),
        'Pers.': 100 * wape(final_oos['actual_G_kt'], final_oos['scrap_persistence_forecast_kt']),
    }
    names, heights = list(vals), list(vals.values())
    bars = axB.bar(range(3), heights, width=0.60, color=[COL['fit'], COL['validated'], '#8F8F8F'])
    axB.set_xticks(range(3), names, rotation=0)
    apply_axis_style(axB, ylabel='2020–24 WAPE (%)', grid_axis='y', tick_pad=1.8)
    axB.yaxis.labelpad = 6
    finite_heights = [float(h) for h in heights if np.isfinite(h)]
    dynamic_ymax = max(FIG2_B_YMAX, (max(finite_heights) * 1.18 + 0.15) if finite_heights else FIG2_B_YMAX)
    axB.set_ylim(0, dynamic_ymax)
    for b, h in zip(bars, heights):
        if np.isfinite(h):
            axB.text(b.get_x() + b.get_width()/2, h + 0.10, f'{h:.2f}%', ha='center', va='bottom', fontsize=FS_ANNOT_SMALL)

    cov = thresholds[thresholds['rule'] == 'structural_plus_end_to_end'].sort_values('threshold_percent')
    axC.plot(cov['threshold_percent'], 100 * cov['modeled_scrap_share'], color=COL['validated'], marker='o', markersize=2.3, linewidth=1.7)
    axC2 = axC.twinx()
    axC2.plot(cov['threshold_percent'], cov['n_countries'], color=COL['expanded'], linestyle='--', marker='s', markersize=2.1, linewidth=1.3)
    axC2.yaxis.set_major_locator(MaxNLocator(integer=True))
    axC.axvline(20, color='#777777', linestyle=':', linewidth=0.9)
    # In file 44 the conditional cutoff is fixed at 20%, while the horizontal
    # axis varies the end-to-end cutoff.  Label that literally rather than calling
    # it a common cutoff.
    apply_axis_style(axC, xlabel='End-to-end cutoff (%)', ylabel='2024 scrap covered (%)', grid_axis='both', tick_pad=1.8)
    if len(cov):
        xmin_cov = float(pd.to_numeric(cov['threshold_percent'], errors='coerce').min())
        xmax_cov = float(pd.to_numeric(cov['threshold_percent'], errors='coerce').max())
        axC.set_xlim(xmin_cov - 0.8, xmax_cov + 1.6)
        preferred_ticks = [10, 15, 20, 25, 30]
        ticks = [t for t in preferred_ticks if xmin_cov - 1e-9 <= t <= xmax_cov + 1e-9]
        if ticks:
            axC.set_xticks(ticks)
    axC2.set_ylabel('Number of countries', fontsize=FS_AXIS_LABEL, labelpad=10, rotation=270)
    axC2.tick_params(axis='y', labelsize=FS_TICK, width=DEFAULT_SPINE_W, pad=2.8)
    axC.legend([
        Line2D([0], [0], color=COL['validated'], marker='o', lw=1.7),
        Line2D([0], [0], color=COL['expanded'], marker='s', lw=1.3, ls='--')],
        ['Scrap covered', 'Countries meeting rule'], frameon=False, loc='lower right', fontsize=FS_LEGEND,
        handlelength=1.6, labelspacing=0.3, borderaxespad=0.2)

    fig.subplots_adjust(left=0.078, right=0.924, top=0.920, bottom=0.166)
    save_figure(fig, outdir / 'Fig2_validation_and_coverage')

def fig3_completed_history(raw: pd.DataFrame, by_country: pd.DataFrame):
    """Fixed retained cohort, with no silent partial-country totals."""
    validated = get_validation_country_set(by_country)
    hist = raw.loc[raw.country.isin(validated) & raw.year.between(1994, 2025)].copy()
    hist = complete_historical_scrap_gaps(hist)
    hist = hist[hist.year.between(1995, 2024)].copy()
    valid = np.isfinite(hist[['G','scrap_use_actual']]).all(axis=1)
    counts = hist.loc[valid].groupby('year').country.nunique().reindex(range(1995,2025),fill_value=0)
    # India has no generation in 1995 (nor in 1994), with missing exports.
    # Start at the first year of the uninterrupted complete-cohort interval.
    incomplete = counts.index[counts.ne(len(validated))]
    start = int(incomplete.max()) + 1 if len(incomplete) else 1995
    if start >= 2024:
        raise RuntimeError('Fig3 has no useful complete retained-cohort historical interval')
    if len(incomplete) and list(incomplete) != list(range(1995,start)):
        raise RuntimeError(f'Fig3 has unresolved internal historical gaps: {list(incomplete)}')
    coverage = pd.DataFrame({'year':counts.index,'complete_countries':counts.values,
                             'retained_countries':len(validated),'included':counts.index>=start})
    omitted = hist.loc[~valid, ['country','year','G','scrap_use_actual','scrap_import_kt','scrap_export_kt']].copy()
    return hist.loc[hist.year.ge(start)].copy(), coverage, omitted


def aggregate_continental_series(raw: pd.DataFrame, future: pd.DataFrame, by_country: pd.DataFrame):
    """Regional histories plus the complete retained-country modeled total.

    Fig. 3d is NOT RoW. It represents the sum of ALL retained countries,
    including those plotted in Asia, Europe, and North America. Only the
    panel aggregates are changed here; no upstream data are modified.
    """
    validated = get_validation_country_set(by_country)
    # Netherlands is in the validated set but missing from the legacy map.
    # Supply the explicit European region so every validated country is counted.
    fig3_regions = dict(CONTINENT_MAP, Netherlands='Europe')
    missing = validated - set(fig3_regions)
    if missing:
        raise RuntimeError(f'Fig. 3 modeled countries lack region assignments: {sorted(missing)}')
    valid_continent = {c: fig3_regions[c] for c in validated}

    hist, _, _ = fig3_completed_history(raw, by_country)
    hist['continent'] = hist['country'].map(valid_continent)
    hist_agg = hist.groupby(['continent', 'year'], as_index=False).agg(
        G=('G', 'sum'), use=('scrap_use_actual', 'sum'))
    hist_total = hist.groupby('year', as_index=False).agg(
        G=('G', 'sum'), use=('scrap_use_actual', 'sum'))
    hist_total['continent'] = 'Total'
    hist_agg = pd.concat([hist_agg, hist_total], ignore_index=True)

    fut = future[future['country'].isin(validated)].copy()
    fut['continent'] = fut['country'].map(valid_continent)
    fut = fut[fut['year'].between(2025, 2035)].copy()
    cols = dict(
        G=('scrap_generation_forecast_kt', 'sum'),
        G_lo=('scrap_generation_low_TSU_kt', 'sum'),
        G_hi=('scrap_generation_high_TSU_kt', 'sum'),
        use=('scrap_use_requirement_forecast_kt', 'sum'),
        gap=('domestic_scrap_gap_forecast_kt', 'sum'),
    )
    fut_agg = fut.groupby(['continent', 'year'], as_index=False).agg(**cols)
    fut_total = fut.groupby('year', as_index=False).agg(**cols)
    fut_total['continent'] = 'Total'
    fut_agg = pd.concat([fut_agg, fut_total], ignore_index=True)

    # Guard against accidentally substituting a RoW residual for Fig. 3d.
    h = hist_total.set_index('year')
    f = fut_total.set_index('year')
    if not np.allclose(h[['G', 'use']].to_numpy(),
                       hist.groupby('year')[['G', 'scrap_use_actual']].sum().to_numpy(),
                       rtol=1e-12, atol=1e-6, equal_nan=True):
        raise RuntimeError('Fig. 3d historical total failed its consistency check')
    if not np.allclose(f[['G', 'use']].to_numpy(),
                       fut.groupby('year')[['scrap_generation_forecast_kt', 'scrap_use_requirement_forecast_kt']].sum().to_numpy(),
                       rtol=1e-12, atol=1e-6, equal_nan=True):
        raise RuntimeError('Fig. 3d projected total failed its consistency check')
    return hist_agg, fut_agg


def draw_continent_panel(ax, continent: str, hist_agg: pd.DataFrame, fut_agg: pd.DataFrame, letter: str, *, show_ylabel: bool = True):
    """Draw one regional time-series panel with its OWN y scale."""
    panel_label(ax, letter, x=0.00, y=1.1)
    h = hist_agg[hist_agg['continent'] == continent].sort_values('year')
    f = fut_agg[fut_agg['continent'] == continent].sort_values('year')
    ax.axvspan(2024.5, 2035.5, color=COL['forecast_bg'], alpha=1.0, zorder=0)
    ax.plot(h['year'], kt_to_mt(h['G']), color=COL['surplus'], linewidth=1.45, label='Historical generation')
    ax.plot(h['year'], kt_to_mt(h['use']), color=COL['shortage'], linewidth=1.45, label='Historical use')
    if not f.empty:
        ax.fill_between(f['year'], kt_to_mt(f['G_lo']), kt_to_mt(f['G_hi']), color=COL['band'], alpha=1.0, label='Forecast band')
        ax.plot(f['year'], kt_to_mt(f['G']), color=COL['surplus'], linestyle='--', linewidth=1.5, label='Forecast generation')
        ax.plot(f['year'], kt_to_mt(f['use']), color=COL['shortage'], linestyle='--', linewidth=1.5, label='Forecast use')
    ax.axvline(2024.5, color='#777777', linestyle=':', linewidth=0.85)
    ax.set_xlim(int(h.year.min()), 2035)

    # Per-panel scaling: preserve local variation instead of forcing Asia/Europe/
    # North America/Global onto one common 0-650 Mt range.
    vals = []
    for col in ['G', 'use']:
        vals.extend(kt_to_mt(h[col].dropna().to_numpy(dtype=float)).tolist())
    if not f.empty:
        for col in ['G_lo', 'G_hi', 'G', 'use']:
            vals.extend(kt_to_mt(f[col].dropna().to_numpy(dtype=float)).tolist())
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(vals):
        vmin, vmax = float(vals.min()), float(vals.max())
        span = max(vmax - vmin, max(abs(vmax), 1.0) * 0.08)
        pad = 0.10 * span
        lo = max(0.0, vmin - pad)
        hi = vmax + pad
        ax.set_ylim(lo, hi)

    apply_axis_style(ax, xlabel=None, ylabel='Mt' if show_ylabel else '', grid_axis='both', tick_pad=2.0)
    add_inline_header(ax, continent, x=0.025, y=0.965)

def create_main_fig3_continental_balance(data: dict[str, pd.DataFrame], outdir: Path):
    raw = data['01_country_year_raw_drivers.csv']
    future = data['22_future_scrap_generation_and_gap_2025_2035.csv']
    balance = data['48_future_RAS_trade_balance_targets.csv']
    by_country = data['43_rolling_origin_validation_by_country.csv']

    completed, coverage, omitted = fig3_completed_history(raw, by_country)
    historical_gap_audit(completed).to_csv(outdir/'Fig3_interpolated_gaps_QA.csv',index=False)
    coverage.to_csv(outdir/'Fig3_historical_cohort_coverage_QA.csv',index=False)
    omitted.to_csv(outdir/'Fig3_unresolved_historical_gaps_QA.csv',index=False)
    hist_agg, fut_agg = aggregate_continental_series(raw, future, by_country)
    hist_agg.to_csv(outdir/'Fig3_historical_regional_QA.csv',index=False)
    fut_agg.to_csv(outdir/'Fig3_projected_regional_QA.csv',index=False)
    bal_scope = choose_available_scope(balance)
    if bal_scope is not None:
        bal = balance[(balance['scope'].astype(str) == bal_scope) & (balance['year'] == 2035)].copy()
    else:
        bal = balance[balance['year'] == 2035].copy()
    exporters = bal.nlargest(8, 'surplus_kt')[['country', 'surplus_kt']].sort_values('surplus_kt')
    importers = bal.nlargest(8, 'shortage_kt')[['country', 'shortage_kt']].sort_values('shortage_kt')

    # Manual axes: the right-hand balance panel no longer shares the legend row,
    # so its x label cannot be pushed outside the canvas by the left-side legend.
    fig = plt.figure(figsize=FIGSIZE['fig3'])
    # Compact but non-overlapping 2x2 block.  The inter-row gap is deliberately
    # ~0.07 figure units: enough for the lower-row panel letters, but not the large
    # dead band seen in V122.  Top and bottom margins are kept symmetric-ish.
    left, ts_right = 0.067, 0.620
    col_gap = 0.046
    ts_w = (ts_right - left - col_gap) / 2.0
    top_y, bot_y, row_h = 0.608, 0.195, 0.320
    axA = fig.add_axes([left, top_y, ts_w, row_h])
    axB = fig.add_axes([left + ts_w + col_gap, top_y, ts_w, row_h])
    axC = fig.add_axes([left, bot_y, ts_w, row_h])
    axD = fig.add_axes([left + ts_w + col_gap, bot_y, ts_w, row_h])
    axL = fig.add_axes([left, 0.028, ts_right-left, 0.065])
    axE = fig.add_axes([0.635, bot_y, 0.220, top_y + row_h - bot_y])

    draw_continent_panel(axA, 'Asia', hist_agg, fut_agg, 'A', show_ylabel=True)
    draw_continent_panel(axB, 'Europe', hist_agg, fut_agg, 'B', show_ylabel=False)
    draw_continent_panel(axC, 'North America', hist_agg, fut_agg, 'C', show_ylabel=True)
    draw_continent_panel(axD, 'Total', hist_agg, fut_agg, 'D', show_ylabel=False)

    for ax in [axA, axB]:
        ax.set_xlabel('')
        ax.tick_params(axis='x', labelbottom=False)
    for ax in [axC, axD]:
        ax.set_xticks([2000, 2010, 2020, 2030])
        ax.set_xlabel('Year', fontsize=FS_AXIS_LABEL, labelpad=2.0)
    for ax in [axA, axB, axC, axD]:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune='both'))

    legend_handles = [
        Line2D([0], [0], color=COL['surplus'], lw=1.65, label='Historical generation'),
        Line2D([0], [0], color=COL['shortage'], lw=1.65, label='Historical use'),
        Line2D([0], [0], color=COL['surplus'], lw=1.75, ls='--', label='Forecast generation'),
        Line2D([0], [0], color=COL['shortage'], lw=1.75, ls='--', label='Forecast use'),
        Rectangle((0, 0), 1, 1, facecolor=COL['band'], edgecolor='none', alpha=1.0, label='Forecast band'),
    ]
    axL.axis('off')
    axL.legend(handles=legend_handles, frameon=False, ncol=3, loc='center', bbox_to_anchor=(0.50, 0.56),
               fontsize=FS_LEGEND, handlelength=2.18, columnspacing=0.92,
               handletextpad=0.45, borderaxespad=0.0, labelspacing=0.24)

    panel_label(axE, 'E', x=0.00, y=1.045)
    y1 = np.arange(len(exporters))
    y2 = np.arange(len(importers)) + len(exporters) + 1.35
    axE.barh(y1, kt_to_mt(exporters['surplus_kt']), color=COL['surplus'])
    axE.barh(y2, -kt_to_mt(importers['shortage_kt']), color=COL['shortage'])
    axE.axvline(0, color='#666666', lw=0.85)
    axE.set_yticks(list(y1) + list(y2), list(exporters['country']) + list(importers['country']))
    axE.yaxis.tick_right()
    axE.tick_params(axis='y', labelright=True, labelleft=False, pad=4.5, labelsize=FS_TICK)
    for lab in axE.get_yticklabels():
        lab.set_horizontalalignment('left')
    apply_axis_style(axE, xlabel='Net balance in 2035 (Mt)', ylabel=None, grid_axis='x', tick_pad=1.6)
    axE.xaxis.labelpad = 1.6
    xmax = max(float(np.nanmax(kt_to_mt(exporters['surplus_kt']))) if len(exporters) else 1.0, 1.0)
    xmin = min(float(np.nanmin(-kt_to_mt(importers['shortage_kt']))) if len(importers) else -1.0, -1.0)
    axE.set_xlim(1.16 * xmin, 1.20 * xmax)

    save_figure(fig, outdir / 'Fig2_continental_balance_and_gaps')


# =============================================================================
# FIG. 4 NATIVE TRADE-MAP HELPERS
# =============================================================================
FIG4_REST_OF_WORLD_NAME = 'Rest of world'
FIG4_UNKNOWN_CU_EDGE_COLOR = '#7f7f7f'
FIG4_LABEL_OFFSETS = {
    'France': (4.5, 4.0),
    'Japan': (5.0, 2.7),
    'South Korea': (4.0, -2.2),
}
FIG4_FALLBACK_POSITIONS = {
    'Argentina': (-64.2, -34.6), 'Australia': (134.5, -25.5), 'Austria': (14.6, 47.6),
    'Belgium': (4.7, 50.8), 'Brazil': (-52.9, -10.8), 'Bulgaria': (25.3, 42.7),
    'Canada': (-96.0, 56.0), 'Chile': (-71.0, -30.0), 'China': (103.8, 35.5),
    'Colombia': (-74.1, 4.6), 'Czech Republic': (15.5, 49.8), 'Denmark': (10.0, 56.1),
    'Egypt': (30.8, 26.8), 'Finland': (26.0, 64.5), 'France': (2.2, 46.2),
    'Germany': (10.4, 51.1), 'Greece': (22.4, 39.0), 'Hungary': (19.5, 47.2),
    'India': (78.9, 22.9), 'Indonesia': (118.0, -2.5), 'Iran': (53.7, 32.4),
    'Ireland': (-8.2, 53.3), 'Israel': (35.0, 31.2), 'Italy': (12.6, 42.9),
    'Japan': (138.0, 36.2), 'Kazakhstan': (67.3, 48.2), 'Malaysia': (102.3, 4.3),
    'Mexico': (-102.0, 23.6), 'Netherlands': (5.5, 52.2), 'Norway': (8.5, 61.5),
    'Poland': (19.4, 52.1), 'Portugal': (-8.0, 39.7), 'Romania': (24.9, 45.9),
    'Russia': (96.8, 61.5), 'Saudi Arabia': (44.5, 24.0), 'South Africa': (24.0, -29.0),
    'South Korea': (127.9, 36.4), 'Spain': (-3.7, 40.3), 'Sweden': (15.0, 62.0),
    'Switzerland': (8.2, 46.8), 'Thailand': (101.0, 15.3), 'Türkiye': (35.2, 39.1),
    'Ukraine': (31.2, 48.8), 'United Kingdom': (-2.8, 54.5), 'United States': (-98.5, 39.8),
    'Vietnam': (108.3, 15.8), 'Global rest': (0.0, 0.0), FIG4_REST_OF_WORLD_NAME: (0.0, 0.0),
}


def fig4_prepare_native_balance(balance: pd.DataFrame, target_year: int = 2035, scope: str = 'primary20') -> pd.DataFrame:
    d = balance.copy()
    d['country'] = d['country'].map(fig1_canonical_country)
    if 'scope' in d.columns:
        d = d[d['scope'].astype(str).eq(scope)].copy()
    if 'year' in d.columns:
        yy = pd.to_numeric(d['year'], errors='coerce')
        if (yy == target_year).any():
            d = d.loc[yy == target_year].copy()
        else:
            d = d.loc[yy == yy.max()].copy()
    for c in ['surplus_kt', 'shortage_kt', 'net_balance_kt']:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors='coerce')
    if 'net_balance_kt' not in d.columns:
        d['net_balance_kt'] = d['surplus_kt'].fillna(0.0) - d['shortage_kt'].fillna(0.0)
    keep = ['country', 'surplus_kt', 'shortage_kt', 'net_balance_kt']
    return d[keep].dropna(subset=['country']).reset_index(drop=True)


def fig4_prepare_native_flows(flows: pd.DataFrame, target_year: int = 2035, scope: str = 'primary20') -> pd.DataFrame:
    d = flows.copy()
    src_col = 'exporter' if 'exporter' in d.columns else ('src' if 'src' in d.columns else None)
    dst_col = 'importer' if 'importer' in d.columns else ('dst' if 'dst' in d.columns else None)
    flow_col = 'flow_kt' if 'flow_kt' in d.columns else ('flow' if 'flow' in d.columns else None)
    if src_col is None or dst_col is None or flow_col is None:
        raise KeyError('Future net-balance-KL trade flows must contain exporter/importer/flow_kt (or equivalent) columns.')
    if 'scope' in d.columns:
        d = d[d['scope'].astype(str).eq(scope)].copy()
    if 'year' in d.columns:
        yy = pd.to_numeric(d['year'], errors='coerce')
        if (yy == target_year).any():
            d = d.loc[yy == target_year].copy()
        else:
            d = d.loc[yy == yy.max()].copy()
    d = d.rename(columns={src_col: 'exporter', dst_col: 'importer', flow_col: 'flow_kt'})
    d['exporter'] = d['exporter'].map(fig1_canonical_country)
    d['importer'] = d['importer'].map(fig1_canonical_country)
    d['flow_kt'] = pd.to_numeric(d['flow_kt'], errors='coerce')
    d = d.dropna(subset=['exporter', 'importer', 'flow_kt'])
    d = d[(d['exporter'] != d['importer']) & np.isfinite(d['flow_kt']) & (d['flow_kt'] > 0)].copy()
    if 'is_rest_of_world_edge' not in d.columns:
        d['is_rest_of_world_edge'] = d['exporter'].eq(FIG4_REST_OF_WORLD_NAME) | d['importer'].eq(FIG4_REST_OF_WORLD_NAME)
    if 'exporter_cu_pct' in d.columns:
        d['exporter_cu_pct'] = pd.to_numeric(d['exporter_cu_pct'], errors='coerce')
    return d.reset_index(drop=True)


def fig4_prepare_native_cu(cu: pd.DataFrame) -> pd.DataFrame:
    d = cu.copy()
    cc = 'country' if 'country' in d.columns else next((c for c in ['Country', 'Country/Area'] if c in d.columns), None)
    vc = next((c for c in ['cu_content_pct', 'prod_est', 'cu', 'Cu', 'copper'] if c in d.columns), None)
    if cc is None or vc is None:
        d = pd.DataFrame(columns=['country', 'cu_content_pct'])
    else:
        d = d[[cc, vc]].copy()
        d.columns = ['country', 'cu_content_pct']
        d['country'] = d['country'].map(fig1_canonical_country)
        d['cu_content_pct'] = pd.to_numeric(d['cu_content_pct'], errors='coerce')
        d = d.dropna(subset=['country', 'cu_content_pct'])
        d = d.drop_duplicates('country', keep='last')
    # Enforce the literature anchors confirmed from Panasiuk et al. (2022) SI Table S2.
    # This overrides any older legacy fallback values such as Japan=0.279 or China=0.090.
    anchor_df = pd.DataFrame({'country': list(PANASIUK_CU_ANCHORS.keys()), 'cu_content_pct': list(PANASIUK_CU_ANCHORS.values())})
    if d.empty:
        d = anchor_df.copy()
    else:
        d = d[~d['country'].isin(anchor_df['country'])]
        d = pd.concat([d, anchor_df], ignore_index=True)
    return d.drop_duplicates('country', keep='last').sort_values('country').reset_index(drop=True)


def fig4_compute_exposure_from_flows(flows: pd.DataFrame, cu_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = flows.copy()
    if 'exporter_cu_pct' not in d.columns:
        d = d.merge(cu_df.rename(columns={'country': 'exporter'}), on='exporter', how='left')
        d = d.rename(columns={'cu_content_pct': 'exporter_cu_pct'})
    d['exporter_cu_pct'] = pd.to_numeric(d.get('exporter_cu_pct'), errors='coerce')
    d['cu_known'] = np.isfinite(d['exporter_cu_pct'])
    nat = d.loc[~d['is_rest_of_world_edge'].astype("boolean").fillna(False)].copy()
    if nat.empty:
        cols = ['scope', 'year', 'importer', 'total_import_kt', 'known_cu_import_kt', 'known_cu_weighted_sum',
                'known_cu_flow_share', 'known_cu_weighted_mean_pct']
        return d, pd.DataFrame(columns=cols)
    nat['known_flow_kt'] = np.where(nat['cu_known'], nat['flow_kt'], 0.0)
    nat['known_weighted_cu'] = np.where(nat['cu_known'], nat['flow_kt'] * nat['exporter_cu_pct'], 0.0)
    gcols = [c for c in ['scope', 'year', 'importer'] if c in nat.columns]
    expo = nat.groupby(gcols, as_index=False).agg(
        total_import_kt=('flow_kt', 'sum'),
        known_cu_import_kt=('known_flow_kt', 'sum'),
        known_cu_weighted_sum=('known_weighted_cu', 'sum'),
    )
    expo['known_cu_flow_share'] = np.divide(
        expo['known_cu_import_kt'], expo['total_import_kt'],
        out=np.zeros(len(expo), dtype=float), where=expo['total_import_kt'].to_numpy(dtype=float) > 0
    )
    expo['known_cu_weighted_mean_pct'] = np.where(
        expo['known_cu_import_kt'] > 0, expo['known_cu_weighted_sum'] / expo['known_cu_import_kt'], np.nan
    )
    return d, expo


def fig4_compare_exposure_tables(recomputed: pd.DataFrame, saved: pd.DataFrame, *, scope: str = 'primary20', year: int = 2035) -> tuple[pd.DataFrame, str]:
    if saved is None or saved.empty or recomputed.empty:
        return pd.DataFrame(), 'saved-54 table unavailable or empty'
    a = recomputed.copy()
    b = saved.copy()
    if 'scope' in a.columns:
        a = a[a['scope'].astype(str).eq(scope)].copy()
    if 'year' in a.columns:
        a = a[pd.to_numeric(a['year'], errors='coerce').eq(year)].copy()
    if 'scope' in b.columns:
        b = b[b['scope'].astype(str).eq(scope)].copy()
    if 'year' in b.columns:
        b = b[pd.to_numeric(b['year'], errors='coerce').eq(year)].copy()
    key = 'importer'
    cols = [key, 'total_import_kt', 'known_cu_import_kt', 'known_cu_flow_share', 'known_cu_weighted_mean_pct']
    a = a[[c for c in cols if c in a.columns]].copy()
    b = b[[c for c in cols if c in b.columns]].copy()
    qa = a.merge(b, on=key, how='outer', suffixes=('_recalc', '_saved'))
    for c in ['total_import_kt', 'known_cu_import_kt', 'known_cu_flow_share', 'known_cu_weighted_mean_pct']:
        rc, sc = f'{c}_recalc', f'{c}_saved'
        if rc in qa.columns and sc in qa.columns:
            qa[f'{c}_absdiff'] = np.abs(pd.to_numeric(qa[rc], errors='coerce') - pd.to_numeric(qa[sc], errors='coerce'))
    share_diff = float(pd.to_numeric(qa.get('known_cu_flow_share_absdiff'), errors='coerce').fillna(0.0).max()) if not qa.empty else np.nan
    mean_diff = float(pd.to_numeric(qa.get('known_cu_weighted_mean_pct_absdiff'), errors='coerce').fillna(0.0).max()) if not qa.empty else np.nan
    summary = f'max |coverage diff|={share_diff:.3g}; max |mean Cu diff|={mean_diff:.3g}'
    return qa, summary


def fig4_resolve_position_file(base_dir: Path) -> Path | None:
    candidates = [
        base_dir / 'ITN_pos.txt',
        base_dir.parent / 'ITN_pos.txt',
        base_dir / 'save' / 'ITN_pos.txt',
        base_dir.parent / 'save' / 'ITN_pos.txt',
        ROOT / 'ITN_pos.txt',
        ROOT.parent / 'ITN_pos.txt',
        ROOT / 'save' / 'ITN_pos.txt',
        ROOT.parent / 'save' / 'ITN_pos.txt',
        ROOT.parent.parent / 'save' / 'ITN_pos.txt',
    ]
    seen = set()
    for p in candidates:
        try:
            rp = p.expanduser().resolve()
        except Exception:
            rp = p
        if rp in seen:
            continue
        seen.add(rp)
        if rp.exists():
            return rp
    for root in [base_dir, ROOT, ROOT.parent]:
        if root.exists() and root.is_dir():
            try:
                for p in root.rglob('ITN_pos.txt'):
                    return p
            except Exception:
                pass
    return None


def fig4_load_position_dict(pos_path: Path | None, countries: list[str]) -> dict[str, tuple[float, float]]:
    pos = {}
    if pos_path is not None and pos_path.exists():
        with open(pos_path, 'rb') as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            raw = obj
        elif isinstance(obj, (tuple, list)) and len(obj) >= 1 and isinstance(obj[-1], dict):
            raw = obj[-1]
        else:
            raw = {}
        for k, v in raw.items():
            kk = fig1_canonical_country(k)
            try:
                lon, lat = float(v[0]), float(v[1])
            except Exception:
                continue
            if np.isfinite(lon) and np.isfinite(lat):
                pos[kk] = (lon, lat)
    for c in countries:
        if c not in pos and c in FIG4_FALLBACK_POSITIONS:
            pos[c] = FIG4_FALLBACK_POSITIONS[c]
    return pos


def fig4_shared_cu_norm(cu_df: pd.DataFrame):
    """Use the exporter proxy range for both exporter and weighted-mean colors."""
    vals = pd.to_numeric(cu_df['cu_content_pct'], errors='coerce').to_numpy(float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return mcolors.Normalize(0., 1., clip=True)
    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        lo, hi = max(0., lo - .005), hi + .005
    return mcolors.Normalize(lo, hi, clip=True)


def fig4_edge_color_from_cu(value: float, vmin: float, vmax: float):
    if not np.isfinite(value):
        return FIG4_UNKNOWN_CU_EDGE_COLOR
    q = 0.5 if vmax <= vmin else float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    return FIG4_CU_CMAP(q)


def fig4_offset_points_along_segment(ax, lon0, lat0, lon1, lat1, pad0_pt=0.0, pad1_pt=0.0):
    """Offset segment endpoints in display-space points so arrowheads sit outside nodes."""
    p0 = np.asarray(ax.transData.transform((lon0, lat0)), dtype=float)
    p1 = np.asarray(ax.transData.transform((lon1, lat1)), dtype=float)
    vec = p1 - p0
    dist = float(np.hypot(vec[0], vec[1]))
    if dist <= 1e-9:
        return float(lon0), float(lat0), float(lon1), float(lat1)
    unit = vec / dist
    px_per_pt = ax.figure.dpi / 72.0
    pad0_px = max(0.0, float(pad0_pt)) * px_per_pt
    pad1_px = max(0.0, float(pad1_pt)) * px_per_pt
    total_pad = pad0_px + pad1_px
    if total_pad > 0.82 * dist:
        scale = (0.82 * dist) / total_pad
        pad0_px *= scale
        pad1_px *= scale
    q0 = p0 + unit * pad0_px
    q1 = p1 - unit * pad1_px
    d0 = ax.transData.inverted().transform(q0)
    d1 = ax.transData.inverted().transform(q1)
    return float(d0[0]), float(d0[1]), float(d1[0]), float(d1[1])


def fig4_draw_trade_arc(ax, lon0, lat0, lon1, lat1, color, width, alpha=0.35, zorder=3,
                        start_pad_pt=0.0, end_pad_pt=0.0):
    lon0, lat0, lon1, lat1 = fig4_offset_points_along_segment(
        ax, lon0, lat0, lon1, lat1, pad0_pt=start_pad_pt, pad1_pt=end_pad_pt
    )
    verts = [(lon0, lat0), ((lon0 + lon1) / 2.0, max(lat0, lat1) + 0.18 * abs(lon1 - lon0)), (lon1, lat1)]
    path = MplPath(verts, [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
    # Draw once: the old PathPatch + arrow painted the shaft twice.
    arrow = FancyArrowPatch(path=path, arrowstyle='-|>', mutation_scale=4.7 + 1.45 * width,
                            linewidth=width, color=color, alpha=alpha, zorder=zorder,
                            capstyle='round', shrinkA=0.0, shrinkB=0.0)
    ax.add_patch(arrow)


def fig4_draw_base_map(ax):
    try:
        from mpl_toolkits.basemap import Basemap
        m = Basemap(projection='cyl', llcrnrlon=FIG4_LON_MIN, urcrnrlon=FIG4_LON_MAX,
                    llcrnrlat=FIG4_LAT_MIN, urcrnrlat=FIG4_LAT_MAX, resolution='c', ax=ax)
        m.drawmapboundary(fill_color='white', linewidth=0)
        m.fillcontinents(color='0.94', lake_color='white', zorder=0)
        m.drawcoastlines(linewidth=0.35, color='0.55', zorder=1)
        m.drawcountries(linewidth=0.22, color='0.72', zorder=1)
    except Exception:
        ax.set_facecolor('white')
        ax.grid(alpha=0.07, linewidth=0.4)
    ax.set_xlim(FIG4_LON_MIN, FIG4_LON_MAX)
    ax.set_ylim(FIG4_LAT_MIN, FIG4_LAT_MAX)


def fig4_select_map_edges(flows: pd.DataFrame) -> pd.DataFrame:
    if flows.empty:
        return flows
    z = flows[(~flows['is_rest_of_world_edge'].astype("boolean").fillna(False)) & (flows['flow_kt'] > 0)].copy()
    if 'is_modeled_to_modeled_edge' in z.columns:
        z = z[z['is_modeled_to_modeled_edge'].astype("boolean").fillna(False).astype(bool)].copy()
    elif 'is_external_trade_edge' in z.columns:
        z = z[~z['is_external_trade_edge'].astype("boolean").fillna(False).astype(bool)].copy()
    else:
        raise RuntimeError('Fig. 4D map requires an explicit modeled-to-modeled trade edge flag')
    if z.empty:
        return z
    z = z.sort_values('flow_kt', ascending=False)
    total = float(z['flow_kt'].sum())
    z['cum_share'] = z['flow_kt'].cumsum() / max(total, 1e-12)
    n = max(1, int(np.searchsorted(z['cum_share'].to_numpy(dtype=float), FIG4_NATIVE_EDGE_COVERAGE, side='left') + 1))
    n = min(max(n, 20), FIG4_NATIVE_EDGE_MAX_N, len(z))
    return z.head(n).copy()


def plot_fig4_trade_map_on_ax(ax, balance_summary: pd.DataFrame, trade: pd.DataFrame,
                              pos_dic: dict[str, tuple[float, float]], cu_df: pd.DataFrame):
    """Render Fig4A from the native 48/49/53 outputs with a Europe inset."""
    if balance_summary.empty or trade.empty or not pos_dic:
        ax.text(0.5, 0.5, 'Projected trade/Cu map unavailable', ha='center', va='center', fontsize=FS_AXIS_LABEL)
        ax.axis('off')
        return []

    cu_map = dict(zip(cu_df['country'], pd.to_numeric(cu_df['cu_content_pct'], errors='coerce'))) if len(cu_df) else {}
    cu_norm = fig4_shared_cu_norm(cu_df)
    cu_min, cu_max = cu_norm.vmin, cu_norm.vmax

    node = balance_summary[balance_summary['country'].isin(pos_dic)].copy()
    node = node[~node['country'].isin(['Global rest', FIG4_REST_OF_WORLD_NAME])].copy()
    node['abs_balance'] = np.abs(pd.to_numeric(node['net_balance_kt'], errors='coerce').fillna(0.0))
    node['lon'] = node['country'].map(lambda c: pos_dic[c][0])
    node['lat'] = node['country'].map(lambda c: pos_dic[c][1])
    node['cu_value'] = node['country'].map(cu_map)
    _node_abs = np.abs(pd.to_numeric(node['net_balance_kt'], errors='coerce').fillna(0.0).to_numpy(dtype=float))
    _node_mx = max(float(np.nanmax(_node_abs)) if len(_node_abs) else 1.0, 1.0)
    _node_strength = np.sqrt(np.clip(_node_abs / _node_mx, 0.0, 1.0))
    _node_diam_pt = FIG4_NODE_DIAMETER_MIN_PT + (FIG4_NODE_DIAMETER_MAX_PT - FIG4_NODE_DIAMETER_MIN_PT) * _node_strength
    # Keep arrowheads clear of square corners. The original circular padding
    # is unchanged; square markers use the configured outer-side scale.
    _square_cu = FIG4_CU_NODE_STYLE in ('square', 'square_outline')
    _has_cu = np.isfinite(pd.to_numeric(node['cu_value'], errors='coerce').to_numpy(float))
    _square = _has_cu & _square_cu
    _square_side = FIG4_CU_SQUARE_SCALE * (_node_diam_pt + FIG4_NODE_OUTLINE_PT)
    _pad = np.where(_square, _square_side / np.sqrt(2.0), 0.5 * _node_diam_pt)
    node_pad_pt = dict(zip(node['country'], _pad))

    edge = fig4_select_map_edges(trade)
    edge = edge[edge['exporter'].isin(pos_dic) & edge['importer'].isin(pos_dic)].copy()
    edge = edge[~edge['exporter'].isin(['Global rest', FIG4_REST_OF_WORLD_NAME])].copy()
    edge = edge[~edge['importer'].isin(['Global rest', FIG4_REST_OF_WORLD_NAME])].copy()
    edge['src_cu'] = pd.to_numeric(edge.get('exporter_cu_pct'), errors='coerce')

    # Both maps use the same physical widths and opacity, including in the inset.
    fmax = max(float(edge['flow_kt'].max()), 1e-9) if not edge.empty else 1.0

    def _draw_edges(ax_, edge_df, zbase=4.0):
        if edge_df.empty:
            return
        f = edge_df['flow_kt'].to_numpy(dtype=float)
        strength = np.sqrt(np.clip(f / fmax, 0.0, 1.0))
        widths = FIG4_EDGE_WIDTH_MIN_PT + (FIG4_EDGE_WIDTH_MAX_PT - FIG4_EDGE_WIDTH_MIN_PT) * strength
        tmp = edge_df.copy()
        tmp['_w'] = widths
        tmp = tmp.sort_values('flow_kt', ascending=True)
        for _, r in tmp.iterrows():
            lon0, lat0 = pos_dic[str(r['exporter'])]
            lon1, lat1 = pos_dic[str(r['importer'])]
            color = fig4_edge_color_from_cu(float(r['src_cu']), cu_min, cu_max)
            start_pad = node_pad_pt.get(str(r['exporter']), FIG4_NODE_DIAMETER_MIN_PT * 0.5) + 0.45
            end_pad = node_pad_pt.get(str(r['importer']), FIG4_NODE_DIAMETER_MIN_PT * 0.5) + 1.35
            fig4_draw_trade_arc(ax_, lon0, lat0, lon1, lat1, color=color, width=float(r['_w']), alpha=FIG4_EDGE_ALPHA,
                                zorder=zbase if np.isfinite(r['src_cu']) else zbase - 0.5,
                                start_pad_pt=start_pad, end_pad_pt=end_pad)

    def _draw_nodes(ax_, node_df):
        if node_df.empty:
            return
        bal = pd.to_numeric(node_df['net_balance_kt'], errors='coerce').to_numpy(dtype=float)
        mag = np.abs(bal)
        node_strength = np.sqrt(np.clip(mag / _node_mx, 0.0, 1.0))
        node_diam_pt = FIG4_NODE_DIAMETER_MIN_PT + (FIG4_NODE_DIAMETER_MAX_PT - FIG4_NODE_DIAMETER_MIN_PT) * node_strength
        node_s = node_diam_pt ** 2
        node_colors = np.where(bal >= 0, COL['surplus'], COL['shortage'])
        has_cu = np.isfinite(pd.to_numeric(node_df['cu_value'], errors='coerce').to_numpy(float))
        square = has_cu & _square_cu
        cu_width = FIG4_CU_SQUARE_OUTLINE_PT if _square_cu else FIG4_CU_OUTLINE_PT
        outline_widths = np.where(has_cu, cu_width, FIG4_NODE_OUTLINE_PT)
        outline_colors = np.where(has_cu, FIG4_CU_OUTLINE_COLOR, '#222222')
        # Enlarge square markers using the configured outer-side scale.
        # Subtract the stroke width because Matplotlib centers it on the path.
        outer_diam = node_diam_pt + FIG4_NODE_OUTLINE_PT
        marker_diameters = np.where(square, FIG4_CU_SQUARE_SCALE * outer_diam,
                                    outer_diam) - outline_widths
        # Give each shape a matching white halo, without adding an outer ring.
        for mask, marker in ((~square, 'o'), (square, 's')):
            if not mask.any():
                continue
            halo_s = node_s[mask] * 1.10 * (FIG4_CU_SQUARE_SCALE**2 if marker == 's' else 1.0)
            ax_.scatter(node_df.loc[mask, 'lon'], node_df.loc[mask, 'lat'],
                        s=halo_s, marker=marker, c='white', edgecolors='none',
                        alpha=0.92, zorder=5)
            ax_.scatter(node_df.loc[mask, 'lon'], node_df.loc[mask, 'lat'],
                        s=marker_diameters[mask]**2, marker=marker,
                        c=node_colors[mask], edgecolors=outline_colors[mask],
                        linewidths=outline_widths[mask], alpha=1.0, zorder=6)

    fig4_draw_base_map(ax)
    ax.set_aspect('equal', adjustable='box')
    _draw_edges(ax, edge, zbase=4.0)
    eu_edge = edge[edge['exporter'].isin(FIG4_EUROPE_FOCUS) & edge['importer'].isin(FIG4_EUROPE_FOCUS)].copy()
    _draw_nodes(ax, node)

    # Europe inset placed in the open lower-left ocean area.
    x0, y0, w0, h0 = FIG4_INSET_RECT
    ax_in = ax.inset_axes([x0, y0, w0, h0])
    fig4_draw_base_map(ax_in)
    ax_in.set_facecolor('white')
    ax_in.patch.set_alpha(0.96)
    ax_in.set_aspect('equal', adjustable='box')
    ex0, ex1, ey0, ey1 = FIG4_INSET_BOUNDS
    ax_in.set_xlim(ex0, ex1)
    ax_in.set_ylim(ey0, ey1)
    _draw_edges(ax_in, eu_edge, zbase=4.0)
    eu_node = node[node['country'].isin(FIG4_EUROPE_FOCUS)].copy()
    _draw_nodes(ax_in, eu_node)
    ax_in.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax_in.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_edgecolor('#666666')

    if FIG4_SHOW_MAP_LABELS:
        for country in FIG4_LABEL_COUNTRIES:
            if country not in pos_dic or country not in set(node['country']):
                continue
            lon, lat = pos_dic[country]
            dx, dy = FIG4_LABEL_OFFSETS.get(country, (4.0, 3.0))
            ax.annotate(country, xy=(lon, lat), xycoords='data', xytext=(lon + dx, lat + dy), textcoords='data',
                        ha='left', va='center', fontsize=FIG4_MAP_LABEL_FS, color='#222222',
                        arrowprops=dict(arrowstyle='-', color='#555555', lw=0.5, shrinkA=2, shrinkB=2),
                        bbox=dict(boxstyle='round,pad=0.10', facecolor='white', edgecolor='none', alpha=FIG4_LABEL_BOX_ALPHA), zorder=20)

    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    return [
        Line2D([0], [0], marker='o', color='w', label='Surplus', markerfacecolor=COL['surplus'], markeredgecolor='#222222', markeredgewidth=FIG4_NODE_OUTLINE_PT, markersize=5.2),
        Line2D([0], [0], marker='o', color='w', label='Shortage', markerfacecolor=COL['shortage'], markeredgecolor='#222222', markeredgewidth=FIG4_NODE_OUTLINE_PT, markersize=5.2),
        Line2D([0], [0], marker='s' if _square_cu else 'o', color='w', label='Country with Cu estimate', markerfacecolor='#e4e4e4', markeredgecolor=FIG4_CU_OUTLINE_COLOR, markeredgewidth=FIG4_CU_SQUARE_OUTLINE_PT if _square_cu else FIG4_CU_OUTLINE_PT, markersize=5.2),
        Line2D([0], [0], color=FIG4_UNKNOWN_CU_EDGE_COLOR, alpha=FIG4_EDGE_ALPHA, lw=1.2, label='Flow without Cu estimate'),
    ]


def prepare_fig5_panelA_country_table(future: pd.DataFrame, by_country: pd.DataFrame, expo_saved: pd.DataFrame,
                                   target_year: int = 2035, scope: str = 'primary20') -> pd.DataFrame:
    """Combine modeled-system imports, anchor-covered imports, Cu exposure, and future gap/surplus for integrated Fig3A."""
    fut = future.copy()
    fut['country'] = fut['country'].map(normalize_country)
    fut = fut[pd.to_numeric(fut['year'], errors='coerce').eq(target_year)].copy()
    fut['gap_mt'] = kt_to_mt(pd.to_numeric(fut['domestic_scrap_gap_forecast_kt'], errors='coerce').to_numpy(float))

    expo = expo_saved.copy()
    if 'scope' in expo.columns:
        expo = expo[expo['scope'].astype(str).eq(scope)].copy()
    if 'year' in expo.columns:
        expo = expo[pd.to_numeric(expo['year'], errors='coerce').eq(target_year)].copy()
    expo['country'] = expo['importer'].map(normalize_country) if 'importer' in expo.columns else expo['country'].map(normalize_country)
    expo['total_import_mt'] = kt_to_mt(pd.to_numeric(expo['total_import_kt'], errors='coerce').to_numpy(float))
    expo['known_share'] = pd.to_numeric(expo['known_cu_flow_share'], errors='coerce')
    expo['known_import_mt'] = expo['total_import_mt'] * expo['known_share']
    expo['cu_mean_pct'] = pd.to_numeric(expo['known_cu_weighted_mean_pct'], errors='coerce')
    expo = expo[['country', 'total_import_mt', 'known_share', 'known_import_mt', 'cu_mean_pct']].drop_duplicates(subset=['country'])

    df = fut[['country', 'gap_mt']].merge(expo, on='country', how='left')
    excluded = FIG3_EXCLUDED_MINOR_COUNTRIES
    panel = df[~df['country'].isin(excluded)].copy()
    panel['has_cu'] = np.isfinite(pd.to_numeric(panel['cu_mean_pct'], errors='coerce')) & np.isfinite(pd.to_numeric(panel['known_import_mt'], errors='coerce')) & (pd.to_numeric(panel['known_import_mt'], errors='coerce') > 0)
    panel = panel.sort_values('country').reset_index(drop=True)
    return panel

def short_panel_country(name: str) -> str:
    return FIG3_PANEL_COUNTRY_LABELS.get(str(name), str(name))



def _nice_positive_bound(value: float) -> float:
    """Return a compact publication-friendly upper bound >= value."""
    value = float(value) if np.isfinite(value) else 0.0
    if value <= 0:
        return 1.0
    target = value * 1.08
    exponent = 10.0 ** np.floor(np.log10(target))
    scaled = target / exponent
    for step in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0):
        if scaled <= step + 1e-12:
            return float(step * exponent)
    return float(10.0 * exponent)


def _format_mt_tick(value: float, bound: float) -> str:
    if bound >= 8:
        return f'{value:.0f}'
    if bound >= 2:
        return f'{value:.1f}'.rstrip('0').rstrip('.')
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def draw_integrated_panelA(ax, panelA: pd.DataFrame):
    """Mirrored Fig. 3A with independent import and net-gap scales.

    Left half
        Gross projected imports to modeled countries from ALL exporter countries,
        including explicitly represented historical outside partners. The outline
        includes all; the colored bar includes only Cu-characterized exporters.

    Right half
        Domestic 2035 net balance magnitude, i.e. |use - generation|.  Red denotes
        shortage and blue denotes surplus.

    The two halves intentionally use *independent* Mt scales.  Both are mapped to
    the same visual half-width so the zero divider remains exactly centred even
    when KL gross imports are much larger than the domestic net gap.  Tick labels
    report the physical Mt values for each side.
    """
    y = np.arange(len(panelA), dtype=float)
    total_import = pd.to_numeric(panelA['total_import_mt'], errors='coerce').fillna(0.0).to_numpy(float)
    known_import = pd.to_numeric(panelA['known_import_mt'], errors='coerce').fillna(0.0).to_numpy(float)
    gap_vals = pd.to_numeric(panelA['gap_mt'], errors='coerce').fillna(0.0).to_numpy(float)
    cu_vals = pd.to_numeric(panelA['cu_mean_pct'], errors='coerce').to_numpy(float)
    has_cu = panelA['has_cu'].astype("boolean").fillna(False).to_numpy(bool)
    labels = [short_panel_country(c) for c in panelA['country']]

    total_outline_color = '#666666'
    cu_cmap = mcolors.LinearSegmentedColormap.from_list(
        'cu_import_panel', ['#f3e2c8', '#c98a3d', '#8d5316']
    )
    finite_cu = cu_vals[np.isfinite(cu_vals)]
    cu_min = float(np.min(finite_cu)) if len(finite_cu) else 0.0
    cu_max = float(np.max(finite_cu)) if len(finite_cu) else 1.0
    if cu_max <= cu_min:
        cu_max = cu_min + 1e-6
    cu_norm = mcolors.Normalize(vmin=cu_min, vmax=cu_max)

    left_max = max(float(np.nanmax(total_import)) if len(total_import) else 0.0, 1e-9)
    right_max = max(float(np.nanmax(np.abs(gap_vals))) if len(gap_vals) else 0.0, 1e-9)
    left_bound = _nice_positive_bound(left_max)
    right_bound = _nice_positive_bound(right_max)

    # Convert each physical quantity to its own half-panel coordinate.  This is
    # equivalent to two independent horizontal axes sharing the country rows.
    left_width = np.clip(total_import / left_bound, 0.0, 1.0)
    known_width = np.clip(known_import / left_bound, 0.0, 1.0)
    right_width = np.clip(np.abs(gap_vals) / right_bound, 0.0, 1.0)

    # Hollow gross-import envelope plus coloured Cu-anchor-covered subset.
    ax.barh(
        y, -left_width, height=0.66,
        facecolor='none', edgecolor=total_outline_color, linewidth=0.80, zorder=2,
    )
    known = np.where(has_cu & (known_import > 0))[0]
    if len(known):
        ax.barh(
            y[known], -known_width[known], height=0.42,
            color=cu_cmap(cu_norm(cu_vals[known])), edgecolor='none', zorder=4,
        )

    # Domestic net gap/surplus on its own right-hand scale.
    ax.barh(
        y, right_width, height=0.42,
        color=[COL['shortage'] if g > 0 else COL['surplus'] for g in gap_vals],
        edgecolor='white', linewidth=0.40, zorder=4,
    )
    ax.axvline(0.0, color='#444444', linewidth=0.85, zorder=5)

    ax.set_yticks(y, labels)
    ax.tick_params(axis='y', pad=0.8, labelsize=6.6)
    for lbl in ax.get_yticklabels():
        lbl.set_clip_on(False)

    # Choose clean physical ticks independently on the two sides, then map them
    # into the normalized half-panel coordinates.  This keeps labels such as
    # 5/10/15 rather than awkward quarter-bound values such as 4/8/11/15.
    tick_locator = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
    left_values = tick_locator.tick_values(0.0, left_bound)
    right_values = tick_locator.tick_values(0.0, right_bound)
    left_values = left_values[(left_values > 1e-12) & (left_values <= left_bound * 1.0000001)]
    right_values = right_values[(right_values > 1e-12) & (right_values <= right_bound * 1.0000001)]
    left_pos = left_values / left_bound
    right_pos = right_values / right_bound
    ticks = np.r_[-left_pos[::-1], 0.0, right_pos]
    ticklabels = (
        [_format_mt_tick(v, left_bound) for v in left_values[::-1]]
        + ['0']
        + [_format_mt_tick(v, right_bound) for v in right_values]
    )
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels)
    ax.set_xlim(-1.08, 1.08)
    ax.tick_params(axis='x', labelsize=6.25, pad=1.3, width=DEFAULT_SPINE_W)
    ax.grid(True, axis='x', alpha=GRID_ALPHA)
    for spine in ax.spines.values():
        spine.set_linewidth(DEFAULT_SPINE_W)

    # Two independent half-axis labels.  Keep each label strictly inside its own
    # half so the texts never collide at the zero divider, while preserving the
    # same baseline as panels B and C.
    a_xlabel_y = -0.155
    ax.text(0.225, a_xlabel_y, 'Total imports (Mt)', transform=ax.transAxes,
            ha='center', va='top', fontsize=FS_AXIS_LABEL, fontweight='normal',
            color='#222222', clip_on=False)
    ax.text(0.775, a_xlabel_y, 'Projected gap (Mt)', transform=ax.transAxes,
            ha='center', va='top', fontsize=FS_AXIS_LABEL, fontweight='normal',
            color='#222222', clip_on=False)

    return {
        'cmap': cu_cmap,
        'norm': cu_norm,
        'total_outline_color': total_outline_color,
        'left_bound': left_bound,
        'right_bound': right_bound,
    }


def draw_integrated_panelA_legend(ax, info: dict):
    """Compact key for the restored mirrored Fig. 3A."""
    ax.axis('off')

    # Cu colour scale occupies the left half of A's key row; the categorical
    # legend occupies the right half.  Keeping both inside the A column avoids
    # stealing vertical space from B/C and keeps the whole top row balanced.
    # Align the top of the Cu colour bar with the categorical legend block on the
    # right so the whole A-key row reads as one line.
    # Lower the colour bar slightly so its top aligns with the categorical key
    # on the right, then give the label a little more breathing room below it.
    cax = ax.inset_axes([0.000, 0.56, 0.405, 0.21])
    sm = matplotlib.cm.ScalarMappable(norm=info['norm'], cmap=info['cmap'])
    cb = plt.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_label('Mean Cu content (wt.%)', fontsize=5.9)
    cb.ax.xaxis.set_label_coords(0.50, -1.65)
    cb.ax.tick_params(labelsize=5.8, width=DEFAULT_SPINE_W, pad=0.7, length=1.8)

    handles = [
        Patch(facecolor='none', edgecolor=info['total_outline_color'], linewidth=0.8, label='Total imports'),
        Patch(facecolor='#c98a3d', edgecolor='none', label='Cu-known imports'),
        Patch(facecolor=COL['shortage'], edgecolor='none', label='Shortage'),
        Patch(facecolor=COL['surplus'], edgecolor='none', label='Surplus'),
    ]
    ax.legend(
        handles=handles, frameon=False, loc='upper left', bbox_to_anchor=(0.505, 0.82),
        fontsize=5.85, ncol=2, handlelength=0.95, columnspacing=0.58,
        labelspacing=0.18, handletextpad=0.30, borderaxespad=0.0,
    )

def compute_recovery_uplift(future: pd.DataFrame, by_country: pd.DataFrame, refit: pd.DataFrame, target_year: int = 2035) -> pd.DataFrame:
    """Compute recovery-rate uplift needed to close positive future scrap gaps.

    This function was accidentally dropped in V107 during a large layout refactor.
    It is restored verbatim in logic, using the current validation-domain helper.
    """
    validated = get_validation_country_set(by_country)
    df = future[(future['country'].isin(validated)) & (future['year'] == target_year)].copy()
    df = df[df['domestic_scrap_gap_forecast_kt'] > 0].copy()
    refit_small = refit[['country', 'beta_sum']].rename(columns={'beta_sum': 'current_recovery_rate'})
    df = df.merge(refit_small, on='country', how='left')

    anchor = pd.to_numeric(df['forecast_anchor_adjustment_kt'], errors='raise')
    numerator = df['scrap_use_requirement_forecast_kt'] - df['prompt_component_kt'] - anchor
    df['required_multiplier'] = np.where(
        df['delayed_component_kt'] > 0,
        numerator / df['delayed_component_kt'],
        np.nan,
    )
    df['required_recovery_rate'] = df['current_recovery_rate'] * df['required_multiplier']
    df['required_recovery_rate_capped'] = df['required_recovery_rate'].clip(lower=0.0, upper=1.0)
    df['hits_recovery_cap'] = df['required_recovery_rate'] > 1.0
    df['recovery_uplift'] = df['required_recovery_rate_capped'] - df['current_recovery_rate']

    scale_at_cap = np.where(
        df['current_recovery_rate'] > 0,
        df['required_recovery_rate_capped'] / df['current_recovery_rate'],
        np.nan,
    )
    df['generation_at_capped_recovery_kt'] = (
        np.maximum(0.0, df['prompt_component_kt'] + anchor + df['delayed_component_kt'] * scale_at_cap)
    )
    df['residual_gap_at_recovery_cap_kt'] = np.maximum(
        df['scrap_use_requirement_forecast_kt'] - df['generation_at_capped_recovery_kt'],
        0.0,
    )

    df['gap_share_of_current_generation_pct'] = 100 * df['domestic_scrap_gap_forecast_kt'] / df['scrap_generation_forecast_kt']
    df = df.sort_values('domestic_scrap_gap_forecast_kt', ascending=False)
    keep = [
        'country', 'year', 'domestic_scrap_gap_forecast_kt', 'scrap_generation_forecast_kt', 'scrap_use_requirement_forecast_kt',
        'prompt_component_kt', 'delayed_component_kt', 'required_multiplier', 'current_recovery_rate', 'required_recovery_rate',
        'required_recovery_rate_capped', 'hits_recovery_cap', 'recovery_uplift', 'generation_at_capped_recovery_kt',
        'residual_gap_at_recovery_cap_kt', 'gap_share_of_current_generation_pct'
    ]
    for c in ['forecast_anchor_adjustment_kt', 'forecast_anchor_applied']:
        if c in df.columns:
            keep.append(c)
    return df[keep]


def model_domain_import_baseline(
    data: dict[str, pd.DataFrame], baci_dir: Path | None,
    domain: set[str], baseline_year: int = 2024,
) -> tuple[pd.DataFrame, dict]:
    """Historical gross imports WITHIN the identical 24-country trade domain.

    Preferred reference: actual 2024 BACI HS7204 bilateral data, if the original
    2024 pickle is available. Otherwise use the HISTORICAL multi-year BACI prior
    already exported by the pipeline. The prior is a five-year average (2020-24
    for the current V72 source), NOT observed 2024 bilateral trade. The fallback
    comparison is explicitly named '2020-24 mean to 2035', never '2024 to 2035'.

    Importantly, this method does not infer 2024 country-pair trade by scaling
    historical totals, and does not use the model's future optimized flows as a
    historical baseline. Cross-domain and rest-of-world links are excluded at
    BOTH ends of the comparison.
    """
    domain = set(map(normalize_country, domain))
    if not domain:
        raise RuntimeError('Internal-import baseline requires a nonempty retained-country domain.')

    actual = pd.DataFrame()
    candidate = baci_dir / f'BACI_4digits_{int(baseline_year)}.pk' if baci_dir is not None else None
    if candidate is not None and candidate.is_file():
        actual = fig1_load_baci_year(baci_dir, baseline_year)
        if actual.empty:
            raise RuntimeError(f'Found {candidate} but could not decode any BACI HS7204 flows; do not silently substitute the average.')

    if not actual.empty:
        pairs = actual[['exporter', 'importer', 'flow_kt']].copy()
        origin = 'annual_BACI_HS7204_2024'
        baseline_label = '2024'
        baseline_period = '2024'
    else:
        prior = data['45_BACI_HS7204_recent_prior.csv'].copy()
        pairs = prior[['exporter', 'importer', 'prior_flow_kt']].rename(columns={'prior_flow_kt':'flow_kt'})
        origin = prior.attrs.get('prior_provenance', 'recent_BACI_five_year_prior')
        baseline_label = '2020–24 mean'
        baseline_period = '2020–2024'
    pairs['exporter'] = pairs['exporter'].map(normalize_country)
    pairs['importer'] = pairs['importer'].map(normalize_country)
    pairs['flow_kt'] = pd.to_numeric(pairs['flow_kt'], errors='coerce')
    if pairs['flow_kt'].isna().any() or (pairs['flow_kt'] < 0).any():
        raise RuntimeError('Invalid historical BACI gross flows for internal-import baseline.')
    internal = pairs[pairs['exporter'].isin(domain) & pairs['importer'].isin(domain) & (pairs['exporter'] != pairs['importer'])].copy()
    if internal.empty:
        raise RuntimeError('No historical BACI trade between the retained model countries.')
    imports = internal.groupby('importer', as_index=False).agg(current_internal_import_kt=('flow_kt', 'sum'))
    imports = pd.DataFrame({'country': sorted(domain)}).merge(imports.rename(columns={'importer':'country'}), on='country', how='left')
    imports['current_internal_import_kt'] = imports['current_internal_import_kt'].fillna(0.0)
    imports['baseline_period'] = baseline_period
    imports['baseline_source'] = origin
    imports['historical_scope'] = 'both exporter and importer in fixed 24-country domain'
    coverage = {
        'baseline_label': baseline_label,
        'baseline_period': baseline_period,
        'source': origin,
        'baseline_internal_trade_kt': float(internal.flow_kt.sum()),
        'baseline_all_pairs_kt': float(pairs.flow_kt.sum()),
        'baseline_internal_share_of_available_pairs': float(internal.flow_kt.sum()/pairs.flow_kt.sum()),
        'baseline_all_pairs_is_global': bool(origin=='full_global_baci_prior' or origin=='annual_BACI_HS7204_2024'),
        'n_model_countries': len(domain),
        'n_internal_pairs_positive': len(internal),
        'baseline_zeros': sorted(imports.loc[imports.current_internal_import_kt.le(0),'country'].tolist()),
    }
    return imports, coverage


def create_main_fig5_strategies(base_dir: Path, data: dict[str, pd.DataFrame], outdir: Path, baci_dir: Path | None = None, styles=None):
    future = data['22_future_scrap_generation_and_gap_2025_2035.csv']
    by_country = data['43_rolling_origin_validation_by_country.csv']
    refit = data['17_final_full_history_scrap_refit.csv']
    national_trade = data['45b_national_scrap_trade_yearbook_first_1995_2024.csv'].copy()
    trade_qa = data['45c_trade_data_QA.csv'].copy()
    expo_saved = data['54_Cu_import_exposure.csv'].copy()
    balance_raw = data['48_future_RAS_trade_balance_targets.csv']
    flows_raw = data['49_future_RAS_trade_flows.csv']
    trade_diag = data['52_future_RAS_trade_diagnostics.csv']
    cu_raw = data['53_explicit_Cu_estimates_used.csv']

    trade_scope = choose_available_scope(balance_raw) or choose_available_scope(expo_saved) or 'primary20'
    uplift = compute_recovery_uplift(future, by_country, refit, target_year=2035)
    trade2024 = national_trade[national_trade['year'].eq(2024)].copy()
    trade2024 = trade2024[[c for c in [
        'country', 'selected_import_kt', 'selected_export_kt', 'selected_net_import_kt',
        'selected_import_source', 'selected_export_source', 'selected_trade_complete',
        'baci_import_kt', 'baci_export_kt', 'baci_net_import_kt',
        'accounting_net_import_from_G_use_kt', 'selected_vs_accounting_class',
    ] if c in trade2024.columns]].copy()
    trade2024['country'] = trade2024['country'].map(fig1_canonical_country)
    # The historical source table can contain both Türkiye and mojibake
    # TÃ¼rkiye. They refer to the SAME country, and the worldsteel source
    # is preferred to the BACI fallback. Never merge both rows into uplift.
    src = trade2024['selected_import_source'].fillna('').astype(str) if 'selected_import_source' in trade2024.columns else pd.Series('',index=trade2024.index)
    trade2024['_quality_rank'] = np.where(src.str.startswith('worldsteel'),2,np.where(src.str.contains('BACI|baci',case=False),1,0))
    trade2024 = trade2024.sort_values(['country','_quality_rank'],ascending=[True,False]).drop_duplicates('country',keep='first').drop(columns=['_quality_rank'])
    trade2024 = trade2024.rename(columns={
        'selected_import_kt': 'current_import_kt', 'selected_export_kt': 'current_export_kt',
        'selected_net_import_kt': 'current_net_import_kt', 'selected_import_source': 'current_import_source',
        'selected_export_source': 'current_export_source'})
    uplift['country'] = uplift['country'].map(normalize_country)
    trade2024 = trade2024.rename(columns={
        'current_import_kt': 'national_2024_import_kt',
        'current_export_kt': 'national_2024_export_kt',
        'current_net_import_kt': 'national_2024_net_import_kt',
        'current_import_source': 'national_2024_import_source',
        'current_export_source': 'national_2024_export_source',
    })
    uplift = uplift.merge(trade2024, on='country', how='left',validate='many_to_one')

    # Precisely the same bilateral country set in historical and projected trade.
    domain = get_validation_country_set(by_country, preferred='validated_20pct')
    base_imports, historical_coverage = _v146_world_import_baseline(data, domain)
    uplift = uplift.merge(base_imports, on='country', how='left',validate='many_to_one')
    uplift['current_import_kt'] = pd.to_numeric(uplift['current_internal_import_kt'], errors='coerce')
    uplift['current_import_source'] = historical_coverage['source']
    (outdir / 'QA_Fig4_all_partner_import_baseline.json').write_text(
        json.dumps(historical_coverage, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    base_imports.to_csv(outdir / 'QA_Fig4_all_partner_import_baseline_by_country.csv', index=False)
    print(f"[FIG4 SCOPE] Worldwide-partner import baseline: {historical_coverage['baseline_label']} "
          f"({historical_coverage['source']}); historical gross imports to retained model countries "
          f"{historical_coverage['baseline_internal_trade_kt']/1000:.3f} Mt.",flush=True)
    if historical_coverage['baseline_all_pairs_is_global']:
        print(f"[FIG4 SCOPE] All-partner trade into retained domain as share of global BACI: "
              f"{100*historical_coverage['baseline_internal_share_of_available_pairs']:.1f}%.", flush=True)
    else:
        print('[FIG4 SCOPE] Global trade coverage not estimated: historical prior was reconstructed from scoped KL flows.',flush=True)

    # For the upgraded Fig. 3C, use the actual projected 2035 gross imports from the
    # KL trade allocation rather than the old import-only counterfactual (= gap).
    expo2035 = expo_saved.copy()
    if 'scope' in expo2035.columns:
        expo2035 = expo2035[expo2035['scope'].astype(str).eq(trade_scope)].copy()
    if 'year' in expo2035.columns:
        expo2035 = expo2035[pd.to_numeric(expo2035['year'], errors='coerce').eq(2035)].copy()
    if 'importer' in expo2035.columns:
        expo2035['country'] = expo2035['importer'].map(normalize_country)
    else:
        expo2035['country'] = expo2035['country'].map(normalize_country)
    expo2035['projected_import_kt'] = pd.to_numeric(expo2035['total_import_kt'], errors='coerce')
    expo2035 = expo2035[['country', 'projected_import_kt']].drop_duplicates(subset=['country'])
    uplift = uplift.merge(expo2035, on='country', how='left',validate='many_to_one')

    # 2035 54_Cu_import_exposure includes ALL external-country suppliers.
    # 2019/20–2024 historical denominator uses exactly that worldwide scope.
    uplift['trade_data_available'] = (
        np.isfinite(uplift['current_internal_import_kt'])
        & (uplift['current_internal_import_kt'] > 0)
        & np.isfinite(uplift['projected_import_kt'])
    )
    uplift['recovery_increase_pct'] = np.where(uplift['current_recovery_rate'] > 0,
        100.0 * (uplift['required_recovery_rate_capped'] / uplift['current_recovery_rate'] - 1.0), np.nan)
    uplift['required_import_only_kt'] = uplift['domestic_scrap_gap_forecast_kt']
    denominator = uplift['current_internal_import_kt'].replace(0, np.nan)
    # Signed change is essential: an import decline must remain NEGATIVE.
    uplift['import_change_pct'] = 100.0 * (uplift['projected_import_kt'] / denominator - 1.0)
    uplift['import_increase_pct'] = uplift['import_change_pct']  # compatibility with existing panel C fields
    uplift['baseline_period'] = historical_coverage['baseline_period']
    uplift['comparison_scope'] = 'all_country_exports_to_retained_model_importers'
    # Total imports are a conditional trade allocation, not independently
    # verified external-country future supply capacity.
    uplift['current_imports_already_cover_future_gap'] = pd.NA
    if uplift.country.duplicated().any(): raise RuntimeError('Duplicate 2035 country rows after canonical trade merge')
    uplift.to_csv(outdir / 'derived_recovery_uplift_2035.csv', index=False)
    comp_cols = ['country', 'baseline_period', 'current_internal_import_kt', 'projected_import_kt',
                 'import_change_pct', 'trade_data_available', 'comparison_scope']
    uplift[comp_cols].to_csv(outdir / 'QA_Fig4_all_partner_import_change_2035.csv', index=False)

    qa_cols = [c for c in ['country', 'validated_20pct', 'expanded_20pct', 'validated_15pct', 'latest_trade_missing', 'present_in_recent_BACI_prior', 'qa_issue'] if c in trade_qa.columns]
    if 'country' in trade_qa.columns:
        trade_qa['country'] = trade_qa['country'].map(normalize_country)
    trade_qa[qa_cols].to_csv(outdir / 'derived_trade_QA_for_Fig3.csv', index=False)

    # Compute scatter eligibility first; display selection is applied below.
    scatter_df = uplift[np.isfinite(uplift['required_recovery_rate'])].copy()

    # Select the same eight largest shortages as before, then sort by the
    # actual blue bar endpoint. barh draws its first row at the bottom.
    panel_a_ranked = scatter_df[np.isfinite(scatter_df['domestic_scrap_gap_forecast_kt'])].copy()
    panel_a_ranked = panel_a_ranked[panel_a_ranked['domestic_scrap_gap_forecast_kt'] > 0].copy()
    panel_a_ranked = panel_a_ranked.sort_values(
        ['domestic_scrap_gap_forecast_kt', 'required_recovery_rate_capped', 'recovery_increase_pct', 'country'],
        ascending=[False, False, False, True], kind='stable'
    )
    top_ranked = panel_a_ranked.head(8).copy()
    top = (top_ranked.assign(_main_bar_length=np.maximum(top_ranked.current_recovery_rate,
                                                       top_ranked.required_recovery_rate_capped))
           .sort_values(['_main_bar_length', 'country'], ascending=[True, False], kind='stable')
           .drop(columns='_main_bar_length'))
    recovery_country_order = top.country.iloc[::-1].tolist()

    panelA = prepare_fig5_panelA_country_table(future, by_country, expo_saved, target_year=2035, scope=trade_scope)
    # Legacy exposure table is still used for QA against the published V162 quantities,
    # but the displayed import panel is now re-ranked directly from the harmonized two-period
    # imports table below so that only countries with positive import growth are shown.
    panelA = (panelA.loc[panelA['country'].ne('China')]
              .loc[pd.to_numeric(panelA['known_import_mt'], errors='coerce').fillna(0) > 0]
              .sort_values(['known_import_mt', 'country'], ascending=[False, True], kind='stable')
              .head(10)
              .reset_index(drop=True))
    balance_summary = fig4_prepare_native_balance(balance_raw, target_year=2035, scope=trade_scope)
    flows = fig4_prepare_native_flows(flows_raw, target_year=2035, scope=trade_scope)
    cu_df = fig4_prepare_native_cu(cu_raw)
    flows, expo = fig4_compute_exposure_from_flows(flows, cu_df)
    expo_qa, expo_summary = fig4_compare_exposure_tables(expo, expo_saved, scope=trade_scope, year=2035)
    if not expo_qa.empty:
        expo_qa.to_csv(outdir / 'derived_fig3_panelD_exposure_QA.csv', index=False)
    map_countries = sorted(set(balance_summary['country']) | set(flows['exporter']) | set(flows['importer']))
    pos_dic = fig4_load_position_dict(fig4_resolve_position_file(base_dir), map_countries)

    # V163: calculate historical and projected Cu with the SAME exporter anchors.
    imports = fig4_period_import_table(data, flows, cu_df, set(domain), base_imports)
    # Reconcile all 24 modeled importers with the actual source projected totals.
    check = imports.merge(expo2035,on='country',validate='one_to_one')
    if len(check)!=len(domain) or not np.allclose(check.projected_total_mt*1000,check.projected_import_kt,rtol=1e-10,atol=1e-3):
        raise RuntimeError('Fig4b projected totals do not match Fig4c/source exposure')
    imports = imports.merge(base_imports[['country','baseline_period']],on='country',validate='one_to_one')
    imports.to_csv(outdir/'QA_Fig4_two_period_import_Cu_all_countries.csv',index=False)
    # Same eight shortage countries, but rank by visible blue bar height,
    # excluding the separate Cu-known bar. For declining imports, the tallest
    # blue bar is the historical total rather than the projected total.
    selected = imports.loc[imports.country.isin(recovery_country_order)].copy()
    selected['recovery_rank'] = selected.country.map({c: i for i,c in enumerate(recovery_country_order)})
    selected = (selected.assign(_main_bar_length=np.maximum(selected.current_total_mt,
                                                            selected.projected_total_mt))
                .sort_values(['_main_bar_length', 'country'], ascending=[False, True], kind='stable')
                .drop(columns='_main_bar_length').reset_index(drop=True))
    imports['shown_in_panel_b'] = imports.country.isin(selected.country)
    imports['panel_b_order'] = imports.country.map({c:i+1 for i,c in enumerate(selected.country)})
    selected.to_csv(outdir/'QA_Fig4_panel_b_values.csv',index=False)
    cu_check = selected.merge(panelA[['country','known_import_mt','cu_mean_pct']],on='country',how='left')
    if len(cu_check):
        diff = (cu_check.projected_known_mt-cu_check.known_import_mt).abs().max()
        mean_diff = (cu_check.projected_mean_cu_pct-cu_check.cu_mean_pct).abs().max()
        print(f'[FIG4 Cu QA] Difference from V162 saved exposure on displayed countries: max known mass {diff:.6g} Mt; max mean Cu {mean_diff:.6g} wt.%.',flush=True)
        cu_check.to_csv(outdir/'QA_Fig4_Cu_anchor_comparison.csv',index=False)
        if diff>1e-6 or mean_diff>1e-6:
            print('[FIG4 Cu QA] WARNING: common-anchor recomputation differs from the saved exposure. Inspect QA before publication.',flush=True)
    # Keep map colors consistent with the Cu anchors used by the period plots.
    flows['exporter_cu_pct'] = flows.exporter.map(cu_df.set_index('country').cu_content_pct)
    flows['cu_known'] = np.isfinite(flows.exporter_cu_pct)
    # Apply the same display-country mode used by the scatter renderer.
    # Signed changes, including declining gross imports, remain eligible.
    scatter_qa = scatter_df[np.isfinite(scatter_df.import_increase_pct) & np.isfinite(scatter_df.recovery_increase_pct)
                            & scatter_df.trade_data_available.astype("boolean").fillna(False)].copy()
    if FIG4_SCATTER_COUNTRY_MODE == 'common':
        scatter_qa = scatter_qa[scatter_qa.country.isin(set(top.country) & set(selected.country))]
    elif FIG4_SCATTER_COUNTRY_MODE == 'union':
        scatter_qa = scatter_qa[scatter_qa.country.isin(set(top.country) | set(selected.country))]
    elif FIG4_SCATTER_COUNTRY_MODE != 'all_eligible':
        raise ValueError('Unknown FIG4_SCATTER_COUNTRY_MODE')
    scatter_qa[['country','recovery_increase_pct','import_increase_pct','hits_recovery_cap']].to_csv(
        outdir/'QA_Fig4_scatter_displayed_countries.csv', index=False)
    fig4_render_vertical_variants(outdir,top,scatter_df,selected,historical_coverage['baseline_label'],
                                  balance_summary,flows,pos_dic,cu_df,styles=styles)


# V163: figure-only design variants. No fitting or trade optimization.
FIG4_IMPORT_STYLES = ('sequential', 'centered')
# Shared naming convention for recovery, imports, and scatter.
FIG4_COUNTRY_LABEL_MODE = 'names'  # 'names' or 'iso3'
FIG4_SCATTER_COUNTRY_MODE = 'union'  # 'common', 'union', or 'all_eligible'
FIG4_CAP_MARKER_FACE = '#EBC49C'
FIG4_CAP_MARKER_EDGE = '#9B7856'
FIG4_IMPORT_LABEL_ROTATION = 70

# Layout only: both variants use the same single future-Cu sidecar.
FIG4_IMPORT_LABELS = {'Türkiye':'TUR', 'Spain':'ESP', 'Germany':'DEU',
    'Italy':'ITA', 'Netherlands':'NLD', 'France':'FRA', 'United States':'USA',
    'South Korea':'KOR', 'Austria':'AUT', 'Japan':'JPN', 'Sweden':'SWE',
    'Mexico':'MEX', 'United Kingdom':'GBR', 'China':'CHN', 'India':'IND',
    'Belgium':'BEL', 'Brazil':'BRA', 'Canada':'CAN', 'Czech Republic':'CZE',
    'Poland':'POL', 'Slovakia':'SVK', 'Hungary':'HUN', 'Finland':'FIN',
    'Switzerland':'CHE', 'Ukraine':'UKR', 'Russia':'RUS', 'Portugal':'PRT',
    'Norway':'NOR', 'South Africa':'ZAF', 'Romania':'ROU', 'Thailand':'THA'}


def fig4_country_label(country):
    if FIG4_COUNTRY_LABEL_MODE == 'iso3':
        return FIG4_IMPORT_LABELS.get(country, short_panel_country(country))
    return short_panel_country(country)


def fig4_period_import_table(data, flows, cu_df, domain, baseline):
    """All exporters, identical fixed exporter-level Cu anchors in both periods.

    Historical Cu is an estimate based on the observed trade mix, NOT historical
    direct concentration measurements. Future Cu is a conditional trade-mix
    estimate, not an extrapolation of exporters' metallurgical composition.
    """
    prior = data['45_BACI_HS7204_recent_prior.csv'].copy()
    prior = prior.rename(columns={'prior_flow_kt':'flow_kt'})
    cu_lookup = cu_df.set_index('country')['cu_content_pct']
    def summarize(frame, prefix):
        z = frame[['exporter','importer','flow_kt']].copy()
        for k in ('exporter','importer'):
            z[k] = z[k].map(fig1_canonical_country)
        z = z[z.importer.isin(domain) & z.exporter.ne(z.importer)].copy()
        z['flow_kt'] = pd.to_numeric(z.flow_kt, errors='coerce')
        if z.flow_kt.isna().any() or (z.flow_kt < 0).any():
            raise ValueError('Invalid bilateral trade volume in Fig4 '+prefix)
        z['cu'] = z.exporter.map(cu_lookup)
        known = np.isfinite(z.cu)
        z['known'] = np.where(known,z.flow_kt,0.)
        z['weighted'] = np.where(known,z.flow_kt*z.cu,0.)
        s = z.groupby('importer').agg(total=('flow_kt','sum'),known=('known','sum'),weighted=('weighted','sum'))
        s = s.reindex(sorted(domain),fill_value=0.)
        s['mean_cu_pct'] = s.weighted.div(s.known.where(s.known>0))
        s['known_share'] = s.known.div(s.total.where(s.total>0))
        s['total_mt'] = s.total/1000.
        s['known_mt'] = s.known/1000.
        if (s.known > s.total + 1e-7).any():
            raise ValueError('Cu-known mass exceeds gross imports')
        s = s[['total_mt','known_mt','mean_cu_pct','known_share']].add_prefix(prefix+'_')
        return s.rename_axis('country')
    h = summarize(prior,'current')
    f = summarize(flows,'projected')
    result = h.join(f).reset_index()
    check = result.merge(baseline[['country','current_internal_import_kt']],on='country',validate='one_to_one')
    if not np.allclose(check.current_total_mt*1000,check.current_internal_import_kt,rtol=1e-10,atol=1e-3):
        raise RuntimeError('Fig4b historical totals do not match Fig4c baseline')
    result['import_change_pct'] = 100*(result.projected_total_mt/result.current_total_mt.where(result.current_total_mt>0)-1)
    result['import_change_mt'] = result.projected_total_mt-result.current_total_mt
    result['cu_change_pct_points'] = result.projected_mean_cu_pct-result.current_mean_cu_pct
    return result


def fig4_draw_import_variant(ax, key, df, style, baseline_label, norm, cmap):
    """Overlay historical and projected total imports, plus a projected Cu side bar.

    Historical imports are light blue and projected 2035 imports are dark blue.
    Both periods have exactly the same width and position. The visible color
    order reverses for declines, without side outlines or hatch marks.
    The separate Cu side bar still reports projected Cu-known imports, colored by
    projected mean Cu concentration.
    """
    x = np.arange(len(df), dtype=float)
    h = df.current_total_mt.to_numpy(float)
    f = df.projected_total_mt.to_numpy(float)
    fk = df.projected_known_mt.to_numpy(float)
    fc = df.projected_mean_cu_pct.to_numpy(float)
    pale, dark = COL['current'], COL['required']

    # Identical width and x position for both periods, exactly as in the
    # original stacked-bar silhouette. The shorter period covers the lower
    # part of the taller period; only the order of the two colors changes.
    main_w, cu_w = .46, .25
    xm, xc = x - .15, x + .255
    inc = f >= h
    dec = ~inc
    ax.bar(xm, np.minimum(h, f), width=main_w,
           color=np.where(inc, pale, dark), edgecolor='none', zorder=3)
    ax.bar(xm, np.abs(f - h), bottom=np.minimum(h, f), width=main_w,
           color=np.where(inc, dark, pale), edgecolor='none', zorder=3)
    different = (h > 0) & (f > 0) & (h != f)
    ax.hlines(np.minimum(h, f)[different],
              xm[different]-main_w/2, xm[different]+main_w/2,
              color='white', lw=.65, zorder=4)

    ok = (fk > 0) & np.isfinite(fc)
    ax.bar(xc[ok], fk[ok], width=cu_w, color=cmap(norm(fc[ok])),
           edgecolor='#916737', linewidth=.30, zorder=4)

    ax.set_xlim(-.55, len(x)-.45)
    ax.set_ylim(0, _nice_positive_bound(max(float(np.max(np.r_[h, f])), 1.)))
    ax.set_xticks(x, [fig4_country_label(c) for c in df.country])
    if FIG4_COUNTRY_LABEL_MODE == 'names':
        plt.setp(ax.get_xticklabels(), rotation=FIG4_IMPORT_LABEL_ROTATION, ha='right', rotation_mode='anchor')
    apply_axis_style(ax, ylabel='Gross imports (Mt)', grid_axis='y', tick_pad=1.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis='x', labelsize=5.9, length=2, pad=2)
    ax.yaxis.labelpad = 1.0
    key.axis('off')
    handles = [
        Patch(facecolor=pale, label=baseline_label),
        Patch(facecolor=dark, label='Projected imports (2035)'),
        Patch(facecolor=cmap(0.5), label='Cu-known imports (2035)'),
    ]
    key.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, 1.00), frameon=False,
               ncol=2, fontsize=5.7, handlelength=1.0, columnspacing=.7, handletextpad=.28,
               labelspacing=.18, borderaxespad=0.)
    cax = key.inset_axes([.12, .26, .76, .11])
    cb = plt.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
    ticks = np.linspace(norm.vmin, norm.vmax, 3)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f'{v:.2f}' for v in ticks])
    cb.ax.tick_params(labelsize=5.7, pad=.5, length=1.5)
    cb.outline.set_linewidth(.5)
    key.text(.5, -.05, 'Mean Cu (wt.%, known origins)', ha='center', va='top', fontsize=5.9, transform=key.transAxes)


def fig4_draw_swapped_scatter(ax, key, plot_df, recovery_countries=None, import_countries=None):
    # Keep signed import changes; then restrict to the chosen display-country mode.
    scat = plot_df[np.isfinite(plot_df.import_increase_pct) & np.isfinite(plot_df.recovery_increase_pct)
                   & plot_df.trade_data_available.astype("boolean").fillna(False)].copy()
    if recovery_countries is not None and import_countries is not None:
        a, b = set(recovery_countries), set(import_countries)
        eligible = set(scat.country)
        if FIG4_SCATTER_COUNTRY_MODE == 'common':
            pool = a & b
        elif FIG4_SCATTER_COUNTRY_MODE == 'union':
            pool = a | b
        elif FIG4_SCATTER_COUNTRY_MODE == 'all_eligible':
            pool = eligible
        else:
            raise ValueError('Unknown FIG4_SCATTER_COUNTRY_MODE')
        scat = scat[scat['country'].isin(pool)].copy()
        print(f'[FIG4 SCATTER] {len(scat)} countries ({FIG4_SCATTER_COUNTRY_MODE}): ' + ', '.join(sorted(scat.country)), flush=True)
        print('[FIG4 SCATTER] Ineligible displayed countries: ' + ', '.join(sorted((a | b) - eligible)), flush=True)
    scat['x'] = compress_above_threshold(scat.recovery_increase_pct)
    scat['y'] = compress_above_threshold(scat.import_increase_pct)
    for flag, marker, face, edge in [(False, 'o', 'white', '#355f8c'), (True, 'D', FIG4_CAP_MARKER_FACE, FIG4_CAP_MARKER_EDGE)]:
        s = scat[scat.hits_recovery_cap.eq(flag)]
        ax.scatter(s.x, s.y, s=25, marker=marker, facecolors=face, edgecolors=edge, linewidth=.9, zorder=4)
    threshold = float(compress_above_threshold([AXIS_BREAK_THRESHOLD_PCT])[0])
    ax.axvline(threshold, color='#888', ls=':', lw=.7, zorder=2)
    ax.axhline(threshold, color='#888', ls=':', lw=.7, zorder=2)
    ax.axhline(0, color='#777', lw=.65, alpha=.65, zorder=2)
    apply_axis_style(ax, xlabel='Recovery increase (%)', ylabel='Gross import change (%)', grid_axis='both', tick_pad=1.3)
    ax.set_axisbelow(True)
    ax.yaxis.labelpad = 1.

    def setup_axis(raw, axis):
        low = min(-5., float(raw.min()) * 1.12 - 4.) if len(raw) else -5.
        highraw = max(145., float(raw.max())) if len(raw) else 145.
        high = float(compress_above_threshold([highraw])[0])
        high += .10 * (high - low)
        candidates = [0, 100, 50, -50, 20, -20, 500, 200, 1000, 2000, 5000, -100]
        chosen = []
        positions = []
        raw_max = float(raw.max()) if len(raw) else 100.
        max_tick = max(100., raw_max * 1.08, 500. if raw_max > 300 else 0.)
        min_gap = (high - low) * (.13 if axis == 'x' else .09)
        for tick in candidates:
            pos = float(compress_above_threshold([tick])[0])
            if low <= pos <= high and tick <= max_tick and all(abs(pos - u) >= min_gap for u in positions):
                chosen.append(tick)
                positions.append(pos)
        chosen.sort()
        ticks = compress_above_threshold(chosen)
        if axis == 'x':
            ax.set_xlim(low, high)
            ax.set_xticks(ticks, [str(t) for t in chosen])
        else:
            ax.set_ylim(low, high)
            ax.set_yticks(ticks, [str(t) for t in chosen])
        add_axis_break_marker(ax, axis, threshold)

    setup_axis(scat.recovery_increase_pct, 'x')
    setup_axis(scat.import_increase_pct, 'y')
    ax.tick_params(labelsize=6.2)

    # Shade the three "outside-threshold" regions: top-left, top-right, bottom-right.
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    shade_kw = dict(facecolor='#d9d9d9', edgecolor='none', alpha=.22, zorder=0)
    ax.add_patch(matplotlib.patches.Rectangle((x0, threshold), max(threshold - x0, 0), max(y1 - threshold, 0), **shade_kw))
    ax.add_patch(matplotlib.patches.Rectangle((threshold, threshold), max(x1 - threshold, 0), max(y1 - threshold, 0), **shade_kw))
    ax.add_patch(matplotlib.patches.Rectangle((threshold, y0), max(x1 - threshold, 0), max(threshold - y0, 0), **shade_kw))

    # Label all displayed countries; tweak Italy/Spain defaults to avoid crossing leader lines.
    default = (7, 7)
    specs = {'Türkiye': (-5, 8), 'Austria': (-5, 8), 'Italy': (9, -9), 'Spain': (-9, 9),
             'South Korea': (7, -9), 'Germany': (7, 13), 'Mexico': (-7, 8), 'Sweden': (7, -7)}
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    bbox = ax.get_window_extent(renderer)
    occupied = []
    points = ax.transData.transform(np.c_[scat.x, scat.y]) if len(scat) else np.empty((0, 2))
    from matplotlib.transforms import Bbox
    # Reserve Spain and Italy first. Italy lies below Spain in the current data;
    # constrain their leaders to opposite vertical half-planes, so they cannot cross.
    pair = scat[scat.country.isin(['Spain','Italy'])].sort_values('y', ascending=False)
    vertical_side = dict(zip(pair.country, [1,-1])) if len(pair)==2 else {}
    label_order = pd.concat([pair, scat[~scat.country.isin(pair.country)]])
    for row in label_order.itertuples():
        preferred = specs.get(row.country, default)
        offsets = [preferred, (7, 7), (-7, 7), (7, -7), (-7, -7), (12, 0), (-12, 0), (0, 13), (0, -13),
                   (15, 13), (-15, 13), (15, -13), (-15, -13), (0, 24), (0, -24)]
        if row.country in vertical_side:
            offsets = [(dx,dy) for dx,dy in offsets if dy*vertical_side[row.country]>0]
        best = None
        for dx, dy in offsets:
            an = ax.annotate(fig4_country_label(row.country), (row.x, row.y), xytext=(dx, dy), textcoords='offset points', fontsize=5.7,
                             ha='left' if dx > 0 else ('right' if dx < 0 else 'center'),
                             va='bottom' if dy > 0 else ('top' if dy < 0 else 'center'),
                             annotation_clip=False, zorder=8)
            bb = an.get_window_extent(renderer).expanded(1.12, 1.25)
            an.remove()
            overflow = max(bbox.x0 - bb.x0, 0) + max(bb.x1 - bbox.x1, 0) + max(bbox.y0 - bb.y0, 0) + max(bb.y1 - bbox.y1, 0)
            overlap = sum(1 for ob in occupied if bb.overlaps(ob))
            hits = sum(bb.overlaps(Bbox.from_bounds(px - 4, py - 4, 8, 8)) for px, py in points)
            score = 100 * overlap + 30 * hits + 10 * overflow + .015 * (abs(dx) + abs(dy)) + (0 if (dx, dy) == preferred else .1)
            if best is None or score < best[0]:
                best = (score, dx, dy, bb)
        _, dx, dy, bb = best
        occupied.append(bb)
        ax.annotate(fig4_country_label(row.country), (row.x, row.y), xytext=(dx, dy), textcoords='offset points', fontsize=5.7,
                    ha='left' if dx > 0 else ('right' if dx < 0 else 'center'),
                    va='bottom' if dy > 0 else ('top' if dy < 0 else 'center'),
                    annotation_clip=False, zorder=8,
                    arrowprops=dict(arrowstyle='-', color='#777', lw=.35, shrinkA=1, shrinkB=3))
    key.axis('off')
    key.legend([Line2D([0], [0], marker='D', color='w', markerfacecolor=FIG4_CAP_MARKER_FACE, markeredgecolor=FIG4_CAP_MARKER_EDGE, markersize=4.6)],
               ['Required rate > 1'], frameon=False, loc='upper left', fontsize=6, borderaxespad=0.)


# V168: physical clearances at final publication size, in typographic points.
FIG4_TOP_GAP_PT = 5.0
FIG4_TOP_OUTER_PT = 5.0
FIG4_KEY_GAP_PT = 3.5


def fig4_fit_top_layout(fig, axes, keys, order):
    """Allocate widths after measuring axis labels and tick labels in the renderer.

    This prevents the rotated y-axis titles from occupying the preceding panel.
    Recalculate with the new widths so long tick labels remain accounted for.
    """
    scale = fig.dpi / 72.0
    W = fig.bbox.width
    gap = FIG4_TOP_GAP_PT * scale
    outer = FIG4_TOP_OUTER_PT * scale
    weights = np.array([axes[n].get_position().width for n in order], float)
    weights /= weights.sum()
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        left, right = [], []
        for name in order:
            ax = axes[name]
            frame = ax.get_window_extent(renderer)
            # Include only axis decorations, not provisional point annotations.
            boxes = [ax.xaxis.get_tightbbox(renderer), ax.yaxis.get_tightbbox(renderer)]
            boxes = [b for b in boxes if b is not None]
            left.append(max([0.] + [frame.x0-b.x0 for b in boxes]))
            right.append(max([0.] + [b.x1-frame.x1 for b in boxes]))
        start = max(.085*W, outer+left[0])
        end = W - max(.018*W, outer+right[-1])
        gaps = [right[i]+left[i+1]+gap for i in range(len(order)-1)]
        available = end-start-sum(gaps)
        if available <= 0:
            raise RuntimeError('Fig4 top-row decorations exceed canvas width')
        x = start
        for i, name in enumerate(order):
            ax, key = axes[name], keys[name]
            p = ax.get_position(); k = key.get_position()
            w = available*weights[i]
            ax.set_position([x/W,p.y0,w/W,p.height])
            key.set_position([x/W,k.y0,w/W,k.height])
            x += w+(gaps[i] if i<len(gaps) else 0.)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    H = fig.bbox.height
    for name in order:
        ax, key = axes[name], keys[name]
        k = key.get_position()
        boxes = [ax.xaxis.get_tightbbox(renderer), ax.get_window_extent(renderer)]
        bottom = min(b.y0 for b in boxes if b is not None)
        key_top = (bottom - FIG4_KEY_GAP_PT*scale)/H
        key.set_position([k.x0,key_top-k.height,k.width,k.height])


def fig4_check_top_layout(fig, axes, keys, order):
    """Fail rather than silently save overlapping top-panel axis decorations."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for a,b in zip(order,order[1:]):
        aa,bb=axes[a],axes[b]
        right= max(aa.get_window_extent(renderer).x1, aa.xaxis.get_tightbbox(renderer).x1)
        left= min(bb.get_window_extent(renderer).x0, bb.yaxis.get_tightbbox(renderer).x0, bb.xaxis.get_tightbbox(renderer).x0)
        clearance=(left-right)*72/fig.dpi
        print(f'[FIG4 LAYOUT QA] {a} -> {b}: {clearance:.2f} pt clear',flush=True)
        if clearance < 1.0:
            raise RuntimeError(f'Fig4 overlapping axis decorations: {a} / {b}')
    for name in order:
        ax,key=axes[name],keys[name]
        legend=key.get_legend()
        if legend is None: continue
        bottom=ax.xaxis.get_tightbbox(renderer).y0
        top=legend.get_window_extent(renderer).y1
        if top > bottom:
            raise RuntimeError(f'Fig4 legend overlaps x-axis labels: {name}')


def fig4_render_vertical_variants(outdir, top, plot_df, imports, baseline_label, balance_summary, flows, pos_dic, cu_df, styles=None):
    """Compare sequential and centered scatter layouts without changing data."""
    styles = list(FIG4_IMPORT_STYLES if styles is None else styles)
    norm = fig4_shared_cu_norm(cu_df)
    cmap = FIG4_CU_CMAP
    # x origins and widths in figure coordinates. In both variants the imports
    # panel is wider than recovery; the scatter has the same width and height.
    layouts={
        'sequential': {'recovery':(.090,.190),'imports':(.365,.285),'scatter':(.750,.228)},
        'centered':   {'recovery':(.090,.190),'scatter':(.380,.228),'imports':(.690,.285)},
    }
    for style in styles:
        base_height = 5.65
        extra_height = .36 if FIG4_COUNTRY_LABEL_MODE == 'names' else 0.
        height = base_height + extra_height
        fig=plt.figure(figsize=(JOURNAL_TWO_COL_IN,height))
        scale_y = base_height / height
        shift_y = extra_height / height
        loc=layouts[style]
        axes={name:fig.add_axes([x,.655*scale_y+shift_y,w,.30*scale_y]) for name,(x,w) in loc.items()}
        keys={name:fig.add_axes([x,.525*scale_y+shift_y,w,.080*scale_y]) for name,(x,w) in loc.items()}
        axa,axb,axc=[axes[k] for k in ('recovery','imports','scatter')]
        ka,kb,kc=[keys[k] for k in ('recovery','imports','scatter')]
        axm=fig.add_axes([.035,.065*scale_y,.940,.415*scale_y]); km=fig.add_axes([.035,.018*scale_y,.940,.036*scale_y]); km.axis('off')
        order=sorted(loc,key=lambda name:loc[name][0])
        panel_label(axm,'d',x=.015,y=1.015)
        yy=np.arange(len(top)); current=top.current_recovery_rate.to_numpy(float); required=top.required_recovery_rate_capped.to_numpy(float)
        axa.barh(yy,current,color=COL['current'],edgecolor='white',height=.70)
        axa.barh(yy,np.maximum(required-current,0),left=current,color=COL['required'],edgecolor='white',height=.70)
        axa.set_yticks(yy,[fig4_country_label(c) for c in top.country])
        apply_axis_style(axa,xlabel='Effective recovery rate',grid_axis='x',tick_pad=1.3)
        axa.set_xlim(0,1.10); axa.set_xticks([0,.25,.5,.75,1],['0','0.25','0.5','0.75','1'])
        axa.tick_params(axis='y',length=0,labelsize=6.3,pad=1.5); axa.tick_params(axis='x',labelsize=6.2)
        axa.set_axisbelow(True)
        ka.axis('off'); ka.legend([Patch(facecolor=COL['current']),Patch(facecolor=COL['required'])],['Current rate','Additional required'],frameon=False,loc='upper left',fontsize=6,handlelength=1.0,borderaxespad=0.)
        fig4_draw_import_variant(axb,kb,imports,style,baseline_label,norm,cmap)
        fig4_draw_swapped_scatter(axc, kc, plot_df, recovery_countries=top.country.tolist(), import_countries=imports.country.tolist())
        fig4_fit_top_layout(fig,axes,keys,order)
        # Reposition point labels using the final scatter frame (not the provisional one).
        axc.clear(); kc.clear()
        fig4_draw_swapped_scatter(axc, kc, plot_df, recovery_countries=top.country.tolist(), import_countries=imports.country.tolist())
        for name,letter in zip(order,'abc'):
            panel_label(axes[name],letter,x=-.015,y=1.085)
        fig4_check_top_layout(fig,axes,keys,order)
        map_handles=plot_fig4_trade_map_on_ax(axm,balance_summary,flows,pos_dic,cu_df)
        # Treat the categorical legend and flow Cu colorbar as one centered group.
        # Measure the legend rather than hard-coding a remote colorbar position.
        map_legend = km.legend(handles=map_handles, loc='center left',
                               bbox_to_anchor=(0, .52), frameon=False, ncol=4,
                               fontsize=FIG4_MAP_LEGEND_FS, handlelength=1.15,
                               columnspacing=.7, handletextpad=.3, borderaxespad=0.)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        key_width_px = km.get_window_extent(renderer).width
        legend_width = map_legend.get_window_extent(renderer).width / key_width_px
        gap = (8.0 * fig.dpi / 72.0) / key_width_px
        bar_width = .22
        group_width = legend_width + gap + bar_width
        if group_width > .99:
            bar_width = max(.13, .99 - legend_width - gap)
            group_width = legend_width + gap + bar_width
        group_left = max(0., .5 * (1. - group_width))
        map_legend.set_bbox_to_anchor((group_left, .52), transform=km.transAxes)
        bar_left = group_left + legend_width + gap
        cax_map = km.inset_axes([bar_left, .43, bar_width, .18])
        cb_map = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                              cax=cax_map, orientation='horizontal')
        ticks = np.linspace(norm.vmin, norm.vmax, 3)
        cb_map.set_ticks(ticks)
        cb_map.set_ticklabels([f'{v:.2f}' for v in ticks])
        cb_map.ax.tick_params(labelsize=5.7, pad=.5, length=1.5)
        cb_map.outline.set_linewidth(.5)
        km.text(bar_left + .5 * bar_width, .75, 'Estimated Cu in flows (wt.%)',
                ha='center', va='bottom', fontsize=5.9, transform=km.transAxes)
        stem='Fig4_integrated_trade_cu_and_recovery_strategies' if style==styles[0] else 'Fig4_'+style
        save_figure(fig,outdir/stem)
        print('[FIG4] Saved '+style+' layout.',flush=True)


def create_fig2_for_explicit_countries_exact_s4_style(
        data: dict[str, pd.DataFrame], outdir: Path, countries: list[str], outstem: str):
    """Draw grouped validated-country pages while preserving the S4 visual language.

    The fit panels remain identical to the original S4 style.  The kernel panels
    also keep the same visual grammar, except that prompt-only countries are
    rendered as information panels because no delayed-release kernel exists for
    them.  Pages now accept up to five countries so the 20 non-representative
    validated systems fit into four compact supplement figures.
    """
    raw = data['01_country_year_raw_drivers.csv']
    future = data['22_future_scrap_generation_and_gap_2025_2035.csv']
    annual = data['41_rolling_origin_validation_annual.csv']
    curves = data['19_final_effective_release_curves.csv']
    refit = data['17_final_full_history_scrap_refit.csv']
    by_country = data['43_rolling_origin_validation_by_country.csv']

    countries = list(countries)
    if not countries:
        return
    if len(countries) > 5:
        raise ValueError('Each grouped supplementary page accepts at most five countries.')

    # Preserve the physical panel height, row gaps, and outer margins of the
    # original five-country layout, but remove unused rows on shorter pages.
    nrows_layout = len(countries)
    width, full_height = FIGSIZE['supp_more5']
    row_hspace = 0.34
    top_margin = (1.0 - 0.982) * full_height
    bottom_margin = 0.086 * full_height
    panel_height = (full_height - top_margin - bottom_margin) / (5 + 4 * row_hspace)
    if nrows_layout < 5:
        top_margin += 0.10  # ensure panel letters have breathing room
        bottom_margin += 0.08  # keep xlabel separate from the legend
    height = (top_margin + bottom_margin
              + panel_height * (nrows_layout + (nrows_layout - 1) * row_hspace))
    fig = plt.figure(figsize=(width, height))
    gs = GridSpec(nrows_layout, 2, figure=fig, width_ratios=[1.85, 1.0], hspace=row_hspace, wspace=0.22)

    fit_handles = None
    fit_labels = None
    letters = list('ABCDEFGHIJ')
    fit_source = data['19a_historical_scrap_fit_series_1990_2024.csv']

    for i in range(nrows_layout):
        ax_fit = fig.add_subplot(gs[i, 0])
        ax_kernel = fig.add_subplot(gs[i, 1])
        country = countries[i]
        panel_label(ax_fit, letters[2 * i], x=0, y=1.125)
        panel_label(ax_kernel, letters[2 * i + 1], x=0, y=1.125)

        fit_df, fut_c, valid_row, refit_row = build_country_panel_data(
            raw, future, annual, curves, refit, by_country, country, start_year=1990, fit_series=fit_source
        )
        plot_country_fit(ax_fit, fit_df, fut_c, country, valid_row, refit_row)
        # Slightly tuck the in-panel error box inward on the grouped pages so it
        # cannot spill outside narrower panels such as Mexico on S7.
        if ax_fit.texts:
            stats_txt = ax_fit.texts[-1]
            stats_txt.set_position((0.024, 0.952))
            stats_txt.set_fontsize(max(FS_ANNOT - 0.2, 5.6))
            stats_txt.set_clip_on(True)
        if i == len(countries) - 1:
            ax_fit.set_xlabel('Year', fontsize=FS_AXIS_LABEL, labelpad=2.0)
            ax_fit.xaxis.set_label_coords(0.5, -0.22 if nrows_layout < 5 else -0.128)
        else:
            ax_fit.set_xlabel('')
        fit_handles, fit_labels = ax_fit.get_legend_handles_labels()

        draw_country_kernel_panel(ax_kernel, curves, refit_row, country, show_xlabel=(i == len(countries) - 1))
        if i == len(countries) - 1 and ax_kernel.get_xlabel():
            ax_kernel.xaxis.labelpad = 2.0
            ax_kernel.xaxis.set_label_coords(0.5, -0.22 if nrows_layout < 5 else -0.128)

    if fit_handles and fit_labels:
        fig.legend(fit_handles, fit_labels, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.39, 0.005 * full_height / height),
                   fontsize=FS_LEGEND, columnspacing=0.75, handletextpad=0.32, labelspacing=0.20)

    fig.subplots_adjust(left=0.082, right=0.988,
                        top=1.0 - top_margin / height, bottom=bottom_margin / height)
    save_figure(fig, outdir / outstem)


# =============================================================================
# SUPPLEMENTARY SOURCE-DATA FIGURES
# =============================================================================
GEM_YEAR_START = 2000
GEM_YEAR_END = 2050
GEM_INCLUDE_CURRENTLY_MOTHBALLED_WITH_UNKNOWN_IDLE = False
GEM_EXCLUDE_UNKNOWN_START_PIPELINE = True
GEM_OPERATING_UNKNOWN_START_AS_BASELINE = True
GEM_SHEET_ROUTE = {
    'Electric arc furnaces': 'EAF',
    'Basic oxygen furnaces': 'BOF',
    'Induction furnaces': 'IF',
    'Open hearth furnaces': 'OHF',
}
GEM_YEAR_RE = re.compile(r'(?<!\d)((?:18|19|20|21)\d{2})(?!\d)')


def _gem_parse_year(value) -> int | None:
    """Match the GEM extraction script's year parsing for raw workbook cells."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return int(value.year)
    year_attr = getattr(value, 'year', None)
    if isinstance(year_attr, (int, np.integer)):
        return int(year_attr)
    if isinstance(value, (int, float, np.integer, np.floating)):
        x = float(value)
        if not np.isfinite(x):
            return None
        if 1800 <= x <= 2200:
            return int(round(x))
        if 20_000 <= x <= 100_000:
            try:
                return int((pd.Timestamp('1899-12-30') + pd.to_timedelta(x, unit='D')).year)
            except Exception:
                return None
    s = str(value).strip()
    if not s or s.lower() in {'unknown', 'nan', 'none', 'n/a', 'na', '-'}:
        return None
    m = GEM_YEAR_RE.search(s)
    return int(m.group(1)) if m else None


def _gem_parse_capacity(value) -> float:
    """Parse raw GEM Current capacity values, preserving the workbook unit (ttpa)."""
    if value is None or pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip().replace(',', '')
    if s.lower() in {'', 'unknown', 'nan', 'none', 'n/a', 'na', '-'}:
        return np.nan
    m = re.search(r'[-+]?\d*\.?\d+', s)
    return float(m.group()) if m else np.nan


def _gem_normalize_status(value) -> str:
    return re.sub(r'\s+', ' ', str(value).strip().lower())


def resolve_gem_unit_workbook() -> Path:
    """Locate the GEM *Steel unit data* workbook exactly as in the supplied source script.

    The supplied extractor uses ``find_single_file(folder, patterns, ...)`` with
    ``folder.glob(...)`` and ONLY the two Steel_unit_data filename patterns below.
    This publication script lives elsewhere, so the only adaptation here is to
    locate the actual ``raw_data/steel/gem-download`` directory first.  Once that
    directory is found, workbook selection follows the supplied script literally:
    no recursive search, no Plant-level fallback, no Iron-unit fallback, and no
    newest-file heuristic.
    """
    script_dir = Path(__file__).resolve().parent

    # Locate the real source directory relative to this script.  The user's
    # project uses the hyphenated folder name ``gem-download``.  Keep the old
    # underscore spelling only as a compatibility fallback.
    candidate_dirs: list[Path] = []
    bases = [script_dir, *list(script_dir.parents)[:6]]
    for base in bases:
        candidate_dirs.append(base / 'raw_data' / 'steel' / 'gem-download')
        candidate_dirs.append(base / 'raw_data' / 'steel' / 'gem_download')

    # De-duplicate while preserving search order.
    seen: set[str] = set()
    ordered_dirs: list[Path] = []
    for p in candidate_dirs:
        key = str(p).casefold()
        if key not in seen:
            seen.add(key)
            ordered_dirs.append(p)

    gem_dir = next((p for p in ordered_dirs if p.is_dir()), None)
    if gem_dir is None:
        tried = '\n'.join(f'  - {p}' for p in ordered_dirs)
        raise FileNotFoundError(
            'Could not find raw_data/steel/gem-download relative to this script.\n'
            f'Script directory: {script_dir}\n'
            'Directories tried:\n' + tried
        )

    # EXACTLY the patterns used by the user's original GEM comparison script.
    patterns = [
        'Steel_unit_data_Global_Iron_and_Steel_Tracker*.xlsx',
        '*Steel_unit_data*Global*Iron*Steel*Tracker*.xlsx',
    ]

    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(gem_dir.glob(pattern))

    matches = sorted(set(
        p.resolve() for p in matches
        if p.is_file() and not p.name.startswith('~$')
    ))

    if not matches:
        found = sorted(
            p.resolve() for p in gem_dir.glob('*.xlsx')
            if p.is_file() and not p.name.startswith('~$')
        )
        found_text = '\n'.join(f'  - {p.name}' for p in found) if found else '  (no .xlsx files found)'
        raise FileNotFoundError(
            f'Could not find GEM Steel unit data workbook in {gem_dir}.\n'
            f'Patterns tried: {patterns}\n'
            'XLSX files present in that folder:\n' + found_text
        )

    # Same behavior as the original find_single_file(): sorted first match.
    chosen = matches[0]
    if len(matches) > 1:
        print(f'[GEM S1] warning: multiple Steel_unit_data workbooks found. Using: {chosen}')
        for extra in matches[1:]:
            print(f'[GEM S1] ignored: {extra}')
    else:
        print(f'[GEM S1] source directory: {gem_dir}')
        print(f'[GEM S1] raw workbook: {chosen}')

    return chosen


def _gem_unit_interval(row: pd.Series) -> tuple[int, int] | None:
    """Reproduce the supplied GEM script's active interval [start, end)."""
    country = str(row.get('Country/area', '')).strip()
    status = _gem_normalize_status(row.get('Unit status', ''))
    capacity = _gem_parse_capacity(row.get('Current capacity (ttpa)'))
    if not country or country.lower() in {'unknown', 'nan'}:
        return None
    if not np.isfinite(capacity) or capacity <= 0 or status == 'cancelled':
        return None

    start_raw = _gem_parse_year(row.get('Start date'))
    retired_raw = _gem_parse_year(row.get('Retired date'))
    idled_raw = _gem_parse_year(row.get('Idled date'))

    operating_like = status in {'operating', 'operating pre-retirement'}
    pipeline_like = status in {'announced', 'construction'}
    retired_like = status == 'retired'
    mothballed_like = status in {'mothballed', 'mothballed pre-retirement'}

    if start_raw is not None:
        start_year = start_raw
    elif operating_like and GEM_OPERATING_UNKNOWN_START_AS_BASELINE:
        start_year = GEM_YEAR_START
    elif retired_like and retired_raw is not None:
        start_year = GEM_YEAR_START
    elif mothballed_like and idled_raw is not None:
        start_year = GEM_YEAR_START
    elif pipeline_like:
        # Exact behavior of the supplied extractor: unknown-start pipeline units
        # are not assigned using announcement/construction dates.
        if GEM_EXCLUDE_UNKNOWN_START_PIPELINE:
            return None
        construction_raw = _gem_parse_year(row.get('Construction date'))
        announced_raw = _gem_parse_year(row.get('Announced date'))
        fallback = construction_raw or announced_raw
        if fallback is None:
            return None
        start_year = fallback
    else:
        return None

    possible_end: list[int] = []
    if retired_raw is not None:
        possible_end.append(retired_raw)
    if mothballed_like and idled_raw is not None:
        possible_end.append(idled_raw)

    if possible_end:
        end_year = min(possible_end)
    elif retired_like:
        return None
    elif mothballed_like and not GEM_INCLUDE_CURRENTLY_MOTHBALLED_WITH_UNKNOWN_IDLE:
        return None
    else:
        end_year = GEM_YEAR_END + 1

    if end_year <= start_year:
        return None
    if end_year <= GEM_YEAR_START or start_year > GEM_YEAR_END:
        return None
    return max(start_year, GEM_YEAR_START), min(end_year, GEM_YEAR_END + 1)


def load_gem_annual_events_by_year(xlsx_path: Path) -> pd.DataFrame:
    """Build annual GEM additions/removals by route from the raw steel-unit workbook.

    This follows the original comparison script's event convention:
      - add in the effective start year only when the start is genuinely observed
        inside the panel, not when operating units are backfilled to the 2000 baseline;
      - remove in the effective end year when the end comes from an actual retired or
        idled date.
    """
    rows: list[dict] = []
    years = np.arange(GEM_YEAR_START, GEM_YEAR_END + 1, dtype=int)

    for sheet_name, route in GEM_SHEET_ROUTE.items():
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name, engine='openpyxl')
        for _, row in df.iterrows():
            status = _gem_normalize_status(row.get('Unit status', ''))
            capacity = _gem_parse_capacity(row.get('Current capacity (ttpa)'))
            interval = _gem_unit_interval(row)
            if interval is None or not np.isfinite(capacity) or capacity <= 0:
                continue

            start_raw = _gem_parse_year(row.get('Start date'))
            retired_raw = _gem_parse_year(row.get('Retired date'))
            idled_raw = _gem_parse_year(row.get('Idled date'))

            operating_like = status in {'operating', 'operating pre-retirement'}
            pipeline_like = status in {'announced', 'construction'}
            retired_like = status == 'retired'
            mothballed_like = status in {'mothballed', 'mothballed pre-retirement'}

            start_year, end_year = interval

            start_source = None
            if start_raw is not None:
                start_source = 'start_date'
            elif pipeline_like and not GEM_EXCLUDE_UNKNOWN_START_PIPELINE:
                # Unused under current settings, but kept for exact logical parity.
                construction_raw = _gem_parse_year(row.get('Construction date'))
                announced_raw = _gem_parse_year(row.get('Announced date'))
                fallback = construction_raw or announced_raw
                if fallback is not None:
                    start_source = 'fallback_construction_or_announcement'
            elif operating_like and GEM_OPERATING_UNKNOWN_START_AS_BASELINE:
                start_source = 'baseline_2000'
            elif retired_like and retired_raw is not None:
                start_source = 'baseline_2000'
            elif mothballed_like and idled_raw is not None:
                start_source = 'baseline_2000'

            end_source = None
            if retired_raw is not None:
                end_source = 'retired_date'
            elif mothballed_like and idled_raw is not None:
                end_source = 'idled_date'

            event_start = start_raw if start_source == 'start_date' else (fallback if start_source == 'fallback_construction_or_announcement' else None)
            if event_start is not None:
                if GEM_YEAR_START <= event_start <= GEM_YEAR_END:
                    rows.append({
                        'Year': int(event_start),
                        'route': route,
                        'event': 'added',
                        'capacity_ttpa': float(capacity),
                        'unit_count': 1,
                    })

            if end_source in {'retired_date', 'idled_date'}:
                if GEM_YEAR_START <= end_year <= GEM_YEAR_END:
                    rows.append({
                        'Year': int(end_year),
                        'route': route,
                        'event': 'removed',
                        'capacity_ttpa': float(capacity),
                        'unit_count': 1,
                    })

    events = pd.DataFrame(rows)
    if events.empty:
        return pd.DataFrame({
            'Year': np.repeat(years, 8),
            'route': np.tile(np.repeat(['EAF', 'BOF', 'IF', 'OHF'], 2), len(years)),
            'event': np.tile(['added', 'removed'], len(years) * 4),
            'capacity_ttpa': 0.0,
            'unit_count': 0.0,
        })

    summary = (
        events.groupby(['Year', 'route', 'event'], as_index=False)
        .agg(capacity_ttpa=('capacity_ttpa', 'sum'), unit_count=('unit_count', 'sum'))
        .sort_values(['Year', 'route', 'event'])
    )

    full_index = pd.MultiIndex.from_product(
        [years, ['EAF', 'BOF', 'IF', 'OHF'], ['added', 'removed']],
        names=['Year', 'route', 'event'],
    )
    summary = (
        summary.set_index(['Year', 'route', 'event'])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    return summary


def load_gem_global_capacity_by_year(xlsx_path: Path) -> pd.DataFrame:
    """Build 2000–2050 global route capacity directly from raw GEM unit sheets."""
    years = np.arange(GEM_YEAR_START, GEM_YEAR_END + 1, dtype=int)
    route_arrays = {route: np.zeros(len(years), dtype=float) for route in GEM_SHEET_ROUTE.values()}
    included_units = 0

    required = {
        'GEM plant ID', 'GEM unit ID', 'Unit name', 'Country/area', 'Unit status',
        'Start date', 'Idled date', 'Retired date', 'Current capacity (ttpa)',
    }
    for sheet_name, route in GEM_SHEET_ROUTE.items():
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name, engine='openpyxl')
        missing = sorted(required - set(df.columns))
        if missing:
            raise KeyError(f'{sheet_name}: missing required columns: {missing}')
        for _, row in df.iterrows():
            interval = _gem_unit_interval(row)
            if interval is None:
                continue
            capacity = _gem_parse_capacity(row.get('Current capacity (ttpa)'))
            start_year, end_year = interval
            active = (years >= start_year) & (years < end_year)
            route_arrays[route][active] += capacity
            included_units += 1

    out = pd.DataFrame({'Year': years})
    for route, arr in route_arrays.items():
        out[route] = arr
    # Match the supplied comparison script's Worldsteel-aligned groupings.
    out['Electric furnace (EAF + IF)'] = out['EAF'] + out['IF']
    out['BOF/Other (BOF + OHF)'] = out['BOF'] + out['OHF']
    print(f'[GEM S1] raw workbook: {xlsx_path.name}; included unit intervals: {included_units}; panel years: {GEM_YEAR_START}-{GEM_YEAR_END}')
    return out


def create_supp_gem_capacity_by_route(outdir: Path, gem_workbook: Path | None = None):
    """Create a two-panel supplementary figure combining annual capacity changes and route capacity."""
    xlsx_path = gem_workbook if gem_workbook is not None else resolve_gem_unit_workbook()
    if not xlsx_path.is_file():
        raise FileNotFoundError(xlsx_path)
    annual = load_gem_annual_events_by_year(xlsx_path)
    g = load_gem_global_capacity_by_year(xlsx_path)
    annual.to_csv(outdir/'FigS1_annual_events_QA.csv',index=False)
    g.to_csv(outdir/'FigS1_active_capacity_QA.csv',index=False)

    years = np.arange(GEM_YEAR_START, GEM_YEAR_END + 1)
    x_max = 2036
    mask = years <= x_max
    years_plot = years[mask]
    g_plot = g[g['Year'] <= x_max].copy()

    routes = ['EAF', 'BOF', 'IF', 'OHF']
    route_colors = {
        'EAF': COL['validated'],
        'BOF': COL['shortage'],
        'IF': COL['expanded'],
        'OHF': '#7A7A7A',
    }
    route_labels = {
        'EAF': 'EAF',
        'BOF': 'BOF',
        'IF': 'IF',
        'OHF': 'OHF',
    }

    cap_added, cap_removed = {}, {}
    for route in routes:
        added = annual[(annual['route'] == route) & (annual['event'] == 'added')].set_index('Year')
        removed = annual[(annual['route'] == route) & (annual['event'] == 'removed')].set_index('Year')
        cap_added[route] = (added['capacity_ttpa'].reindex(years, fill_value=0).to_numpy() / 1000.0)[mask]
        cap_removed[route] = -(removed['capacity_ttpa'].reindex(years, fill_value=0).to_numpy() / 1000.0)[mask]

    fig = plt.figure(figsize=(JOURNAL_TWO_COL_IN, 5.55))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.0], hspace=0.23)
    axA = fig.add_subplot(outer[0])
    axB = fig.add_subplot(outer[1])

    pos = np.zeros(len(years_plot))
    neg = np.zeros(len(years_plot))
    for route in routes:
        axA.bar(years_plot, cap_added[route], bottom=pos, width=0.82,
                color=route_colors[route], label=f'{route_labels[route]} added')
        pos += cap_added[route]
        axA.bar(years_plot, cap_removed[route], bottom=neg, width=0.82,
                color=route_colors[route], alpha=0.62, hatch='//',
                label=f'{route_labels[route]} removed')
        neg += cap_removed[route]
    axA.axhline(0, color='0.45', linewidth=0.65, zorder=1)
    axA.axvspan(2027, x_max + 0.5, alpha=0.07, color='0.5', zorder=0)
    apply_axis_style(axA, xlabel='Year', ylabel='Annual capacity change (Mtpa)', grid_axis='y', tick_pad=1.7)
    axA.set_xlim(GEM_YEAR_START - 0.5, x_max + 0.6)
    axA.set_xticks(np.arange(2000, 2036, 5))
    axA.legend(frameon=False, ncol=4, loc='upper left', bbox_to_anchor=(0.10, 1.01), fontsize=FS_LEGEND,
               handlelength=1.5, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.2)

    axB.plot(g_plot['Year'], kt_to_mt(g_plot['Electric furnace (EAF + IF)']),
             color=COL['validated'], linewidth=1.75, label='Electric furnace (EAF + IF)')
    axB.plot(g_plot['Year'], kt_to_mt(g_plot['BOF']),
             color=COL['shortage'], linewidth=1.55, label='BOF')
    axB.plot(g_plot['Year'], kt_to_mt(g_plot['IF']),
             color=COL['expanded'], linewidth=1.35, linestyle='--', label='Induction furnace (IF)')
    axB.plot(g_plot['Year'], kt_to_mt(g_plot['OHF']),
             color='#7A7A7A', linewidth=1.25, linestyle='-.', label='Open hearth furnace (OHF)')
    axB.axvline(2026, color='#777777', linestyle=':', linewidth=0.9)
    apply_axis_style(axB, xlabel='Year', ylabel='Global nominal capacity (Mtpa)', grid_axis='both', tick_pad=1.8)
    axB.set_xlim(GEM_YEAR_START - 0.5, x_max + 0.6)
    axB.set_xticks(np.arange(2000, 2036, 5))
    axB.set_ylim(bottom=0, top=1700)
    axB.legend(frameon=False, loc='upper left', ncol=2, fontsize=FS_LEGEND,
               handlelength=2.0, columnspacing=0.9, handletextpad=0.4, labelspacing=0.25)

    panel_label(axA, 'A', x=0.0, y=1.06)
    panel_label(axB, 'B', x=0.0, y=1.06)

    fig.subplots_adjust(left=0.110, right=0.985, top=0.975, bottom=0.090)
    save_figure(fig, outdir / 'Supp_FigS1')


def create_supp_gap_vs_baci_native(data: dict[str, pd.DataFrame], outdir: Path):
    """Redraw the gap-vs-BACI validation directly from file 46; no raster reuse."""
    d = data['46_gap_vs_BACI_trade_validation_2020_2024.csv'].copy()
    # Use the canonical 20% conditional + E2E set. Cached row flags can be stale.
    valid = get_validation_country_set(data['43_rolling_origin_validation_by_country.csv'])
    z = d[d['country'].map(normalize_country).isin(valid)].copy()
    if z.empty:
        raise RuntimeError('Figure S3 has no records in the canonical retained-country domain.')

    z['predicted_gap_kt'] = pd.to_numeric(z['predicted_gap_kt'], errors='coerce')
    z['actual_net_import_kt'] = pd.to_numeric(z['actual_net_import_kt'], errors='coerce')
    z = z[np.isfinite(z['predicted_gap_kt']) & np.isfinite(z['actual_net_import_kt'])].copy()
    if z.empty:
        raise RuntimeError('No finite rows available in 46_gap_vs_BACI_trade_validation_2020_2024.csv.')

    pear = float(z['predicted_gap_kt'].corr(z['actual_net_import_kt'], method='pearson')) if len(z) > 1 else np.nan
    spear = float(z['predicted_gap_kt'].corr(z['actual_net_import_kt'], method='spearman')) if len(z) > 1 else np.nan
    sign = float(np.mean(np.sign(z['predicted_gap_kt'].to_numpy(float)) == np.sign(z['actual_net_import_kt'].to_numpy(float))))

    pd.DataFrame([{'n_observations':len(z),'n_countries':z.country.nunique(),'pearson_r':pear,'spearman_rho':spear,'sign_agreement_pct':100*sign}]).to_csv(outdir/'FigS3_statistics_QA.csv',index=False)
    x = z['predicted_gap_kt'].to_numpy(float) / 1000.0
    y = z['actual_net_import_kt'].to_numpy(float) / 1000.0
    lim = max(float(np.nanmax(np.abs(np.r_[x, y]))), 1.0)
    lim *= 1.06

    fig, ax = plt.subplots(figsize=(JOURNAL_TWO_COL_IN, 4.25))
    ax.scatter(x, y, s=18, alpha=0.62, color=COL['validated'],
               edgecolor='white', linewidth=0.30, zorder=3)
    ax.plot([-lim, lim], [-lim, lim], linestyle='--', linewidth=0.85,
            color='0.55', label='1:1 reference', zorder=2)
    ax.axhline(0, linewidth=0.60, color='0.5', zorder=1)
    ax.axvline(0, linewidth=0.60, color='0.5', zorder=1)
    apply_axis_style(ax,
                     xlabel='Predicted domestic scrap gap (Mt)\npositive = shortage',
                     ylabel='Observed BACI HS7204 net imports (Mt)',
                     grid_axis='both', tick_pad=1.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.text(0.02, 0.98,
            f'Pearson r={pear:.2f}; Spearman ρ={spear:.2f}; sign={100 * sign:.0f}%',
            transform=ax.transAxes, ha='left', va='top', fontsize=FS_ANNOT)
    ax.legend(frameon=False, loc='lower right', fontsize=FS_LEGEND,
              borderaxespad=0.25, handlelength=1.6)
    fig.subplots_adjust(left=0.102, right=0.985, top=0.968, bottom=0.155)
    save_figure(fig, outdir / 'Supp_FigS3_gap_vs_BACI_validation')




def create_change_scatter_diagnostic(data: dict[str, pd.DataFrame], outdir: Path, baseline_year: int = 2019, fold: str = '2020-2024'):
    """Create a year-by-year actual-vs-model change diagnostic.

    Each panel treats every country equally: x = observed change in scrap generation
    relative to the baseline year, y = model-predicted change from the same baseline.
    This is a better diagnostic for whether the model explains cross-country changes
    than a single pooled WAPE over aggregate production levels.
    """
    annual = data['41_rolling_origin_validation_annual.csv'].copy()
    raw = data['01_country_year_raw_drivers.csv'].copy()
    by_country = data['43_rolling_origin_validation_by_country.csv'].copy()

    annual['country'] = annual['country'].map(normalize_country)
    raw['country'] = raw['country'].map(normalize_country)
    validated = get_validation_country_set(by_country, preferred='validated_20pct')

    annual = annual[annual['fold'].astype(str).eq(fold)].copy()
    annual = annual[annual['country'].isin(validated)].copy()

    base = raw[pd.to_numeric(raw['year'], errors='coerce').eq(baseline_year)][['country', 'G']].copy()
    base = base.rename(columns={'G': 'baseline_G_kt'})
    base['baseline_G_kt'] = pd.to_numeric(base['baseline_G_kt'], errors='coerce')

    z = annual.merge(base, on='country', how='left')
    z['actual_G_kt'] = pd.to_numeric(z['actual_G_kt'], errors='coerce')
    z['end_to_end_G_forecast_kt'] = pd.to_numeric(z['end_to_end_G_forecast_kt'], errors='coerce')
    z = z[np.isfinite(z['baseline_G_kt']) & np.isfinite(z['actual_G_kt']) & np.isfinite(z['end_to_end_G_forecast_kt'])].copy()
    z['actual_change_kt'] = z['actual_G_kt'] - z['baseline_G_kt']
    z['model_change_kt'] = z['end_to_end_G_forecast_kt'] - z['baseline_G_kt']
    z['persistence_change_kt'] = 0.0

    rows = []
    for yr in sorted(pd.to_numeric(z['year'], errors='coerce').dropna().astype(int).unique()):
        d = z[pd.to_numeric(z['year'], errors='coerce').eq(yr)].copy()
        x = d['actual_change_kt'].to_numpy(float)
        y = d['model_change_kt'].to_numpy(float)
        if len(d) >= 2 and np.nanstd(x) > 0 and np.nanstd(y) > 0:
            pear = float(np.corrcoef(x, y)[0, 1])
            spear = float(pd.Series(x).corr(pd.Series(y), method='spearman'))
            slope, intercept = np.polyfit(x, y, 1)
        else:
            pear = spear = slope = intercept = np.nan
        mae_model = float(np.sum(np.abs(y - x)))
        mae_persist = float(np.sum(np.abs(x)))
        skill = np.nan if mae_persist <= 0 else 1.0 - mae_model / mae_persist
        sign = float(np.mean(np.sign(x) == np.sign(y))) if len(d) else np.nan
        rows.append({
            'year': yr,
            'n_countries': int(len(d)),
            'pearson_r': pear,
            'spearman_rho': spear,
            'slope_y_on_x': slope,
            'intercept_kt': intercept,
            'sign_agreement': sign,
            'mae_model_change_kt': mae_model,
            'mae_persistence_change_kt': mae_persist,
            'skill_vs_persistence': skill,
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(outdir / 'derived_change_scatter_metrics_2020_2024.csv', index=False)
    z.to_csv(outdir / 'derived_change_scatter_points_2020_2024.csv', index=False)

    years = metrics['year'].astype(int).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(JOURNAL_TWO_COL_IN, 4.55))
    axes = axes.ravel()
    lim_global = max(1.0, float(np.nanmax(np.abs(np.r_[z['actual_change_kt'].to_numpy(float), z['model_change_kt'].to_numpy(float)]))) / 1000.0)
    lim_global *= 1.08

    for ax, yr in zip(axes[:5], years):
        d = z[pd.to_numeric(z['year'], errors='coerce').eq(yr)].copy()
        x = d['actual_change_kt'].to_numpy(float) / 1000.0
        y = d['model_change_kt'].to_numpy(float) / 1000.0
        ax.scatter(x, y, s=20, alpha=0.70, color=COL['validated'], edgecolor='white', linewidth=0.30, zorder=3)
        ax.plot([-lim_global, lim_global], [-lim_global, lim_global], linestyle='--', linewidth=0.80, color='0.55', zorder=2)
        ax.axhline(0.0, linewidth=0.55, color='0.55', zorder=1)
        ax.axvline(0.0, linewidth=0.55, color='0.55', zorder=1)
        apply_axis_style(ax, xlabel='Observed ΔG (Mt)', ylabel='Predicted ΔG (Mt)', grid_axis='both', tick_pad=1.2)
        ax.set_title(str(yr), fontsize=FS_INLINE_HEADER, pad=3)
        ax.set_xlim(-lim_global, lim_global)
        ax.set_ylim(-lim_global, lim_global)
        m = metrics[metrics['year'].eq(yr)].iloc[0]
        txt = (f"r={m['pearson_r']:.2f}; ρ={m['spearman_rho']:.2f}\n"
               f"slope={m['slope_y_on_x']:.2f}; skill={100*m['skill_vs_persistence']:.0f}%")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, ha='left', va='top', fontsize=FS_ANNOT_SMALL)

    # Pooled panel in the sixth slot.
    ax = axes[5]
    x = z['actual_change_kt'].to_numpy(float) / 1000.0
    y = z['model_change_kt'].to_numpy(float) / 1000.0
    ax.scatter(x, y, s=18, alpha=0.50, color=COL['fit'], edgecolor='white', linewidth=0.28, zorder=3)
    ax.plot([-lim_global, lim_global], [-lim_global, lim_global], linestyle='--', linewidth=0.80, color='0.55', zorder=2)
    ax.axhline(0.0, linewidth=0.55, color='0.55', zorder=1)
    ax.axvline(0.0, linewidth=0.55, color='0.55', zorder=1)
    apply_axis_style(ax, xlabel='Observed ΔG (Mt)', ylabel='Predicted ΔG (Mt)', grid_axis='both', tick_pad=1.2)
    ax.set_title('Pooled 2020–2024', fontsize=FS_INLINE_HEADER, pad=3)
    ax.set_xlim(-lim_global, lim_global)
    ax.set_ylim(-lim_global, lim_global)
    if len(z) >= 2 and np.nanstd(x) > 0 and np.nanstd(y) > 0:
        pear = float(np.corrcoef(x, y)[0, 1])
        spear = float(pd.Series(x).corr(pd.Series(y), method='spearman'))
        slope, _ = np.polyfit(x, y, 1)
        mae_model = float(np.sum(np.abs(y - x)))
        mae_persist = float(np.sum(np.abs(x)))
        skill = np.nan if mae_persist <= 0 else 1.0 - mae_model / mae_persist
    else:
        pear = spear = slope = skill = np.nan
    ax.text(0.03, 0.97,
            f'r={pear:.2f}; ρ={spear:.2f}\nslope={slope:.2f}; skill={100*skill:.0f}%',
            transform=ax.transAxes, ha='left', va='top', fontsize=FS_ANNOT_SMALL)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.955, bottom=0.105, wspace=0.26, hspace=0.30)
    save_figure(fig, outdir / 'Diag_change_scatter_2020_2024')


def create_supp(base_dir: Path, data: dict[str, pd.DataFrame], outdir: Path, gem_workbook: Path | None = None):
    by_fold = data['42_rolling_origin_validation_by_fold.csv']
    by_country = data['43_rolling_origin_validation_by_country.csv']

    # S1: raw GEM capacity horizon/route plot, reproduced directly from the source workbook.
    create_supp_gem_capacity_by_route(outdir, gem_workbook)

    # Representative country fit page is now S5 after inserting the new source-data figure.
    if '19a_historical_scrap_fit_series_1990_2024.csv' in data:
        tmp_country = outdir / '_tmp_country_supp'
        tmp_country.mkdir(parents=True, exist_ok=True)
        create_fig1(data, tmp_country)
        rename_map = {
            'Fig1_representative_fits_kernels_and_future': 'Supp_FigS5_representative_fits_kernels_and_future',
        }
        for old_stem, new_stem in rename_map.items():
            for suf in ['.png', '.pdf']:
                srcp = tmp_country / f'{old_stem}{suf}'
                if srcp.exists():
                    shutil.move(str(srcp), str(outdir / f'{new_stem}{suf}'))
        shutil.rmtree(tmp_country, ignore_errors=True)

    # Former S1 -> S2: rolling-origin validation heatmap.
    sort_col = get_primary_validation_column(by_country) or 'validated_15pct'
    countries = by_country.sort_values([sort_col, 'latest_G_kt'], ascending=[False, False])['country'].tolist()
    folds = ['2010-2014', '2015-2019', '2020-2024']
    mat = np.full((len(countries), len(folds)), np.nan)
    for i, c in enumerate(countries):
        for j, f in enumerate(folds):
            sub = by_fold[(by_fold['country'] == c) & (by_fold['fold'] == f)]
            if not sub.empty:
                mat[i, j] = 100 * sub['end_to_end_scrap_wape'].iloc[0]
    fig, ax = plt.subplots(figsize=(7.45, max(8.0, 0.22 * len(countries))))
    fig.subplots_adjust(left=0.175, right=0.885, top=0.988, bottom=0.060)
    im = ax.imshow(np.clip(mat, 0, 30), aspect='auto', cmap='YlGnBu_r', vmin=0, vmax=30)
    ax.set_xticks(range(len(folds)), folds)
    ax.set_yticks(range(len(countries)), countries)
    ax.set_xlabel('Backtest fold')
    cb = fig.colorbar(im, ax=ax, shrink=0.88, fraction=0.048, pad=0.025)
    cb.set_label('End-to-end WAPE (%\nclipped at 30%)')
    save_figure(fig, outdir / 'Supp_FigS2_rolling_validation_heatmap')

    # Former S2 -> S3, now natively redrawn from the underlying validation CSV.
    create_supp_gap_vs_baci_native(data, outdir)

    # Former S3 -> S4: validation/domain summary.
    tmp_val = outdir / '_tmp_validation_supp'
    tmp_val.mkdir(parents=True, exist_ok=True)
    create_main_fig2_validation(data, tmp_val)
    for suf in ['.png', '.pdf']:
        srcp = tmp_val / f'Fig2_validation_and_coverage{suf}'
        if srcp.exists():
            shutil.move(str(srcp), str(outdir / f'Supp_FigS4_validation_and_coverage{suf}'))
    shutil.rmtree(tmp_val, ignore_errors=True)

    # QA remains unchanged: verify stored publication-domain flag against literal 20%/20% rule.
    cond = pd.to_numeric(by_country['confirmatory_conditional_scrap_wape'], errors='coerce')
    e2e = pd.to_numeric(by_country['confirmatory_end_to_end_scrap_wape'], errors='coerce')
    literal20 = (cond <= 0.20) & (e2e <= 0.20)
    if 'validated_20pct' in by_country.columns:
        stored_raw = by_country['validated_20pct']
        if pd.api.types.is_bool_dtype(stored_raw):
            stored20 = stored_raw.fillna(False).astype(bool)
        else:
            stored_norm = stored_raw.astype(str).str.strip().str.casefold()
            stored20 = stored_norm.isin({'true', '1', 'yes', 'y', 't'})
            stored20 = stored20.where(~stored_raw.isna(), False).astype(bool)
        print(f'[SUPP QA] stored validated_20pct countries: {int(stored20.sum())}')
        print(f'[SUPP QA] literal 20%/20% countries: {int(literal20.sum())}')
        only_stored = sorted(by_country.loc[stored20 & ~literal20, 'country'].astype(str))
        only_literal = sorted(by_country.loc[literal20 & ~stored20, 'country'].astype(str))
        if only_stored:
            print('[SUPP QA] stored flag only:', ', '.join(only_stored))
        if only_literal:
            print('[SUPP QA] literal 20/20 only:', ', '.join(only_literal))

    # Former grouped S5-S8 -> S6 onward, same layout/ordering logic.
    extra_supp_stems: list[str] = []
    if '19a_historical_scrap_fit_series_1990_2024.csv' in data:
        validated = get_validation_country_set(by_country, preferred='validated_20pct')
        curves = data['19_final_effective_release_curves.csv']
        fit_series = data['19a_historical_scrap_fit_series_1990_2024.csv']
        refit = data['17_final_full_history_scrap_refit.csv']

        primary = choose_representatives(by_country)
        grouped_remaining = choose_grouped_remaining_countries(by_country, curves, refit, exclude=primary)

        fit_ok = set(fit_series['country'])
        refit_ok = set(refit['country'])
        grouped_remaining = [c for c in grouped_remaining if c in fit_ok and c in refit_ok]

        for page_index, start_i in enumerate(range(0, len(grouped_remaining), 5), start=6):
            group = grouped_remaining[start_i:start_i + 5]
            stem = f'Supp_FigS{page_index}_additional_validated_country_fits_and_kernels'
            create_fig2_for_explicit_countries_exact_s4_style(data, outdir, group, stem)
            extra_supp_stems.append(stem)

        expected = set(validated) - set(primary)
        shown = set(grouped_remaining)
        missing = sorted(expected - shown)
        print(f'[SUPP QA] validated non-representative countries expected on grouped fit pages: {len(expected)}')
        print(f'[SUPP QA] countries shown across grouped fit pages: {len(shown & expected)}')
        print('[SUPP QA] grouped fit-page order:', ', '.join(grouped_remaining))
        if missing:
            print('[SUPP QA] WARNING - validated countries missing from grouped fit figures:', ', '.join(missing))

    return extra_supp_stems


def publish_short_figure_names(outdir: Path, extra_supp_stems: list[str]):
    """Rename PDF and PNG files only after rendering.

    The original plotting functions remain untouched.  Supplementary numbering is
    published in scientific order: validation/coverage first, then representative
    and additional country fits.
    """
    base_mapping = {
        # Main figures
        'Fig1_global_steel_scrap_generation_and_trade_structure': 'Fig1',
        'Fig2B_representative_kernels_and_generation_paths': 'Fig2B',
        'Fig2_continental_balance_and_gaps': 'Fig3',
        'Fig4_integrated_trade_cu_and_recovery_strategies': 'Fig4',
        # Supplement order after inserting the GEM source-capacity figure.
        'Supp_FigS1': 'FigS1',
        'Supp_FigS2_rolling_validation_heatmap': 'FigS2',
        'Supp_FigS3_gap_vs_BACI_validation': 'FigS3',
        'Supp_FigS4_validation_and_coverage': 'FigS4',
        'Supp_FigS5_representative_fits_kernels_and_future': 'FigS5',
    }
    for i, stem in enumerate(extra_supp_stems, start=6):
        base_mapping[stem] = f'FigS{i}'


    for old_stem, new_stem in base_mapping.items():
        for suf in ('.pdf', '.png'):
            src = outdir / f'{old_stem}{suf}'
            dst = outdir / f'{new_stem}{suf}'
            if src.exists():
                if dst.exists():
                    dst.unlink()
                shutil.move(str(src), str(dst))
            elif suf == '.pdf':
                print(f'[FIGURE NAME QA] WARNING - missing source file: {src.name}')


def write_manifest(outdir: Path, meta: dict):
    (outdir / 'run_metadata_publication_figures.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    (outdir / 'README_main_figures.txt').write_text(
        'Main figures:\n'
        'Fig1 fixed complete country cohort, 2000 to 2024, with actual annual BACI trade within the same cohort in 2000 and 2024.\n'
        'Fig2 combines the manually assembled projection schematic (A) with the generated representative-kernel and country-trajectory strip (B).\n'
        'Fig3 regional supply-demand outlook and national imbalances; historical aggregates start at the first uninterrupted complete retained-cohort year (1996 for V157).\n'
        'Fig1 and Fig3 use plotting-only isolated-gap completion: adjacent-year mean scrap use, then generation from actual annual national trade balance. No fitting or validation observations are modified.\n'
        'Fig4 V176: recovery, import change stacks with projected Cu sidebars, and adjustment scatter; by default the scatter uses the union of the recovery and import display countries with finite metrics. Two top-row layouts (sequential and centered). Panel d retains V177 Cu square styling.\n'
        'Supplement: S1 raw GEM global steelmaking capacity by route (2000–2050), S2 rolling validation heatmap, S3 gap-vs-BACI validation, S4 final-2020–24 validation and coverage, S5 representative fits/kernels, and S6 onward grouped validated-country fits/kernels.\n'
        'The publication domain is defined only by the 2020–2024 retrospective final-OOS fold: direct conditional WAPE <=20% and end-to-end WAPE <=20%. Earlier folds remain diagnostic. Future projections alone use final reconstruction anchoring; the direct validation WAPE is not the WAPE of this anchored scenario.\n'
        'Country fit panels report the exact 2020–2024 end-to-end WAPE computed from the plotted OOS series.\n'
        'S5 and grouped fit pages require and directly read 19a_historical_scrap_fit_series_1990_2024.csv; the figure script never reconstructs the historical fitted series.\n'
        'Fig3 uses Yearbook-first 2024 national trade totals, with BACI only as fallback where the core national trade total is missing; missing trade remains NA.\n'
        'The Fig4 scatter reports SIGNED change in gross imports to the retained modeled countries from ALL global exporters, comparing the observed 2020–2024 BACI mean prior with the 2035 KL scenario.\n'
        'France and Japan labels can be force-added to the trade/Cu map so explicit-Cu exporters remain visible.\n'
        'Fig1 requires actual BACI HS7204 trade for 2000 and 2024, restricted to both endpoints in the fixed cohort.\n'
        'The 2025–2035 trade scenario constrains net balances ONLY for the retained countries; external countries are explicit historical-BACI nodes with unconstrained net balances, and external-to-external flows remain historical; the source modified RAS matrix is read unchanged.\n'
        'The historical comparison for Fig4 uses the same ALL-EXPORTERS-to-RETAINED-MODELED-IMPORTERS scope as the future allocation. External supply capabilities and Cu for unknown exporters are NOT independently forecast.\n'
        'Main figures are rendered close to final two-column journal width so point-size typography remains legible after insertion.\n',
        encoding='utf-8'
    )

def zip_output(outdir: Path):
    zip_path = ROOT / ZIP_NAME
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(outdir.rglob('*')):
            zf.write(p, p.relative_to(outdir.parent))
    return zip_path


def _self_check_figure_config():
    """Fail before loading data if any figure-level configuration name is missing.

    This deliberately checks *all* loaded names beginning with FIG1_..FIG5_ or
    FS_ in the source AST. That prevents the exact class of late NameError that
    occurred when FIG4_MAP_LEGEND_FS was referenced but omitted from the constants.
    """
    try:
        tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
        prefixes = ('FIG1_', 'FIG2_', 'FIG3_', 'FIG4_', 'FIG5_', 'FS_')
        referenced = {
            node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
            and node.id.startswith(prefixes)
        }
        missing = sorted(name for name in referenced if name not in globals())
    except Exception as exc:
        raise RuntimeError(f'Could not validate figure configuration: {exc}') from exc

    if missing:
        raise RuntimeError('Missing figure-layout constants: ' + ', '.join(missing))
    if FIG4_NODE_DIAMETER_MIN_PT <= 0 or FIG4_NODE_DIAMETER_MAX_PT <= FIG4_NODE_DIAMETER_MIN_PT:
        raise RuntimeError('Invalid Fig4 node-diameter configuration.')
    if not (0 < FIG4_NODE_OUTLINE_PT < FIG4_CU_OUTLINE_PT < FIG4_NODE_DIAMETER_MIN_PT):
        raise RuntimeError('Invalid Fig4 node outline configuration.')
    if FIG4_CU_NODE_STYLE not in ('outline', 'square', 'square_outline'):
        raise RuntimeError('Invalid Fig4 Cu node style.')
    if not np.isfinite(FIG4_CU_SQUARE_SCALE) or FIG4_CU_SQUARE_SCALE <= 0:
        raise RuntimeError('Invalid Fig4 Cu square scale.')
    if not (0 < FIG4_CU_SQUARE_OUTLINE_PT < FIG4_CU_SQUARE_SCALE * (FIG4_NODE_DIAMETER_MIN_PT + FIG4_NODE_OUTLINE_PT)):
        raise RuntimeError('Invalid Fig4 Cu square outline configuration.')
    if FIG4_MAP_LEGEND_FS <= 0 or FIG4_MAP_LABEL_FS <= 0:
        raise RuntimeError('Invalid Fig4 local font sizes.')
    required_callables = [
        'compute_recovery_uplift',
        'prepare_fig5_panelA_country_table',
        'draw_integrated_panelA',
        'draw_integrated_panelA_legend',
        'plot_fig4_trade_map_on_ax',
        'create_main_fig5_strategies',
    ]
    missing_callables = [name for name in required_callables if not callable(globals().get(name))]
    if missing_callables:
        raise RuntimeError('Missing required figure functions: ' + ', '.join(missing_callables))
    print('[CONFIG QA] figure configuration complete; constants and required functions are present.')



def safe_rmtree(path: Path, retries: int = 8, delay: float = 0.9):
    if not path.exists():
        return
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            shutil.rmtree(path)
            return
        except PermissionError as exc:
            last_error = exc
            print(f"[OUTPUT] Could not remove existing output folder on attempt {attempt}/{retries}. "
                  f"A file in the folder may still be open. Retrying after {delay:.1f}s...")
            time.sleep(delay)
    raise PermissionError(
        f"Could not remove output directory:\n{path}\n\n"
        "A file in the output folder is still open or locked by another process. "
        "Close any PNG/PDF viewers, Explorer preview panes, or Dropbox sync conflicts and run again."
    ) from last_error

def parse_args():
    ap = argparse.ArgumentParser(description='Generate publication figures for the steel scrap forward pipeline results.')
    ap.add_argument('--input', type=str, default=None, help='Path to the extracted results folder or bundle ZIP.')
    ap.add_argument('--output', type=str, default=str(ROOT / OUTPUT_DIRNAME), help='Output directory for figures.')
    ap.add_argument('--baci-dir', type=str, default=None, help='Optional save2/BACI_ton folder, needed when the upstream global 45_BACI prior is absent; if 2019 exists, use the 2019–2024 mean.')
    ap.add_argument('--gem-workbook', type=str, default=None, help='Exact source GEM Steel unit data workbook for FigS1 (optional, defaults to existing project path).')
    ap.add_argument('--keep-existing', action='store_true', help='Do not delete an existing output directory.')
    ap.add_argument('--only-fig1', action='store_true', help='Render only Fig1 and its historical QA into a separate folder.')
    ap.add_argument('--only-fig4', action='store_true', help='Render only Fig4 variants and QA.')
    ap.add_argument('--fig4-style', choices=['all', *FIG4_IMPORT_STYLES], default='all', help='Select sequential or centered Fig4 layout, or render both.')
    ap.add_argument('--only-fig3-fig4', action='store_true', help='Render only the updated Fig. 3 and Fig. 4 (plus their QA and ZIP).')
    return ap.parse_args()



def validate_partial24_trade_result_v150(data: dict[str, pd.DataFrame]):
    """Read-only reconciliation of model-constrained trade with historical prior.

    It intentionally does NOT call any optimization routine, assign external
    balance targets, or aggregate external countries into ROW. The country
    name check is mandatory: alias merging AFTER optimization is invalid.
    """
    by = data['43_rolling_origin_validation_by_country.csv']
    modeled = sorted(get_validation_country_set(by, preferred='validated_20pct'))
    if not modeled:
        raise RuntimeError('No countries pass the final validation criterion')
    prior = data['45_BACI_HS7204_recent_prior.csv'].copy()
    targets = data['48_future_RAS_trade_balance_targets.csv'].copy()
    flows = data['49_future_RAS_trade_flows.csv'].copy()
    exposure = data['54_Cu_import_exposure.csv'].copy()
    diagnostics = data['52_future_RAS_trade_diagnostics.csv'].copy()
    for df, cols, what in [
        (prior, {'exporter','importer','prior_flow_kt'},'historical prior'),
        (targets, {'year','country','target_net_import_kt'},'modeled targets'),
        (flows, {'year','exporter','importer','flow_kt','prior_flow_kt','method','is_modeled_to_modeled_edge'},'projected flows'),
        (exposure, {'year','importer','total_import_kt'},'Cu exposure'),
        (diagnostics, {'year','converged','trade_method'},'solver diagnostics')]:
        miss=cols-set(df.columns)
        if miss:raise RuntimeError(f'Invalid {what} table; missing: {sorted(miss)}')
    for table,name in ((prior,'historical prior'),(flows,'projected flows')):
        for col in ('exporter','importer'):
            canon=table[col].map(fig1_canonical_country)
            mismatch=table[col].notna() & canon.ne(table[col])
            if bool(mismatch.any()):
                samples=table.loc[mismatch,col].astype(str).drop_duplicates().head(5).tolist()
                raise RuntimeError(f'Unharmonized country aliases in {name}: {samples}. Rerun canonical V150 trade calculation.')
    if 'Rest of world' in set(flows.exporter)|set(flows.importer):
        raise RuntimeError('ROW node in a purported full-world explicit-country partial24 solution')
    if set(flows.method.dropna().astype(str)) != {'modified_RAS_partial_net_balance'}:
        raise RuntimeError('Source flows were generated by a different RAS method; refuse to reinterpret')
    if not set(diagnostics.trade_method.dropna().astype(str)) <= {'modified_RAS_partial_net_balance'}:
        raise RuntimeError('Source diagnostics do not match partial24 modified RAS')
    for df in (targets,flows,exposure,diagnostics):
        if set(pd.to_numeric(df.year,errors='coerce').dropna().astype(int)) != set(range(2025,2036)):
            raise RuntimeError('All 11 forecast years, 2025–2035, must exist in every trade table')
    baseline = prior.groupby(['exporter','importer'],as_index=False)['prior_flow_kt'].sum()
    historic_in=baseline.groupby('importer').prior_flow_kt.sum()
    historic_out=baseline.groupby('exporter').prior_flow_kt.sum()
    outside = sorted((set(baseline.exporter)|set(baseline.importer))-set(modeled))
    if len(outside) < 100:
        raise RuntimeError('Global BACI external-country prior was apparently aggregated or truncated')
    orig=baseline.rename(columns={'prior_flow_kt':'historical_flow_kt'})
    model_set=set(modeled)
    orig_ee=orig.loc[(~orig.exporter.isin(model_set)) & (~orig.importer.isin(model_set))].copy()
    records=[]
    ext_2035=None
    for year in range(2025,2036):
        f=flows.loc[flows.year.eq(year)].copy()
        t=targets.loc[targets.year.eq(year)].copy().set_index('country')
        c=exposure.loc[exposure.year.eq(year)].copy().set_index('importer')
        d=diagnostics.loc[diagnostics.year.eq(year)].copy()
        if set(t.index)!=model_set or len(d)!=1 or not bool(d.converged.iloc[0]):
            raise RuntimeError(f'Incorrect domain or solver status for {year}')
        imports=f.groupby('importer').flow_kt.sum()
        exports=f.groupby('exporter').flow_kt.sum()
        net=imports.sub(exports,fill_value=0.)
        residual=(net.reindex(modeled,fill_value=0.) - t.target_net_import_kt.reindex(modeled))
        maxmod=float(residual.abs().max())
        cu_res=(imports.reindex(modeled,fill_value=0.)-c.total_import_kt.reindex(modeled))
        maxcu=float(cu_res.abs().max())
        if not np.isfinite(maxmod) or not np.isfinite(maxcu) or max(maxmod,maxcu)>1e-3:
            raise RuntimeError(f'{year}: source model-balance error {maxmod:.3g} kt, Cu gross mismatch {maxcu:.3g} kt')
        # All observed external-to-external links must remain exactly historical;
        # micro floor links are allowed but cannot dominate this numerical check.
        f_ee=f.loc[(~f.exporter.isin(model_set)) & (~f.importer.isin(model_set))]
        ee=f_ee.merge(orig_ee,on=['exporter','importer'],how='left')
        for col in ('flow_kt','historical_flow_kt'):
            ee[col]=pd.to_numeric(ee[col],errors='coerce').fillna(0.)
        maxext=float((ee.flow_kt-ee.historical_flow_kt).abs().max()) if len(ee) else 0.
        if maxext>1e-6:
            raise RuntimeError(f'{year}: external-to-external trade modified by {maxext:.4g} kt')
        # Match flags to actual membership rather than trusting column contents.
        reported=f['is_modeled_to_modeled_edge'].astype("boolean").fillna(False).astype(bool)
        inferred=f.exporter.isin(model_set)&f.importer.isin(model_set)
        if not reported.eq(inferred).all():
            raise RuntimeError(f'{year}: modeled-to-modeled edge flags do not match country membership')
        records.append({'year':year,'modeled_countries':len(modeled),'external_countries':len(outside),
                        'published_model_max_balance_error_kt':maxmod,
                        'cu_import_reconciliation_error_kt':maxcu,
                        'external_external_max_absolute_change_kt':maxext,
                        'modeled_target_net_import_sum_kt':float(t.target_net_import_kt.sum()),
                        'external_net_import_sum_kt':float(net.reindex(outside,fill_value=0.).sum())})
        if year==2035:
            ext_2035=pd.DataFrame({'country':outside})
            ext_2035['historical_net_import_kt']=ext_2035.country.map(historic_in).fillna(0.).to_numpy(float)-ext_2035.country.map(historic_out).fillna(0.).to_numpy(float)
            ext_2035['projected_net_import_kt']=ext_2035.country.map(net).fillna(0.)
            ext_2035['net_import_change_kt']=ext_2035.projected_net_import_kt-ext_2035.historical_net_import_kt
    qa=pd.DataFrame(records)
    if float(np.abs(qa.modeled_target_net_import_sum_kt+qa.external_net_import_sum_kt).max())>0.001:
        raise RuntimeError('World trade net balance identity not reproduced from the source flows')
    print(f'[TRADE QA] Read unchanged upstream modified RAS data: 11 years, '
          f'{len(outside)} external countries, max model error '
          f'{qa.published_model_max_balance_error_kt.max():.2e} kt. No plotting-time reoptimization.',flush=True)
    return qa,ext_2035

def main():
    _self_check_figure_config()
    args = parse_args()
    input_path = find_input_path(args.input)
    base_dir, tmp = prepare_input_dir(input_path)
    try:
        if args.only_fig1:
            outdir = Path(args.output).expanduser().resolve()
            if args.output == str(ROOT / OUTPUT_DIRNAME):
                outdir = ROOT / (OUTPUT_DIRNAME + '_only_fig1')
            outdir.mkdir(parents=True, exist_ok=True)
            data = {name: pd.read_csv(base_dir/name) for name in ('01_country_year_raw_drivers.csv','43_rolling_origin_validation_by_country.csv')}
            create_main_fig1_trade_structure(base_dir, data, outdir, resolve_baci_dir(args.baci_dir))
            for ext in ('.pdf', '.png'):
                shutil.move(str(outdir / ('Fig1_global_steel_scrap_generation_and_trade_structure' + ext)), str(outdir / ('Fig1' + ext)))
            print('Saved Fig1 and QA to:', outdir)
            return
        data = read_csvs(base_dir)
        source_meta=json.loads((base_dir/'00_run_metadata.json').read_text(encoding='utf-8-sig'))
        if 'India' not in set(data['43_rolling_origin_validation_by_country.csv'].country):
            print('[WARNING] India is absent from modeled-country results. V156 can lose zero-response fits to an array-length bug; regenerate using fresh17 before final publication.',flush=True)
        validate_final2020_pipeline_contract(data)
        baci_dir = resolve_baci_dir(args.baci_dir)
        # IMPORTANT: rendering must never silently re-optimize the future trade.
        # Read precisely the bilateral matrix computed by the V150 pipeline.
        trade_qa_summary, external_history = validate_partial24_trade_result_v150(data)
        outdir = Path(args.output).expanduser().resolve()
        if outdir.exists() and not args.keep_existing:
            safe_rmtree(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        for key,out_name in [
            ('48_future_RAS_trade_balance_targets.csv','QA_retained_country_KL_targets.csv'),
            ('49_future_RAS_trade_flows.csv','QA_retained_country_KL_flows.csv'),
            ('52_future_RAS_trade_diagnostics.csv','QA_retained_country_KL_diagnostics.csv'),
            ('54_Cu_import_exposure.csv','QA_retained_country_Cu_exposure.csv'),
        ]:
            data[key].to_csv(outdir/out_name,index=False)
        # Preserve upstream diagnostics in the figure bundle for manuscript comparisons.
        for name in ('QA_hybrid_validation_summary.csv','QA_hybrid_manuscript_summary.json',
                     'QA_hybrid_2035_country_results.csv','QA_hybrid_candidate_scores.csv',
                     'QA_hybrid_projection_sensitivity.csv',
                     '43_rolling_origin_validation_by_country.csv','QA_capacity_horizon_summary.csv',
                     'QA_capacity_horizon_final_year.csv','00_run_metadata.json',
                     'QA_TSU_extrapolation_coefficients.csv','QA_TSU_extrapolation_candidates.csv',
                     'QA_production_route_consistency.csv','QA_V154_vs_V156_validation.csv','QA_V154_vs_V156_projection.csv',
                     'QA_V154_vs_V157_validation.csv','QA_V154_vs_V157_projection.csv',
                     'QA_kernel_fit_errors.csv','QA_missing_eligible_kernel_folds.csv'):
            if (base_dir / name).is_file():
                shutil.copy2(base_dir / name,outdir / name)
        trade_qa_summary.to_csv(outdir/'QA_global_trade_reconciliation_2025_2035.csv',index=False)
        external_history.to_csv(outdir/'QA_external_country_historical_and_2035_net_balances.csv',index=False)
        (outdir/'QA_external_trade_assumptions.json').write_text(json.dumps({
            'modeled_country_constraints':'exact net imports for retained countries only',
            'external_country_constraints':'none',
            'method':'reciprocal-row-column quadratic modified RAS; conditional KL projection',
            'historical_trade_prior':'2020-2024 five-year annual mean BACI HS7204',
            'ROW':False,
            'trade_recomputed_by_plotting_script':False,
        },indent=2,ensure_ascii=False),encoding='utf-8')

        baci_dir = resolve_baci_dir(args.baci_dir)
        styles = FIG4_IMPORT_STYLES if args.fig4_style == 'all' else (args.fig4_style,)
        if args.only_fig4:
            create_main_fig5_strategies(base_dir, data, outdir, baci_dir, styles=styles)
            extra_supp_stems = []
            for ext in ('.pdf', '.png'):
                shutil.move(str(outdir / ('Fig4_integrated_trade_cu_and_recovery_strategies' + ext)), str(outdir / ('Fig4' + ext)))
        elif args.only_fig3_fig4:
            create_main_fig3_continental_balance(data, outdir)
            create_main_fig5_strategies(base_dir, data, outdir, baci_dir, styles=styles)
            extra_supp_stems = []
            # The same publication names as the full figure build.
            for src_name, dst_name in [
                ('Fig2_continental_balance_and_gaps', 'Fig3'),
                ('Fig4_integrated_trade_cu_and_recovery_strategies', 'Fig4'),
            ]:
                for ext in ('.pdf', '.png'):
                    src, dst = outdir / (src_name + ext), outdir / (dst_name + ext)
                    if not src.exists():
                        raise FileNotFoundError(f'Expected figure output missing: {src}')
                    shutil.move(str(src), str(dst))
        else:
            create_main_fig1_trade_structure(base_dir, data, outdir, baci_dir)
            create_main_fig2B_representative_panel(data, outdir)
            create_main_fig3_continental_balance(data, outdir)
            create_main_fig5_strategies(base_dir, data, outdir, baci_dir, styles=styles)
            extra_supp_stems = create_supp(base_dir, data, outdir, Path(args.gem_workbook).expanduser().resolve() if args.gem_workbook else None)
            create_change_scatter_diagnostic(data, outdir)
            publish_short_figure_names(outdir, extra_supp_stems)
        meta = {
            'input_path': str(input_path),
            'upstream_code_version': source_meta.get('code_version'),
            'modeled_countries': int(data['43_rolling_origin_validation_by_country.csv'].country.nunique()),
            'retained_countries': sorted(get_validation_country_set(data['43_rolling_origin_validation_by_country.csv'])),
            'india_missing_from_modeled_domain': 'India' not in set(data['43_rolling_origin_validation_by_country.csv'].country),
            'publication_domain': 'countries satisfying 2020–2024 direct conditional AND E2E WAPE <= 20%',
            'trade_processing': 'Only the retained model-country net balances are constrained; external countries are unconstrained; trade matrix loaded unchanged from V156/V157 anchored-projection modified RAS pipeline',
            'baci_prior_provenance': data['45_BACI_HS7204_recent_prior.csv'].attrs.get('prior_provenance','unrecorded'),
            'figure4_import_scope': 'all partner exporters to the same retained modeled importers; observed mean baseline vs 2035 modified RAS, including external countries',
            'figure3_panel_d':'Modeled total: ALL retained countries, not RoW or the entire world',
            'historical_aggregation_gap_policy':'plotting only: adjacent-year arithmetic mean S and actual annual trade mass balance G; Fig3 starts at first uninterrupted complete retained-cohort year',
            'figure4_panel_structure':'a recovery, b two-period imports and Cu, c recovery increase (x) versus signed gross import change (y), d trade map',
            'figure4_import_designs': list(styles),
            'figure4_visual_encoding': 'shared exporter Cu range and colormap for panels b/d; grey links lack Cu estimates; square with charcoal outline indicates Cu data availability; uniform link opacity and common map/inset size scales',
            'figure4_cu_assumption': 'fixed exporter Cu anchors in both periods; trade-weighted conditional means for known origins only',
            'figure4_rest_of_world': 'no aggregated ROW node; map edges only modeled-modelled for visual clarity, whereas imports and Cu include individually represented external partner flows',
            'base_dir': str(base_dir),
            'output_dir': str(outdir),
            'external_scenario_assumptions': 'none: modeled-only exact net balance constraints',
            'historical_scrap_forecast_modified': False,
            'persistence_baseline_modified': False,
            'China_specific_adjustments': False,
            'global_trade_reconciliation_max_error_kt': float(trade_qa_summary[['published_model_max_balance_error_kt','cu_import_reconciliation_error_kt']].to_numpy(float).max()),
            'fig4_variant_files': ['Fig4_'+v for v in styles[1:]],
            'figures': (['Fig4'] if args.only_fig4 else ['Fig3', 'Fig4'] if args.only_fig3_fig4 else [
                'Fig1',
                'Fig2B',
                'Fig3',
                'Fig4',
                'FigS1',
                'FigS2',
                'FigS3',
                'FigS4',
                'FigS5',
                'Diag_change_scatter_2020_2024',
                *[f'FigS{i}' for i in range(6, 6 + len(extra_supp_stems))],
            ]),
        }
        write_manifest(outdir, meta)
        shutil.copy2(Path(__file__).resolve(),outdir/'SOURCE_PAPER_FIGURES_V185.py')
        zip_path = zip_output(outdir)
        print('Saved figures to:', outdir)
        print('Saved ZIP to:', zip_path)
    finally:
        if tmp is not None:
            tmp.cleanup()


if __name__ == '__main__':
    main()


