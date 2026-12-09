#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Integrated V60 forward pipeline, updated to V71 primary 20%/20% applicability and net-balance minimum-KL future trade.

V157 zero-response audit fix (TSU/production policy unchanged):
- remove both linear slope and exponential growth-rate bounds;
- retain the V155 B selection rule, output plausibility checks, production route identity, and all other model settings;
- isolate the optimization cache and output files from earlier runs.

V72 recent-ratio aggregation update (2026-11-03):
- recent route utilization is defined as sum(production) / sum(capacity) over the recent window;
- recent TSU response is defined as sum(TSU) / sum(crude steel production);
- country scrap-use scaling is defined as sum(observed scrap use) / sum(route-model scrap use);
- the same definitions are used in historical validation and the final projection.

V71 final-OOS applicability update (2026-09-16):
- primary country applicability is defined ONLY on the untouched 2020-2024 final OOS window:
  2020-2024 conditional WAPE <=20% AND 2020-2024 end-to-end WAPE <=20%;
- pooled 2015-2019 + 2020-2024 confirmatory metrics are retained as diagnostic columns only;
- the former 15% end-to-end rule is retained only as a legacy comparator;
- future net-balance minimum-generalized-KL/Cu outputs use scope `primary20` as the main case;
- Cu fallback anchors are the Panasiuk et al. (2022) SI Table S2 medians.

This file keeps the validated V51.2 country-specific scrap-release fitting
engine, but replaces its reporting main() with one focused paper-oriented
pipeline:

  capacity -> route production -> TSU -> domestic scrap generation
           -> domestic scrap use requirement -> national scrap gap

Validation is deliberately layered:
  (1) conditional scrap backtest: realized Q and realized/reconstructed TSU;
  (2) capacity-driven upstream backtest: future route capacity + only past
      utilization and TSU information;
  (3) end-to-end scrap backtest: forecast Q and forecast TSU drive the already
      selected scrap model.

The final operational model is re-fitted through the latest available year
(up to 2025 by default) after validation is complete, then projected only over
years covered by the future capacity path.


V51: country-specific scrap lifetime-response model with explicit mode pruning.

The raw nonlinear search still explores nominal K=1..5, but NOMINAL K is no
longer interpreted as model complexity.

A delayed-release mode is retained only when:

    beta_k >= max(0.05, 0.10 * sum_j beta_j)

Thus a component must carry at least 5 percentage points of response mass AND
at least 10% of the total delayed-response mass.  Tiny/zero-beta modes are
removed before scoring, plotting, stability analysis, and interpretation.

After pruning, alpha and all retained beta coefficients are re-fitted exactly
by weighted-L1 LP with the retained kernel shapes fixed.  Pruning is iterated
until no retained beta falls below the threshold.

The raw K=1..5 searches are therefore treated as SEARCH FAMILIES that can find
good kernel shapes.  A nominal K=4 solution with only one material beta becomes
an effective K=1 model; dead kernels are not plotted or interpreted.

Primary K/search-family selection uses only:
    <=2009 -> 2010-2014
    <=2014 -> 2015-2019

The <=2004 fit is stress-test only.  2020-2024 remains the retrospective final OOS.

Among candidates within 0.5 pp of the best pruned primary CV WAPE, V51 chooses:
    1) smallest FINAL EFFECTIVE K after pruning;
    2) then smallest nominal search K;
    3) then lower CV error.

Stability is DIAGNOSTIC ONLY and can never force escalation from K=1 to K=4.

V51 also:
- hard-fails on impossible upstream pig_pro structural zeros coexisting with
  substantial BOF/non-EAF production (the Slovakia failure mode);
- distinguishes exogenous OOS production shocks from ordinary model error;
- reports actual DISCRETE kernel centroid/std on the 1..35 support rather than
  misleading continuous lognormal parameters when truncation is material;
- flags parameter-boundary/truncation-sensitive kernels;
- hides pruned modes from plots;
- exports raw-search and pruned-effective results separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import os
import pickle
import shutil
import tempfile
import time
import zipfile
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Wedge, FancyArrowPatch
from matplotlib import colors as mcolors
from scipy.optimize import linprog, minimize, linear_sum_assignment, least_squares
from scipy.sparse import lil_matrix
from scipy.special import ndtr
from scipy.stats import qmc

# =============================================================================
# PATHS / DATA CONTRACT
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = (SCRIPT_DIR.parent / "save2" / "steel" / "scrap_stock_core_data").resolve()
INPUT_PICKLE_STABLE = (INPUT_DIR / "scrap_stock_core.pkl").resolve()
OUTPUT_DIR = (
    SCRIPT_DIR.parent / "save2" / "steel" / "scrap_country_specific_K1_K5_pruned_stability_v51_results"
).resolve()
FIT_CACHE_DIR = (
    SCRIPT_DIR.parent / "save2" / "steel" / "_scrap_country_specific_K1_K5_stability_fit_cache_v156_tsu_B_unbounded"
).resolve()
RESULT_ZIP_NAME = "scrap_country_specific_K1_K5_pruned_stability_v51_2_bundle.zip"
OPTIMIZATION_CACHE_SCHEMA = "country-specific-K1-K5-multicutoff-stability-v156-tsu-B-unbounded-cache-1"

FIT_YEAR_MIN = 1990
FIT_YEAR_MAX = 2025  # dynamic upper allowance; reset to observed core endpoint in main()
MAX_LAG = 35
MIN_LAG = 0
MIN_VALID_POINTS = 15
MIN_TRAIN_POINTS = 10
MIN_HOLDOUT_POINTS = 3

K_CANDIDATES = (2, 3)
REPORTING_K = 2
MODEL_SELECTION_FOLDS = [
    ("2010-2014", 2009, 2010, 2014),
    ("2015-2019", 2014, 2015, 2019),
]
FINAL_EVAL_TRAIN_END = 2019
FINAL_EVAL_END = 2025  # dynamic; reset to observed core endpoint in main()

CANONICAL_Q_CANDIDATES = (
    "total_crude_reported_kt",
    "total_model_steel_production_kt",
    "steel_production_kt",
    "crude_steel_production_kt",
)
CANONICAL_G_CANDIDATES = (
    "domestic_scrap_generation_kt",
    "scrap_generation_kt",
    "scrap_production_kt",
)
TSU_CANDIDATES = ("true_steel_use_kt", "tsu_model_input_kt", "tsu_kt")
ASU_CANDIDATES = ("asu_finished_kt", "apparent_steel_use_kt", "asu_kt")
TARGET_PROVENANCE_MODE = "all_canonical"

# =============================================================================
# TSU RECONSTRUCTION: inherited frozen-as-of logic
# =============================================================================
TSU_RATIO_MIN = 0.35
TSU_RATIO_MAX = 2.50
TSU_MIN_ANCHORS = 2
TSU_BACKTEST_HIDE = 5
TSU_BACKTEST_FIT_YEARS = 12
TSU_EXTRAP_FIT_YEARS = 15
TSU_BACKCAST_MAX_MULTIPLIER = 1.75
TSU_PREHISTORY_POLICY = "B_minimum_feasible_holdout_WAPE"  # stable selection-rule identifier for figure compatibility
TSU_JUNCTION_WINDOW = 3
TSU_JUNCTION_PRIOR_WEIGHT = 0.20
TSU_JUNCTION_SLOPE_WEIGHT = 0.75
TSU_JUNCTION_GRID_POINTS = 401
TSU_JUNCTION_MAX_REL_ADJUSTMENT = 0.20

CALIBRATION_MIN_TRAIN_POINTS = 18
CALIBRATION_MIN_COVERAGE = 0.70
CALIBRATION_MAX_CONSECUTIVE_GAP = 3
CALIBRATION_MIN_RECENT_PRODUCTION_KT = 500.0
CALIBRATION_MAX_ROUTE_FAIL_FRACTION = 0.10
KERNEL_MIN_CALIBRATION_COUNTRIES = 25

# =============================================================================
# PHYSICAL MODEL / KERNEL DOMAIN
# =============================================================================
HOME_SCRAP_BOUNDS = (0.0, 0.50)
OLD_SCRAP_BETA_SUM_UPPER = 1.0
MEAN_BOUNDS = (1.25, 35.0)
STD_BOUNDS = (1.0, 25.0)
LAGS = np.arange(MIN_LAG, MAX_LAG + 1, dtype=float)
N_LAGS = len(LAGS)
MA_WINDOW = 5  # DISPLAY ONLY. Never enters optimization or model selection.

# =============================================================================
# FAST BUT ROBUST OPTIMIZATION DEFAULTS
# =============================================================================
SOBOL_SEED = 20260819

# Cheap global screening + a small number of local Powell refinements.
# Screening costs only one profiled-LP objective evaluation per point and is
# much cheaper than letting every random start run a full Powell search.
CV_SCREEN_POINTS_BY_K = {1: 24, 2: 40, 3: 64, 4: 84}
FINAL_SCREEN_POINTS_BY_K = {1: 24, 2: 40, 3: 64, 4: 96}
CV_REFINE_STARTS_BY_K = {1: 4, 2: 5, 3: 8, 4: 9}
FINAL_REFINE_STARTS_BY_K = {1: 4, 2: 5, 3: 8, 4: 10}
POLISH_TOP_N_BY_K = {1: 1, 2: 1, 3: 2, 4: 2}

# Annual-resolution precision: avoid spending time on sub-month parameter
# changes that are not scientifically identifiable from annual data.
POWELL_XTOL = 0.035
POWELL_FTOL = 1.5e-4
POLISH_XTOL = 0.012
POLISH_FTOL = 6.0e-5

CV_MAXFEV_BY_K = {1: 280, 2: 450, 3: 650, 4: 860}
FINAL_MAXFEV_BY_K = {1: 340, 2: 540, 3: 800, 4: 1080}
POLISH_MAXFEV_BY_K = {1: 440, 2: 700, 3: 1100, 4: 1450}
MAXITER_BY_K = {1: 34, 2: 46, 3: 58, 4: 70}
POLISH_MAXITER_BY_K = {1: 50, 2: 66, 3: 82, 4: 96}

# Minimum normalized distance between screened starts retained for Powell.
SCREEN_DIVERSITY_MIN = 0.075

# Training-objective ensemble is for kernel uncertainty/stability only.
NEAR_OPTIMAL_OBJECTIVE_ABS = 0.002  # 0.2 percentage point in normalized L1 objective
MIN_ENSEMBLE_ENDPOINTS = 1  # no forced inclusion of worse local optima

# Near-optimal country-level identifiability analysis. These are absolute WAPE
# tolerances: 0.005 = 0.5 percentage point, 0.010 = 1.0 percentage point.
# They define fit-preserving sets, NOT probabilistic confidence intervals.
IDENTIFIABILITY_WAPE_TOLERANCES = (0.005, 0.010)
IDENTIFIABILITY_PRIMARY_TOL = 0.005
DINKELBACH_MAXITER = 40
DINKELBACH_TOL = 1e-9
IDENTIFIABILITY_FAST_MIN_SHARE_FOR_SPLIT = 0.02

# Bootstrap is cheap compared with nonlinear fitting.
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20260819

MAJOR_COUNTRIES = [
    "China", "United States", "India", "Japan", "South Korea", "Germany",
    "Brazil", "Mexico", "Türkiye", "Russia", "Italy", "France", "Spain",
]

# =============================================================================
# FILE / PICKLE SAFETY
# =============================================================================
def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def create_local_build_dir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix, dir=tempfile.gettempdir())).resolve()


def copy_with_retry(src: Path, dst: Path, attempts: int = 20) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    delay = 0.15
    last: Exception | None = None
    for i in range(attempts):
        try:
            shutil.copy2(src, dst)
            return
        except (PermissionError, OSError) as exc:
            last = exc
            if i + 1 >= attempts:
                break
            time.sleep(delay)
            delay = min(2.0, delay * 1.5)
    raise RuntimeError(f"Could not publish {src.name} -> {dst}: {last}")


def write_json_retry(path: Path, payload: dict[str, Any], attempts: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    delay = 0.15
    last: Exception | None = None
    for i in range(attempts):
        try:
            path.write_text(text, encoding="utf-8")
            return
        except (PermissionError, OSError) as exc:
            last = exc
            if i + 1 >= attempts:
                break
            time.sleep(delay)
            delay = min(2.0, delay * 1.5)
    raise RuntimeError(f"Could not write {path}: {last}")


def publish_stable(build_dir: Path, output_dir: Path, required: list[str], meta: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker_path = output_dir / "PUBLISH_COMPLETE.json"
    marker = {
        "status": "in_progress",
        "created_unix": time.time(),
        "publish_mode": "stable_folder_file_by_file_no_directory_replace",
        "required_files": required,
        **meta,
    }
    write_json_retry(marker_path, marker)
    for name in required:
        src = build_dir / name
        if not src.is_file() or src.stat().st_size <= 0:
            raise RuntimeError(f"Missing/empty local output: {name}")
        copy_with_retry(src, output_dir / name)
    bad = [x for x in required if not (output_dir / x).is_file() or (output_dir / x).stat().st_size <= 0]
    if bad:
        raise RuntimeError(f"Publish validation failed: {bad}")
    marker["status"] = "complete"
    marker["completed_unix"] = time.time()
    write_json_retry(marker_path, marker)
    return output_dir


class NumpyPickleCompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def pickle_load_compat(path: Path) -> Any:
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except ModuleNotFoundError as exc:
        missing = str(getattr(exc, "name", "") or "")
        if not (missing == "numpy._core" or missing.startswith("numpy._core.")):
            raise
        print(f"[PICKLE] remapping {missing} -> numpy.core.*")
        with path.open("rb") as f:
            return NumpyPickleCompatUnpickler(f).load()


def latest_completed_generation(output_dir: Path, required_file: str) -> Path | None:
    generations = output_dir / "generations"
    candidates: list[tuple[float, Path]] = []
    if generations.is_dir():
        for g in generations.iterdir():
            marker = g / "PUBLISH_COMPLETE.json"
            target = g / required_file
            if not g.is_dir() or not marker.is_file() or not target.is_file():
                continue
            try:
                meta = json.loads(marker.read_text(encoding="utf-8"))
                if meta.get("status") != "complete":
                    continue
                created = float(meta.get("created_unix", marker.stat().st_mtime))
            except Exception:
                created = marker.stat().st_mtime
            candidates.append((created, g))
    return max(candidates, key=lambda x: x[0])[1] if candidates else None


def resolve_input_pickle() -> Path:
    if INPUT_PICKLE_STABLE.is_file():
        return INPUT_PICKLE_STABLE
    old = latest_completed_generation(INPUT_DIR, "scrap_stock_core.pkl")
    if old is not None:
        return (old / "scrap_stock_core.pkl").resolve()
    raise FileNotFoundError(f"Prepared core pickle not found under {INPUT_DIR}")


# =============================================================================
# GENERIC NUMERICS
# =============================================================================
def numeric(x: Any) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except Exception:
        return math.nan


def ratio_of_sums(
    numerator,
    denominator,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    """Return sum(numerator) / sum(denominator) on jointly valid rows.

    Optional lower/upper bounds are applied to each row's ratio before aggregation,
    preserving the plausibility filters used by the previous median-of-ratios
    specification while weighting years by the denominator.
    """
    num = pd.to_numeric(pd.Series(numerator), errors="coerce").to_numpy(dtype=float)
    den = pd.to_numeric(pd.Series(denominator), errors="coerce").to_numpy(dtype=float)
    if len(num) != len(den):
        raise ValueError("ratio_of_sums requires numerator and denominator of equal length")

    valid = np.isfinite(num) & np.isfinite(den) & (den > 0)
    row_ratio = np.full(len(num), np.nan, dtype=float)
    row_ratio[valid] = num[valid] / den[valid]
    if lower is not None:
        valid &= row_ratio >= float(lower)
    if upper is not None:
        valid &= row_ratio <= float(upper)
    if not np.any(valid):
        return math.nan

    den_sum = float(np.sum(den[valid]))
    if den_sum <= 1e-12:
        return math.nan
    return float(np.sum(num[valid]) / den_sum)


def first_existing(df: pd.DataFrame, candidates: tuple[str, ...], required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of these columns exist: {list(candidates)}")
    return None


def weighted_wape(obs: np.ndarray, pred: np.ndarray, w: np.ndarray) -> float:
    obs = np.asarray(obs, float); pred = np.asarray(pred, float); w = np.asarray(w, float)
    m = np.isfinite(obs) & np.isfinite(pred) & np.isfinite(w) & (w > 0)
    if not m.any():
        return math.nan
    den = float(np.sum(w[m] * np.abs(obs[m])))
    if den <= 1e-12:
        return math.nan
    return float(np.sum(w[m] * np.abs(pred[m] - obs[m])) / den)


def max_missing_run(mask_missing: np.ndarray) -> int:
    best = run = 0
    for x in np.asarray(mask_missing, bool):
        if x:
            run += 1; best = max(best, run)
        else:
            run = 0
    return best


def kernel_tv(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * float(np.sum(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def align_kernel_sets(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, float]:
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape:
        return np.arange(min(len(a), len(b))), math.nan, math.nan
    K = len(a)
    cost = np.zeros((K, K), float)
    for i in range(K):
        for j in range(K):
            cost[i, j] = kernel_tv(a[i], b[j])
    ri, cj = linear_sum_assignment(cost)
    vals = cost[ri, cj]
    order = np.zeros(K, dtype=int)
    for i, j in zip(ri, cj):
        order[i] = j
    return order, float(np.mean(vals)), float(np.max(vals))


def candidate_id(optimizer_family: str, fit_mode: str, K: int | None = None) -> str:
    if K is None:
        return f"{optimizer_family}"
    return f"{optimizer_family}__{fit_mode}__K{int(K)}"


# =============================================================================
# INPUT STANDARDIZATION
# =============================================================================
def load_panel(input_pickle: Path) -> tuple[pd.DataFrame, dict[str, Any], str, str, str, str]:
    obj = pickle_load_compat(input_pickle)
    if not isinstance(obj, dict) or not isinstance(obj.get("panel"), pd.DataFrame):
        raise ValueError("Unexpected core pickle schema")
    panel = obj["panel"].copy()
    qcol = first_existing(panel, CANONICAL_Q_CANDIDATES)
    gcol = first_existing(panel, CANONICAL_G_CANDIDATES)
    tsucol = first_existing(panel, TSU_CANDIDATES)
    asucol = first_existing(panel, ASU_CANDIDATES)
    if "country" not in panel.columns or "year" not in panel.columns:
        raise KeyError("Core panel needs country and year")
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce")
    for c in [qcol, gcol, tsucol, asucol]:
        panel[c] = pd.to_numeric(panel[c], errors="coerce")
    panel = panel.dropna(subset=["country", "year"]).copy()
    panel["year"] = panel["year"].astype(int)
    panel = panel.rename(columns={qcol: "Q", gcol: "G", tsucol: "TSU", asucol: "ASU"})
    panel["fit_weight"] = np.where(panel["G"].notna(), 1.0, 0.0)
    panel = panel.sort_values(["country", "year"]).reset_index(drop=True)
    return panel, dict(obj.get("metadata", {})), qcol, gcol, tsucol, asucol


def prepare_country_series(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    p = panel[panel["year"] <= FIT_YEAR_MAX].copy()
    for country, g in p.groupby("country", sort=True):
        g = g.sort_values("year").copy()
        fit = g[(g["year"] >= FIT_YEAR_MIN) & (g["year"] <= FIT_YEAR_MAX)]
        valid = fit["Q"].notna() & fit["G"].notna() & fit["fit_weight"].gt(0)
        anchors = int((g["TSU"].notna() | g["ASU"].notna()).sum())
        if int(valid.sum()) >= MIN_VALID_POINTS and anchors >= TSU_MIN_ANCHORS:
            out[str(country)] = g
    return out


def direct_tsu_mask(g: pd.DataFrame, exclude_identity_fail: bool = False) -> pd.Series:
    src_col = None
    for c in ("tsu_source", "true_steel_use_source", "tsu_model_source"):
        if c in g.columns:
            src_col = c; break
    if src_col is None:
        bad = pd.Series(False, index=g.index)
    else:
        src = g[src_col].fillna("").astype(str).str.casefold()
        bad = src.str.contains(r"estimate|backcast|ratio|fallback|proxy|inferred|regional|global", regex=True)
    mask = g["TSU"].notna() & ~bad
    if exclude_identity_fail:
        for c in ("tsu_identity_status", "true_steel_use_identity_status", "tsu_consistency_status"):
            if c in g.columns:
                fail = g[c].fillna("").astype(str).str.casefold().eq("fail")
                mask &= ~fail
                break
    return mask


# =============================================================================
# FROZEN-AS-OF TSU RECONSTRUCTION
# =============================================================================
def calendar_ma(series: pd.Series, window: int = 5) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").rolling(
        window, center=True, min_periods=max(2, window // 2 + 1)
    ).mean()


def _fit_backcast_candidate(years: np.ndarray, values: np.ndarray, method: str,
                            prediction_years: np.ndarray) -> dict[str, Any]:
    """B policy: unconstrained linear/loglinear slopes, with output plausibility checks.

    Parameters are in kt (a), kt/year (linear b), or 1/year (exponential b).
    loglinear is the internal compatibility name for a*exp(b*x).
    A constant is the restricted linear candidate, with the original first-five mean.
    """
    years = np.asarray(years, float); values = np.asarray(values, float)
    xp_year = np.asarray(prediction_years, float)
    m = np.isfinite(years) & np.isfinite(values) & (values >= 0)
    x, y = years[m], values[m]
    result = {"status":"insufficient_fit_data", "prediction":None,
              "t0_year":math.nan, "a_kt":math.nan, "b":math.nan,
              "n_fit":int(len(y)), "fit_last_year":math.nan,
              "scale_kt":math.nan, "upper_kt":math.nan,
              "prediction_min_kt":math.nan,"prediction_max_kt":math.nan,
              "slope_bounds_applied":False}
    if len(y) < 3:
        return result
    x0 = float(x[0]); xx = x-x0; xp = xp_year-x0
    scale = max(float(np.median(y)),1.0)
    upper = max(float(np.max(y))*TSU_BACKCAST_MAX_MULTIPLIER,2.0*scale,1.0)
    result.update(t0_year=x0,fit_last_year=float(x[-1]),scale_kt=scale,upper_kt=upper)
    try:
        if method == "constant":
            a = float(np.mean(y[:min(5,len(y))])); b = 0.0
            pred = a+b*xp
        elif method == "linear":
            slope, _ = np.polyfit(xx,y,1)
            b = float(slope)
            a = float(np.mean(y-b*xx)); pred = a+b*xp
        elif method == "loglinear":
            ly = np.log(np.maximum(y,max(1e-6,0.001*scale)))
            slope, _ = np.polyfit(xx,ly,1)
            b = float(slope)
            intercept = float(np.mean(ly-b*xx)); a = float(np.exp(intercept))
            # Evaluate in logarithmic space; no growth-rate clipping.
            pred = np.exp(intercept+b*xp)
        else:
            raise ValueError(f"Unknown TSU backcast candidate: {method}")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError):
        result["status"] = "fit_failed"; return result
    pred = np.asarray(pred,float)
    result.update(a_kt=a,b=b)
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(pred).all()):
        result["status"]="nonfinite_prediction"; return result
    if len(pred):
        result.update(prediction_min_kt=float(pred.min()),prediction_max_kt=float(pred.max()))
    if np.any(pred < 0):
        result["status"]="negative_prediction"; return result
    if len(pred) and float(pred.max())>upper:
        result["status"]="above_upper_bound"; return result
    result.update(status="ok",prediction=pred)
    return result


def fit_backcast_method(years: np.ndarray, values: np.ndarray, method: str,
                        prediction_years: np.ndarray) -> np.ndarray | None:
    return _fit_backcast_candidate(years,values,method,prediction_years)["prediction"]


def _select_tsu_prehistory_B(seed: pd.Series, preyears: np.ndarray):
    """Select min unpenalized pseudo-WAPE among candidates feasible on BOTH intervals.

    Smoothing precedes the pseudo split, deliberately preserving the tested B policy.
    This is a reconstruction diagnostic, not independent validation.
    """
    methods=("constant","linear","loglinear")
    seed=pd.to_numeric(seed,errors="coerce")
    finite=seed.dropna()
    sm=calendar_ma(seed,5).dropna()
    validation_series=sm if len(sm)>=8 else finite
    hide=min(TSU_BACKTEST_HIDE,max(3,len(validation_series)//4))
    test=validation_series.iloc[:hide]
    train=validation_series.iloc[hide:hide+min(TSU_BACKTEST_FIT_YEARS,max(5,len(validation_series)-hide))]
    early=sm.iloc[:TSU_EXTRAP_FIT_YEARS]
    if len(early)<3: early=finite.iloc[:TSU_EXTRAP_FIT_YEARS]
    can_score=len(finite)>=10 and len(train)>=5 and len(test)>=2 and float(test.abs().sum())>0
    rows=[]; fits={}
    for method in methods:
        final=_fit_backcast_candidate(early.index.to_numpy(float),early.to_numpy(float),method,preyears)
        fits[method]=final
        short=_fit_backcast_candidate(train.index.to_numpy(float),train.to_numpy(float),method,test.index.to_numpy(float)) if can_score else {"status":"insufficient_backtest_data","prediction":None}
        pred=short["prediction"]
        wape=float(np.abs(pred-test.to_numpy(float)).sum()/test.abs().sum()) if pred is not None else math.nan
        eligible=bool(np.isfinite(wape) and final["status"]=="ok")
        rows.append(dict(method=method,pseudo_wape=wape,score=wape,eligible=eligible,
                         status="ok" if eligible else (short["status"] if not np.isfinite(wape) else final["status"]),
                         holdout_status=short["status"],full_extrapolation_status=final["status"],
                         holdout_n=len(test),holdout_first_year=int(test.index[0]) if len(test) else math.nan,
                         holdout_last_year=int(test.index[-1]) if len(test) else math.nan,
                         holdout_fit_n=len(train),holdout_fit_first_year=int(train.index[0]) if len(train) else math.nan,
                         holdout_fit_last_year=int(train.index[-1]) if len(train) else math.nan,
                         n_smoothed=len(sm),n_seed=len(finite),
                         prehistory_first_year=int(preyears[0]) if len(preyears) else math.nan,
                         prehistory_last_year=int(preyears[-1]) if len(preyears) else math.nan,
                         **{k:v for k,v in final.items() if k not in ("status","prediction")}))
    valid=[r for r in rows if r["eligible"]]
    # Exact ties only: stable candidate order constant, linear, loglinear.
    if not len(preyears):
        selected="not_needed"; prediction=np.array([]); reason="no_prehistory_gap"
    elif valid:
        selected=min(valid,key=lambda r:r["pseudo_wape"])["method"]
        prediction=fits[selected]["prediction"]; reason="minimum_feasible_WAPE"
    else:
        # Explicit exceptional policy only when no scored candidate exists.
        # No fallback preference between normally eligible models.
        selected="constant"; reason="no_scored_feasible_candidate_constant"
        prediction=fits[selected]["prediction"]
        if prediction is None:
            selected="constant_emergency"; reason="insufficient_fit_data_constant"
            value=float(early.iloc[0] if len(early) else finite.iloc[0])
            prediction=np.full(len(preyears),value)
            rows.append(dict(method=selected,pseudo_wape=math.nan,score=math.nan,eligible=False,
                             status=reason,full_extrapolation_status="ok",t0_year=float(finite.index[0]),
                             a_kt=value,b=0.,n_fit=1,prehistory_first_year=int(preyears[0]),
                             prehistory_last_year=int(preyears[-1])))
    for row in rows:
        row.update(selected=row["method"]==selected,selection_reason=reason,policy=TSU_PREHISTORY_POLICY)
    return selected,prediction,pd.DataFrame(rows)


def pseudo_backtest_methods(seed: pd.Series) -> tuple[str,pd.DataFrame]:
    """Compatibility wrapper, with full-interval feasibility included."""
    finite=seed.dropna()
    pre=np.arange(FIT_YEAR_MIN-MAX_LAG,int(finite.index.min())) if len(finite) else np.array([])
    method,_,diag=_select_tsu_prehistory_B(seed,pre)
    return method,diag


def junction_smooth_ratio(asu: pd.Series, direct: pd.Series, boundary_year: int, side: str, anchor_ratio: float) -> tuple[float, float, float, bool]:
    if not math.isfinite(anchor_ratio):
        return math.nan, math.nan, math.nan, False
    T = int(boundary_year)
    a = pd.to_numeric(asu, errors="coerce"); d = pd.to_numeric(direct, errors="coerce")
    def val(s: pd.Series, y: int) -> float:
        try: return numeric(s.loc[y])
        except Exception: return math.nan
    dT = val(d, T); aT = val(a, T)
    if not (math.isfinite(dT) and math.isfinite(aT) and aT > 0):
        return float(anchor_ratio), math.nan, math.nan, False
    local = [val(d, y) for y in range(T - TSU_JUNCTION_WINDOW, T + TSU_JUNCTION_WINDOW + 1)]
    sv = [abs(x) for x in local if math.isfinite(x) and x > 0]
    scale = max(float(np.median(sv)) if sv else abs(dT), 1.0)
    def objective(r: float) -> float:
        terms = [((r * aT - dT) / scale) ** 2]
        if side == "pre":
            a1, d1 = val(a, T - 1), val(d, T + 1)
            if math.isfinite(a1) and math.isfinite(d1):
                terms.append(TSU_JUNCTION_SLOPE_WEIGHT * ((r * (aT - a1) - (d1 - dT)) / scale) ** 2)
            a2 = val(a, T - 2)
            if math.isfinite(a1) and math.isfinite(a2):
                terms.append(0.35 * (((dT - r * a1) - r * (a1 - a2)) / scale) ** 2)
        elif side == "post":
            a1, d1 = val(a, T + 1), val(d, T - 1)
            if math.isfinite(a1) and math.isfinite(d1):
                terms.append(TSU_JUNCTION_SLOPE_WEIGHT * ((r * (a1 - aT) - (dT - d1)) / scale) ** 2)
            a2 = val(a, T + 2)
            if math.isfinite(a1) and math.isfinite(a2):
                terms.append(0.35 * (((r * a1 - dT) - r * (a2 - a1)) / scale) ** 2)
        else:
            raise ValueError(side)
        terms.append(TSU_JUNCTION_PRIOR_WEIGHT * ((r - anchor_ratio) / max(abs(anchor_ratio), 0.1)) ** 2)
        return float(np.sum(terms))
    lo = max(TSU_RATIO_MIN, (1 - TSU_JUNCTION_MAX_REL_ADJUSTMENT) * anchor_ratio)
    hi = min(TSU_RATIO_MAX, (1 + TSU_JUNCTION_MAX_REL_ADJUSTMENT) * anchor_ratio)
    if hi <= lo: lo, hi = TSU_RATIO_MIN, TSU_RATIO_MAX
    grid = np.linspace(lo, hi, TSU_JUNCTION_GRID_POINTS)
    vals = np.array([objective(float(r)) for r in grid])
    j = int(np.nanargmin(vals)); best = float(grid[j]); best_obj = float(vals[j]); base_obj = objective(anchor_ratio)
    if not math.isfinite(best_obj) or best_obj >= base_obj - 1e-10:
        return float(anchor_ratio), float(base_obj), float(base_obj), False
    return best, float(base_obj), best_obj, True


def compute_tsu_asu_ratio_table(series: dict[str, pd.DataFrame], as_of_year: int, exclude_identity_fail: bool = False) -> tuple[pd.DataFrame, float]:
    rows: list[dict[str, Any]] = []; country_medians: list[float] = []
    for country, g in sorted(series.items()):
        gg = g.drop_duplicates("year", keep="last").sort_values("year")
        gf = gg[gg["year"] <= int(as_of_year)]
        direct = gf["TSU"].where(direct_tsu_mask(gf, exclude_identity_fail))
        pair = pd.DataFrame({"tsu": direct, "asu": gf["ASU"], "year": gf["year"].to_numpy()}).dropna()
        pair = pair[(pair["asu"] > 0) & (pair["tsu"] >= 0)]
        rr = (pair["tsu"] / pair["asu"]).replace([np.inf, -np.inf], np.nan).dropna()
        rr = rr[(rr >= TSU_RATIO_MIN) & (rr <= TSU_RATIO_MAX)]
        cr = float(rr.median()) if len(rr) else math.nan
        if math.isfinite(cr): country_medians.append(cr)
        rows.append({
            "country": country, "as_of_year": int(as_of_year),
            "country_tsu_asu_ratio": cr,
            "country_tsu_asu_ratio_early5": float(rr.iloc[:min(5, len(rr))].median()) if len(rr) else math.nan,
            "country_tsu_asu_ratio_late5": float(rr.iloc[-min(5, len(rr)):].median()) if len(rr) else math.nan,
            "n_direct_tsu_points_asof": int(direct.notna().sum()),
            "n_direct_ratio_pairs": int(len(rr)),
        })
    if not country_medians:
        raise RuntimeError(f"No direct TSU/ASU ratio available by {as_of_year}")
    global_mean = float(np.mean(country_medians))
    out = pd.DataFrame(rows)
    out["global_mean_country_tsu_asu_ratio"] = global_mean
    out["ratio_used_for_asu"] = out["country_tsu_asu_ratio"].where(out["country_tsu_asu_ratio"].notna(), global_mean)
    return out, global_mean


def reconstruct_tsu_history(g: pd.DataFrame, country_ratio: float, global_ratio: float, ratio_n_pairs: int,
                            as_of_year: int, output_end_year: int, exclude_identity_fail: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    country = str(g["country"].iloc[0]) if len(g) else ""
    years = np.arange(FIT_YEAR_MIN - MAX_LAG, int(output_end_year) + 1, dtype=int)
    gg = g.drop_duplicates("year", keep="last").set_index("year").reindex(years)
    tsu = pd.to_numeric(gg["TSU"], errors="coerce"); asu = pd.to_numeric(gg["ASU"], errors="coerce")
    gr = gg.reset_index().rename(columns={"index": "year"})
    direct_all = tsu.where(direct_tsu_mask(gr, exclude_identity_fail).to_numpy(bool))
    fit_mask = years <= int(as_of_year)
    direct_fit = direct_all.where(fit_mask)

    pair = pd.DataFrame({"tsu": direct_fit, "asu": asu}).dropna()
    pair = pair[(pair["asu"] > 0) & (pair["tsu"] >= 0)]
    rr = (pair["tsu"] / pair["asu"]).replace([np.inf, -np.inf], np.nan).dropna()
    rr = rr[(rr >= TSU_RATIO_MIN) & (rr <= TSU_RATIO_MAX)].sort_index()
    use_country = len(rr) > 0

    ratio_series = pd.Series(np.nan, index=years, dtype=float)
    pre_base = pre_used = post_base = post_used = math.nan
    pre_obj0 = pre_obj1 = post_obj0 = post_obj1 = math.nan
    pre_adjusted = post_adjusted = False
    if use_country:
        ratio_series.loc[rr.index] = rr.to_numpy(float)
        train_ratio = ratio_series.loc[ratio_series.index <= as_of_year].interpolate(method="linear", limit_area="inside")
        ratio_series.loc[train_ratio.index] = train_ratio
        pre_base = float(rr.iloc[:min(5, len(rr))].median()); post_base = float(rr.iloc[-min(5, len(rr)):].median())
        first_r = int(rr.index.min()); last_r = int(rr.index.max())
        d_j = direct_all.copy(); d_j.loc[d_j.index > as_of_year] = np.nan
        a_j = asu.copy(); a_j.loc[a_j.index > as_of_year] = np.nan
        pre_used, pre_obj0, pre_obj1, pre_adjusted = junction_smooth_ratio(a_j, d_j, first_r, "pre", pre_base)
        post_used, post_obj0, post_obj1, post_adjusted = junction_smooth_ratio(a_j, d_j, last_r, "post", post_base)
        ratio_series.loc[ratio_series.index < first_r] = pre_used
        ratio_series.loc[(ratio_series.index > last_r) & (ratio_series.index <= as_of_year)] = post_used
        ratio_series.loc[ratio_series.index > as_of_year] = post_used
        ratio_series = ratio_series.ffill().bfill()
        ratio_source = "country_direct_overlap_asof_with_frozen_tails"
    else:
        ratio_series.loc[:] = float(global_ratio)
        pre_base = pre_used = post_base = post_used = float(global_ratio)
        ratio_source = "global_mean_asof_proxy"

    seed = pd.Series(np.nan, index=years, dtype=float); src = pd.Series("missing", index=years, dtype=object)
    m = direct_fit.notna(); seed.loc[m] = direct_fit.loc[m]; src.loc[m] = "direct_tsu"
    m = fit_mask & seed.isna() & asu.notna() & (asu >= 0)
    seed.loc[m] = asu.loc[m] * ratio_series.loc[m]; src.loc[m] = "asu_x_frozen_tsu_asu_ratio"
    m = fit_mask & seed.isna() & tsu.notna() & (tsu >= 0)
    seed.loc[m] = tsu.loc[m]; src.loc[m] = "existing_tsu_estimate_secondary"
    usable = seed.loc[fit_mask].dropna()
    if len(usable) < TSU_MIN_ANCHORS:
        return pd.DataFrame(), pd.DataFrame()
    first_year = int(usable.index.min()); last_fit = int(usable.index.max())

    filled = pd.Series(np.nan, index=years, dtype=float); source = pd.Series("missing", index=years, dtype=object)
    train_interp = seed.loc[years[fit_mask]].interpolate(method="linear", limit_area="inside")
    filled.loc[train_interp.index] = train_interp
    for yy in train_interp.index:
        if pd.notna(seed.loc[yy]): source.loc[yy] = src.loc[yy]
        elif pd.notna(train_interp.loc[yy]): source.loc[yy] = "internal_linear_interpolation_asof"

    preyears = years[years < first_year]
    selected_method, pred, method_diag = _select_tsu_prehistory_B(seed.loc[first_year:last_fit], preyears)
    if len(preyears):
        filled.loc[preyears] = pred; source.loc[preyears] = "prehistory_" + selected_method

    rem = fit_mask & filled.isna()
    if rem.any():
        fb = filled.loc[years[fit_mask]].ffill().bfill()
        for yy in fb.index:
            if pd.isna(filled.loc[yy]) and pd.notna(fb.loc[yy]):
                filled.loc[yy] = fb.loc[yy]; source.loc[yy] = "internal_nearest_fallback_asof"

    tail_level = float(usable.sort_index().iloc[-min(5, len(usable)):].mean())
    for yy in years[years > as_of_year]:
        if pd.notna(direct_all.loc[yy]):
            filled.loc[yy] = float(direct_all.loc[yy]); source.loc[yy] = "direct_tsu_holdout_input"
        elif pd.notna(asu.loc[yy]) and float(asu.loc[yy]) >= 0:
            filled.loc[yy] = float(asu.loc[yy]) * float(ratio_series.loc[yy]); source.loc[yy] = "asu_x_frozen_tsu_asu_ratio_holdout"
        elif pd.notna(tsu.loc[yy]) and float(tsu.loc[yy]) >= 0:
            filled.loc[yy] = float(tsu.loc[yy]); source.loc[yy] = "existing_tsu_estimate_holdout_secondary"
        else:
            filled.loc[yy] = tail_level; source.loc[yy] = "frozen_recent_tail_latest5_mean"
    if filled.isna().any():
        raise RuntimeError(f"TSU reconstruction left missing values: {country}, as_of={as_of_year}")

    out = pd.DataFrame({
        "country": country, "year": years,
        "tsu_original_kt": tsu.to_numpy(float), "asu_original_kt": asu.to_numpy(float),
        "tsu_direct_anchor_kt": direct_all.to_numpy(float), "tsu_model_input_kt": filled.to_numpy(float),
        "tsu_history_source": source.to_numpy(object), "as_of_year": int(as_of_year),
        "n_direct_tsu_points_asof": int(direct_fit.notna().sum()),
        "country_tsu_asu_ratio": float(rr.median()) if use_country else math.nan,
        "country_tsu_asu_ratio_early5": pre_base if use_country else math.nan,
        "country_tsu_asu_ratio_late5": post_base if use_country else math.nan,
        "junction_pre_ratio_used": pre_used if use_country else math.nan,
        "junction_post_ratio_used": post_used if use_country else math.nan,
        "junction_pre_adjusted": bool(pre_adjusted), "junction_post_adjusted": bool(post_adjusted),
        "junction_pre_objective_before": pre_obj0, "junction_pre_objective_after": pre_obj1,
        "junction_post_objective_before": post_obj0, "junction_post_objective_after": post_obj1,
        "global_mean_tsu_asu_ratio": float(global_ratio), "tsu_asu_ratio_source": ratio_source,
        "country_ratio_n_pairs": int(ratio_n_pairs), "selected_prehistory_method": selected_method,
        "first_usable_tsu_year": first_year, "last_training_usable_tsu_year": last_fit,
        "history_start_year": int(years.min()),
    })
    md = method_diag.copy(); md["country"] = country; md["as_of_year"] = int(as_of_year)
    md["selected_method_final"] = selected_method; md["n_direct_tsu_points_asof"] = int(direct_fit.notna().sum())
    return out, md


def reconstruct_all_tsu(series: dict[str, pd.DataFrame], ratio_table: pd.DataFrame, global_ratio: float,
                        as_of_year: int, output_end_year: int, exclude_identity_fail: bool = False) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    histories: dict[str, pd.DataFrame] = {}; frames = []; diags = []
    rmap = ratio_table.set_index("country")
    for country, g in series.items():
        if country in rmap.index:
            r = rmap.loc[country]; cr = numeric(r.get("country_tsu_asu_ratio", math.nan)); npair = int(r.get("n_direct_ratio_pairs", 0))
        else:
            cr = math.nan; npair = 0
        h, d = reconstruct_tsu_history(g, cr, global_ratio, npair, as_of_year, output_end_year, exclude_identity_fail)
        if h.empty: continue
        histories[country] = h; frames.append(h)
        if not d.empty: diags.append(d)
    return histories, (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), (pd.concat(diags, ignore_index=True) if diags else pd.DataFrame())


# =============================================================================
# CALIBRATION SAMPLE / CACHE
# =============================================================================
def build_kernel_calibration_table(series: dict[str, pd.DataFrame], as_of_year: int,
                                   exclude_identity_fail: bool = False) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    train_years = np.arange(FIT_YEAR_MIN, int(as_of_year) + 1)
    for country, g in series.items():
        g0 = g.drop_duplicates("year", keep="last").sort_values("year")
        direct_points = int(direct_tsu_mask(g0[g0["year"] <= as_of_year], exclude_identity_fail).sum())
        gg = g0.set_index("year").reindex(train_years)
        valid = gg["G"].notna() & gg["Q"].notna() & gg["fit_weight"].gt(0)
        n = int(valid.sum()); coverage = n / len(train_years) if len(train_years) else 0.0
        maxgap = max_missing_run((~valid).to_numpy(bool))
        recent = pd.to_numeric(gg.loc[max(FIT_YEAR_MIN, as_of_year - 4):as_of_year, "Q"], errors="coerce")
        recent_prod = float(recent.mean()) if recent.notna().any() else math.nan
        failfrac = 0.0
        if "route_identity_status" in gg.columns:
            comp = gg["route_identity_status"].isin(["pass", "warn", "fail"])
            failfrac = float((gg.loc[comp, "route_identity_status"] == "fail").mean()) if comp.any() else 0.0
        reasons = []
        if direct_points <= 0: reasons.append("no_direct_TSU_asof")
        minpts = min(CALIBRATION_MIN_TRAIN_POINTS, max(10, len(train_years) - 2))
        if n < minpts: reasons.append("too_few_train_points")
        if coverage < CALIBRATION_MIN_COVERAGE: reasons.append("low_coverage")
        if maxgap > CALIBRATION_MAX_CONSECUTIVE_GAP: reasons.append("long_internal_gap")
        if not math.isfinite(recent_prod) or recent_prod < CALIBRATION_MIN_RECENT_PRODUCTION_KT: reasons.append("small_recent_production")
        if failfrac > CALIBRATION_MAX_ROUTE_FAIL_FRACTION: reasons.append("route_identity_failures")
        rows.append({"country": country, "as_of_year": int(as_of_year), "direct_tsu_points_asof": direct_points,
                     "training_points": n, "coverage_fraction": coverage, "max_consecutive_missing": maxgap,
                     "recent_steel_production_kt": recent_prod, "route_fail_fraction": failfrac,
                     "eligible": len(reasons) == 0, "exclusion_reasons": "|".join(reasons)})
    out = pd.DataFrame(rows)
    if out.empty: return out
    if int(out["eligible"].sum()) < KERNEL_MIN_CALIBRATION_COUNTRIES:
        minpts = min(CALIBRATION_MIN_TRAIN_POINTS, max(10, len(train_years) - 2))
        basic = ((out["direct_tsu_points_asof"] > 0) & (out["training_points"] >= minpts)
                 & (out["coverage_fraction"] >= CALIBRATION_MIN_COVERAGE)
                 & (out["max_consecutive_missing"] <= CALIBRATION_MAX_CONSECUTIVE_GAP)
                 & (out["route_fail_fraction"] <= 0.25))
        out["eligible_relaxed"] = basic
    else:
        out["eligible_relaxed"] = out["eligible"]
    out["used_for_kernel"] = out["eligible_relaxed"] & (out["direct_tsu_points_asof"] > 0)
    out["used_for_kernel_update"] = out["used_for_kernel"]
    return out


def build_annual_cache(series: dict[str, pd.DataFrame], histories: dict[str, pd.DataFrame], countries: set[str],
                       train_end: int, holdout_end: int) -> dict[str, dict[str, np.ndarray]]:
    years = np.arange(FIT_YEAR_MIN, FIT_YEAR_MAX + 1, dtype=int)
    cache: dict[str, dict[str, np.ndarray]] = {}
    for c in sorted(countries & set(series) & set(histories)):
        g = series[c].drop_duplicates("year", keep="last").set_index("year").reindex(years)
        h = histories[c].set_index("year")
        Q = pd.to_numeric(g["Q"], errors="coerce").to_numpy(float)
        G = pd.to_numeric(g["G"], errors="coerce").to_numpy(float)
        W = pd.to_numeric(g["fit_weight"], errors="coerce").fillna(0).to_numpy(float)
        T = np.full((len(years), N_LAGS), np.nan, float)
        hs = pd.to_numeric(h["tsu_model_input_kt"], errors="coerce")
        for i, y in enumerate(years):
            vals = []
            ok = True
            for lag in range(MIN_LAG, MAX_LAG + 1):
                yy = int(y - lag)
                if yy not in hs.index or not math.isfinite(numeric(hs.loc[yy])):
                    ok = False; break
                vals.append(float(hs.loc[yy]))
            if ok: T[i, :] = vals
        train = (years <= int(train_end))
        test = (years >= int(train_end) + 1) & (years <= int(holdout_end))
        cache[c] = {"years": years.copy(), "Q": Q, "G": G, "W": W, "T": T,
                    "train": train, "test": test, "fit_mode": "annual"}
    return cache



# =============================================================================
# LOGNORMAL KERNELS
# Supports same-year prompt/fabrication response via lag 0.
# =============================================================================
def lognormal_mu_sigma(mean_years: float, std_years: float) -> tuple[float, float]:
    m = float(mean_years); s = float(std_years)
    if not (m > 0 and s > 0): raise ValueError((m, s))
    sigma2 = math.log1p((s / m) ** 2)
    sigma = math.sqrt(max(sigma2, 1e-14)); mu = math.log(m) - 0.5 * sigma2
    return mu, sigma


def lognormal_kernel(mean_years: float, std_years: float) -> np.ndarray:
    mu, sigma = lognormal_mu_sigma(mean_years, std_years)
    l = LAGS
    upper = ndtr((np.log(l + 0.5) - mu) / sigma)
    lower_edge = np.maximum(l - 0.5, 1e-8)
    lower = ndtr((np.log(lower_edge) - mu) / sigma)
    raw = np.maximum(upper - lower, 0.0)
    raw[l < MIN_LAG] = 0.0
    total = float(raw.sum())
    if total <= 1e-15:
        k = np.zeros(N_LAGS, float)
        idx = int(np.clip(round(mean_years), MIN_LAG, MAX_LAG)) - MIN_LAG
        k[idx] = 1.0
        return k
    return raw / total


def canonical_params(params: np.ndarray, K: int) -> np.ndarray:
    p = np.asarray(params, float).reshape(K, 2).copy()
    p[:, 0] = np.clip(p[:, 0], *MEAN_BOUNDS); p[:, 1] = np.clip(p[:, 1], *STD_BOUNDS)
    return p[np.argsort(p[:, 0], kind="mergesort")]


def kernels_from_params(params: np.ndarray, K: int) -> np.ndarray:
    p = canonical_params(params, K)
    return np.vstack([lognormal_kernel(m, s) for m, s in p])


def kernel_diagnostics(kernels: np.ndarray, params: np.ndarray) -> pd.DataFrame:
    p = canonical_params(params, len(kernels)); rows = []
    for j, (k, (m, s)) in enumerate(zip(kernels, p), 1):
        centroid = float(np.dot(LAGS, k)); var = float(np.dot((LAGS-centroid)**2, k))
        rows.append({"kernel": j, "mean_parameter_years": m, "std_parameter_years": s,
                     "discrete_centroid_years": centroid, "discrete_std_years": math.sqrt(max(var, 0)),
                     "mode_lag_years": int(LAGS[np.argmax(k)]), "mass_lag_0_1": float(k[:2].sum()), "mass_lag_0_3": float(k[:4].sum()),
                     "mass_lag_0_5": float(k[:6].sum()), "mass_lag_0_10": float(k[:11].sum())})
    return pd.DataFrame(rows)


def pairwise_kernel_table(kernels: np.ndarray) -> pd.DataFrame:
    rows = []
    for i in range(len(kernels)):
        for j in range(i+1, len(kernels)):
            a, b = kernels[i], kernels[j]
            rows.append({"kernel_a": i+1, "kernel_b": j+1, "TV_distance": kernel_tv(a,b),
                         "overlap": float(np.minimum(a,b).sum()),
                         "correlation": float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else math.nan})
    return pd.DataFrame(rows)


# =============================================================================
# EXACT PROFILED COUNTRY COEFFICIENTS
# =============================================================================
def solve_country_l1(q: np.ndarray, R: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray] | None:
    q = np.asarray(q, float); R = np.asarray(R, float); y = np.asarray(y, float); w = np.asarray(w, float)
    if R.ndim == 1: R = R[:, None]
    m = np.isfinite(q) & np.isfinite(y) & np.isfinite(w) & (w > 0) & np.isfinite(R).all(axis=1)
    if int(m.sum()) < MIN_TRAIN_POINTS: return None
    q, R, y, w = q[m], R[m], y[m], w[m]
    X = np.column_stack([q, R]); n, p = X.shape
    cvec = np.r_[np.zeros(p), w]; I = np.eye(n)
    A = np.vstack([np.c_[X, -I], np.c_[-X, -I]])
    b = np.r_[y, -y]
    row = np.zeros(p+n); row[1:p] = 1.0
    A = np.vstack([A, row]); b = np.r_[b, OLD_SCRAP_BETA_SUM_UPPER]
    bounds = [HOME_SCRAP_BOUNDS] + [(0.0, OLD_SCRAP_BETA_SUM_UPPER)] * R.shape[1] + [(0.0, None)] * n
    res = linprog(cvec, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success: return None
    z = np.asarray(res.x[:p], float); return float(z[0]), np.maximum(z[1:], 0.0)


def profiled_country_lp(kernels: np.ndarray, cache: dict[str, dict[str, np.ndarray]], names: list[str]) -> tuple[float, pd.DataFrame] | None:
    K = len(kernels); pcoef = 1 + K; blocks = []
    for c in names:
        d = cache[c]; Rall = d["T"] @ kernels.T
        m = np.asarray(d["train"], bool) & np.isfinite(d["Q"]) & np.isfinite(d["G"]) & np.isfinite(d["W"]) & (d["W"] > 0) & np.isfinite(Rall).all(axis=1)
        if int(m.sum()) < MIN_TRAIN_POINTS: return None
        q, R, y, w = d["Q"][m], Rall[m], d["G"][m], d["W"][m]
        den = float(np.sum(w * np.abs(y)))
        if den <= 1e-12: return None
        blocks.append({"country": c, "X": np.column_stack([q,R]), "y": y, "w": w, "den": den})
    if not blocks: return None
    C = len(blocks); ncoef = C*pcoef; nres = sum(len(b["y"]) for b in blocks); nvars = ncoef+nres
    A = lil_matrix((2*nres+C, nvars), dtype=float); bvec = np.zeros(2*nres+C, float); cvec = np.zeros(nvars, float)
    bounds: list[tuple[float|None,float|None]] = []
    for _ in range(C):
        bounds.append(HOME_SCRAP_BOUNDS); bounds.extend([(0.0, OLD_SCRAP_BETA_SUM_UPPER)]*K)
    bounds.extend([(0.0,None)]*nres)
    ro = 0; uo = 0
    for ci, b in enumerate(blocks):
        X, y, w, den = b["X"], b["y"], b["w"], b["den"]; n = len(y); co = ci*pcoef
        for ii in range(n):
            u = ncoef + uo + ii
            A[ro+ii, co:co+pcoef] = X[ii]; A[ro+ii, u] = -1; bvec[ro+ii] = y[ii]
            A[ro+n+ii, co:co+pcoef] = -X[ii]; A[ro+n+ii, u] = -1; bvec[ro+n+ii] = -y[ii]
            cvec[u] = w[ii] / den / C
        rr = 2*nres + ci; A[rr, co+1:co+pcoef] = 1.0; bvec[rr] = OLD_SCRAP_BETA_SUM_UPPER
        ro += 2*n; uo += n
    res = linprog(cvec, A_ub=A.tocsr(), b_ub=bvec, bounds=bounds, method="highs")
    if not res.success: return None
    rows = []
    for ci, b in enumerate(blocks):
        z = np.asarray(res.x[ci*pcoef:(ci+1)*pcoef], float)
        r = {"country": b["country"], "alpha_production": float(z[0])}
        for j in range(K): r[f"beta_kernel_{j+1}"] = float(max(z[j+1],0))
        rows.append(r)
    return float(res.fun), pd.DataFrame(rows)


def fit_params_all(kernels: np.ndarray, fit_cache: dict[str, dict[str, np.ndarray]], names: list[str], calibration: set[str]) -> pd.DataFrame:
    rows = []
    for c in names:
        d = fit_cache[c]; R = d["T"] @ kernels.T; m = np.asarray(d["train"], bool)
        sol = solve_country_l1(d["Q"][m], R[m], d["G"][m], d["W"][m])
        if sol is None: continue
        alpha, beta = sol; r = {"country": c, "alpha_production": alpha,
            "used_for_kernel_update": c in calibration, "fit_role": "kernel_calibration" if c in calibration else "post_kernel_coefficients"}
        for j,b in enumerate(beta,1): r[f"beta_kernel_{j}"] = float(b)
        rows.append(r)
    return pd.DataFrame(rows)


def score_countries(kernels: np.ndarray, cparams: pd.DataFrame, annual_cache: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    if cparams.empty: return pd.DataFrame()
    pmap = cparams.set_index("country").to_dict("index"); K = len(kernels); rows = []
    for c, d in annual_cache.items():
        if c not in pmap: continue
        r = pmap[c]; beta = np.array([numeric(r.get(f"beta_kernel_{j}",0)) for j in range(1,K+1)])
        pred = float(r["alpha_production"])*d["Q"] + (d["T"] @ kernels.T) @ beta
        row = {"country": c, "used_for_kernel_update": bool(r.get("used_for_kernel_update",False)), "fit_role": r.get("fit_role","")}
        for label, mask in (("train",d["train"]),("holdout",d["test"])):
            m = np.asarray(mask,bool)&np.isfinite(d["G"])&np.isfinite(pred)&np.isfinite(d["W"])&(d["W"]>0)
            n=int(m.sum()); ae=float(np.sum(d["W"][m]*np.abs(d["G"][m]-pred[m]))) if n else 0.0; ao=float(np.sum(d["W"][m]*np.abs(d["G"][m]))) if n else 0.0
            wa=ae/ao if ao>1e-12 else math.nan
            if label=="holdout" and n<MIN_HOLDOUT_POINTS: wa=math.nan
            row.update({f"{label}_n":n,f"{label}_abs_error":ae,f"{label}_abs_observed":ao,f"{label}_wape":wa})
        rows.append(row)
    return pd.DataFrame(rows)


def score_summary(scores: pd.DataFrame, objective: float = math.nan) -> dict[str, float]:
    if scores.empty: return {"objective":objective,"mean_country_holdout_wape":math.nan,"median_country_holdout_wape":math.nan,"pooled_holdout_wape":math.nan,"n_countries":0}
    ho=scores["holdout_wape"].dropna(); den=float(scores["holdout_abs_observed"].sum())
    return {"objective":objective,"mean_country_holdout_wape":float(ho.mean()) if len(ho) else math.nan,
            "median_country_holdout_wape":float(ho.median()) if len(ho) else math.nan,
            "pooled_holdout_wape":float(scores["holdout_abs_error"].sum())/den if den>0 else math.nan,
            "n_countries":int(scores.loc[scores["holdout_wape"].notna(),"country"].nunique())}


def prediction_table(kernels: np.ndarray, cparams: pd.DataFrame, annual_cache: dict[str, dict[str,np.ndarray]], method_id: str) -> pd.DataFrame:
    if cparams.empty: return pd.DataFrame()
    pmap=cparams.set_index("country").to_dict("index"); K=len(kernels); rows=[]
    for c,d in annual_cache.items():
        if c not in pmap: continue
        r=pmap[c]; beta=np.array([numeric(r.get(f"beta_kernel_{j}",0)) for j in range(1,K+1)])
        R=d["T"]@kernels.T; pred=float(r["alpha_production"])*d["Q"]+R@beta
        for i,y in enumerate(d["years"]):
            if not d["test"][i]: continue
            row={"candidate_id":method_id,"country":c,"year":int(y),"observed_G_kt":numeric(d["G"][i]),"predicted_G_kt":numeric(pred[i]),"alpha_production":numeric(r["alpha_production"])}
            for j in range(K): row[f"kernel_{j+1}_component_kt"]=numeric(R[i,j]*beta[j])
            rows.append(row)
    return pd.DataFrame(rows)



def baseline_country_predictions(series:dict[str,pd.DataFrame],countries:list[str],train_end:int,hold_start:int,hold_end:int)->tuple[pd.DataFrame,pd.DataFrame]:
    pred_rows=[]; score_rows=[]
    for method in ("last_value","last5_linear"):
        for c in countries:
            g=series[c].drop_duplicates("year",keep="last").sort_values("year")
            train=g[(g.year>=FIT_YEAR_MIN)&(g.year<=train_end)&g.G.notna()&g.fit_weight.gt(0)].copy()
            hold=g[(g.year>=hold_start)&(g.year<=hold_end)].copy()
            if train.empty: continue
            if method=="last_value":
                last=train.iloc[-1]; intercept=float(last.G); slope=0.0; source_year=int(last.year)
                pred=np.full(len(hold),intercept,float); nfit=1
            else:
                tail=train[(train.year>=train_end-4)&(train.year<=train_end)].dropna(subset=["G"])
                if len(tail)<3: continue
                slope,intercept=np.polyfit(tail.year.to_numpy(float),tail.G.to_numpy(float),1); source_year=int(tail.year.max()); nfit=len(tail)
                pred=np.maximum(intercept+slope*hold.year.to_numpy(float),0.0)
            for (idx,r),pp in zip(hold.iterrows(),pred):
                pred_rows.append({"candidate_id":method,"optimizer_family":"baseline","fit_mode":"annual_raw","K":0,
                                  "country":c,"year":int(r.year),"observed_G_kt":numeric(r.G),"predicted_G_kt":float(pp),
                                  "baseline_slope_kt_per_year":float(slope),"last_training_value_year":source_year,"baseline_fit_points":nfit})
            o=hold.G.to_numpy(float); w=hold.fit_weight.to_numpy(float); p=np.asarray(pred,float)
            m=np.isfinite(o)&np.isfinite(p)&np.isfinite(w)&(w>0); n=int(m.sum()); ae=float(np.sum(w[m]*np.abs(o[m]-p[m]))) if n else 0; ao=float(np.sum(w[m]*np.abs(o[m]))) if n else 0
            wa=ae/ao if ao>0 and n>=MIN_HOLDOUT_POINTS else math.nan
            score_rows.append({"candidate_id":method,"optimizer_family":"baseline","fit_mode":"annual_raw","K":0,"country":c,
                               "holdout_n":n,"holdout_abs_error":ae,"holdout_abs_observed":ao,"holdout_wape":wa,
                               "baseline_slope_kt_per_year":float(slope),"last_training_value_year":source_year,"baseline_fit_points":nfit})
    return pd.DataFrame(pred_rows),pd.DataFrame(score_rows)


# =============================================================================
# FOLD BENCHMARK / SELECTION
# =============================================================================
def prepare_fold(series,train_end,hold_end,exclude_identity_fail=False):
    ratio,global_ratio=compute_tsu_asu_ratio_table(series,train_end,exclude_identity_fail)
    histories,hdf,tdiag=reconstruct_all_tsu(series,ratio,global_ratio,train_end,hold_end,exclude_identity_fail)
    calibration=build_kernel_calibration_table(series,train_end,exclude_identity_fail)
    cal_names=sorted(set(calibration.loc[calibration.used_for_kernel,"country"].astype(str)) & set(histories))
    if len(cal_names)<5: raise RuntimeError(f"Too few kernel countries at cutoff {train_end}: {len(cal_names)}")
    annual=build_annual_cache(series,histories,set(cal_names),train_end,hold_end)
    return {"ratio":ratio,"global_ratio":global_ratio,"histories":histories,"history_df":hdf,"tsu_diag":tdiag,
            "calibration":calibration,"names":cal_names,"annual":annual}




# =============================================================================
# PROFILED NONLINEAR OBJECTIVE
# =============================================================================
def profiled_objective(params: np.ndarray, K: int, cache: dict[str, dict[str, np.ndarray]], names: list[str], memo: dict[tuple[float, ...], float] | None = None) -> float:
    p = canonical_params(params, K)
    key = tuple(np.round(p.ravel(), 5))
    if memo is not None and key in memo:
        return memo[key]
    prof = profiled_country_lp(kernels_from_params(p, K), cache, names)
    val = float(prof[0]) if prof is not None else 1e6
    if memo is not None:
        memo[key] = val
    return val


# =============================================================================
# ANNUAL-ONLY JOINT OPTIMIZATION FOR K = 1, 2, 3, 4
# =============================================================================
def annual_candidate_id(K: int) -> str:
    return f"joint__annual__K{int(K)}"


def _kernel_bounds(K: int):
    b = []
    for _ in range(K):
        b.extend([MEAN_BOUNDS, STD_BOUNDS])
    return b


def _map_unit_to_params(u: np.ndarray, K: int) -> np.ndarray:
    u = np.asarray(u, float).reshape(K, 2)
    p = np.empty_like(u)
    p[:, 0] = MEAN_BOUNDS[0] + u[:, 0] * (MEAN_BOUNDS[1] - MEAN_BOUNDS[0])
    p[:, 1] = STD_BOUNDS[0] + u[:, 1] * (STD_BOUNDS[1] - STD_BOUNDS[0])
    return canonical_params(p, K)


def _warm_expansion_seeds(prev_params: np.ndarray | None, K: int) -> list[np.ndarray]:
    if prev_params is None or K <= 1:
        return []
    prev = canonical_params(prev_params, K - 1)
    existing = prev[:, 0]
    candidates = [(2.5, 2.5), (7.5, 3.5), (12.0, 5.0), (22.0, 7.0), (30.0, 5.0), (34.0, 3.0)]
    ranked = sorted(candidates, key=lambda z: -float(np.min(np.abs(existing - z[0]))))
    return [canonical_params(np.vstack([prev, [m, s]]), K) for m, s in ranked[:5]]


def make_screen_pool(K: int, n_points: int, seed: int, prev_best: np.ndarray | None) -> list[dict[str, Any]]:
    """Create a broad deterministic candidate pool before local refinement."""
    starts: list[dict[str, Any]] = []
    if K == 1:
        anchors = [
            np.array([[2.5, 2.5]]),
            np.array([[9.0, 4.5]]),
            np.array([[18.0, 8.0]]),
            np.array([[28.0, 5.0]]),
            np.array([[34.0, 2.5]]),
        ]
        for p in anchors:
            starts.append({"start_type": "anchor", "params": canonical_params(p, K)})
    else:
        for p in _warm_expansion_seeds(prev_best, K):
            starts.append({"start_type": "warm_expand", "params": p})

    need = max(int(n_points) - len(starts), 0)
    if need:
        m = int(math.ceil(math.log2(max(need, 1))))
        sampler = qmc.Sobol(d=2 * K, scramble=True, seed=int(seed + 97 * K))
        pts = sampler.random_base2(m=m)[:need]
        for u in pts:
            starts.append({"start_type": "sobol_screen", "params": _map_unit_to_params(u, K)})

    uniq: list[dict[str, Any]] = []
    seen = set()
    for st in starts:
        p = canonical_params(st["params"], K)
        key = tuple(np.round(p.ravel(), 4))
        if key in seen:
            continue
        seen.add(key)
        uniq.append({"start_type": st["start_type"], "params": p})
    return uniq[:int(n_points)]


def _normalized_param_distance(a: np.ndarray, b: np.ndarray, K: int) -> float:
    aa = canonical_params(a, K).ravel()
    bb = canonical_params(b, K).ravel()
    scale = np.tile(
        [MEAN_BOUNDS[1] - MEAN_BOUNDS[0], STD_BOUNDS[1] - STD_BOUNDS[0]],
        K,
    )
    z = (aa - bb) / np.maximum(scale, 1e-12)
    return float(np.sqrt(np.mean(z * z)))


def screen_start_pool(
    K: int,
    fit_cache: dict[str, dict[str, np.ndarray]],
    names: list[str],
    pool: list[dict[str, Any]],
    n_refine: int,
    memo: dict[tuple[float, ...], float],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Evaluate many cheap starts once, then keep good and diverse starts."""
    rows = []
    scored = []
    t0 = time.time()
    for i, st in enumerate(pool):
        f = profiled_objective(st["params"], K, fit_cache, names, memo)
        rec = {
            "pool_index": i,
            "start_type": st["start_type"],
            "objective": float(f),
            "params": canonical_params(st["params"], K),
        }
        scored.append(rec)
        rows.append({
            "restart": -1,
            "stage": "screen",
            "start_type": st["start_type"],
            "screen_index": i,
            "objective": float(f),
            "success": True,
            "nfev": 1,
            "nit": 0,
            "elapsed_s": math.nan,
            "params_json": json.dumps(rec["params"].tolist()),
            "message": "single profiled-objective screening evaluation",
        })
    scored.sort(key=lambda x: (x["objective"], x["pool_index"]))

    selected: list[dict[str, Any]] = []
    for rec in scored:
        if not selected:
            selected.append(rec)
        else:
            mind = min(_normalized_param_distance(rec["params"], s["params"], K) for s in selected)
            if mind >= SCREEN_DIVERSITY_MIN:
                selected.append(rec)
        if len(selected) >= int(n_refine):
            break
    if len(selected) < int(n_refine):
        chosen = {x["pool_index"] for x in selected}
        for rec in scored:
            if rec["pool_index"] not in chosen:
                selected.append(rec)
                chosen.add(rec["pool_index"])
            if len(selected) >= int(n_refine):
                break

    elapsed = time.time() - t0
    print(
        f"    screen: {len(pool)} points in {elapsed:.1f}s; "
        f"best={scored[0]['objective']:.5f}; refining {len(selected)} diverse starts"
    )
    return selected, pd.DataFrame(rows)


def optimize_one_start(
    K: int,
    fit_cache: dict[str, dict[str, np.ndarray]],
    names: list[str],
    p0: np.ndarray,
    maxfev: int,
    maxiter: int,
    xtol: float,
    ftol: float,
    memo: dict[tuple[float, ...], float],
) -> dict[str, Any]:
    def obj(x):
        return profiled_objective(np.asarray(x, float), K, fit_cache, names, memo)

    t0 = time.time()
    res = minimize(
        obj,
        canonical_params(p0, K).ravel(),
        method="Powell",
        bounds=_kernel_bounds(K),
        options={
            "maxfev": int(maxfev),
            "maxiter": int(maxiter),
            "xtol": float(xtol),
            "ftol": float(ftol),
            "disp": False,
        },
    )
    p = canonical_params(np.asarray(res.x, float), K)
    f = profiled_objective(p, K, fit_cache, names, memo)
    return {
        "objective": float(f),
        "params": p,
        "kernels": kernels_from_params(p, K),
        "success": bool(res.success),
        "message": str(res.message),
        "nfev": int(getattr(res, "nfev", -1)),
        "nit": int(getattr(res, "nit", -1)),
        "elapsed_s": float(time.time() - t0),
    }


def fit_annual_K(
    K: int,
    annual_cache: dict[str, dict[str, np.ndarray]],
    names: list[str],
    n_refine_starts: int,
    screen_points: int,
    base_maxfev: int,
    prev_best: np.ndarray | None,
    seed: int,
    label: str,
) -> dict[str, Any]:
    pool = make_screen_pool(K, int(screen_points), seed, prev_best)
    memo: dict[tuple[float, ...], float] = {}
    screened, screen_trace = screen_start_pool(
        K, annual_cache, names, pool, int(n_refine_starts), memo
    )
    rows: list[dict[str, Any]] = screen_trace.to_dict("records")
    endpoint_by_restart: dict[int, dict[str, Any]] = {}

    print(
        f"[{label}] K={K}: screen={len(pool)}, Powell starts={len(screened)}, "
        f"maxfev={base_maxfev}"
    )
    for r, st in enumerate(screened):
        out = optimize_one_start(
            K, annual_cache, names, st["params"], base_maxfev, MAXITER_BY_K[K],
            POWELL_XTOL, POWELL_FTOL, memo,
        )
        endpoint_by_restart[r] = out
        print(
            f"    refine {r+1:02d}/{len(screened):02d} {st['start_type']:<12} "
            f"screen={st['objective']:.5f} -> obj={out['objective']:.5f} "
            f"success={out['success']} nfev={out['nfev']} time={out['elapsed_s']:.1f}s"
        )
        rows.append({
            "restart": r,
            "stage": "base",
            "start_type": st["start_type"],
            "screen_index": st["pool_index"],
            "screen_objective": st["objective"],
            "objective": out["objective"],
            "success": out["success"],
            "nfev": out["nfev"],
            "nit": out["nit"],
            "elapsed_s": out["elapsed_s"],
            "params_json": json.dumps(out["params"].tolist()),
            "message": out["message"],
        })

    order = sorted(endpoint_by_restart, key=lambda r: endpoint_by_restart[r]["objective"])
    polish_n = min(POLISH_TOP_N_BY_K[K], len(order))
    for r in order[:polish_n]:
        base = endpoint_by_restart[r]
        polished = optimize_one_start(
            K, annual_cache, names, base["params"], POLISH_MAXFEV_BY_K[K],
            POLISH_MAXITER_BY_K[K], POLISH_XTOL, POLISH_FTOL, memo,
        )
        if polished["objective"] <= base["objective"] + 1e-10:
            endpoint_by_restart[r] = polished
        print(
            f"    polish r={r:02d} obj={polished['objective']:.5f} "
            f"success={polished['success']} nfev={polished['nfev']} time={polished['elapsed_s']:.1f}s"
        )
        rows.append({
            "restart": r,
            "stage": "polish",
            "start_type": "polish_from_best",
            "screen_index": math.nan,
            "screen_objective": math.nan,
            "objective": polished["objective"],
            "success": polished["success"],
            "nfev": polished["nfev"],
            "nit": polished["nit"],
            "elapsed_s": polished["elapsed_s"],
            "params_json": json.dumps(polished["params"].tolist()),
            "message": polished["message"],
        })

    # Only the best endpoint gets a deeper retry if it terminated by budget.
    best_r_now = min(endpoint_by_restart, key=lambda rr: endpoint_by_restart[rr]["objective"])
    if not endpoint_by_restart[best_r_now]["success"]:
        base = endpoint_by_restart[best_r_now]
        deep = optimize_one_start(
            K, annual_cache, names, base["params"], int(1.5 * POLISH_MAXFEV_BY_K[K]),
            int(1.5 * POLISH_MAXITER_BY_K[K]), POLISH_XTOL, POLISH_FTOL, memo,
        )
        if deep["objective"] <= base["objective"] + 1e-10:
            endpoint_by_restart[best_r_now] = deep
        rows.append({
            "restart": best_r_now,
            "stage": "deep_polish",
            "start_type": "adaptive_deep_polish",
            "screen_index": math.nan,
            "screen_objective": math.nan,
            "objective": deep["objective"],
            "success": deep["success"],
            "nfev": deep["nfev"],
            "nit": deep["nit"],
            "elapsed_s": deep["elapsed_s"],
            "params_json": json.dumps(deep["params"].tolist()),
            "message": deep["message"],
        })
        print(
            f"    deep-polish r={best_r_now:02d} obj={deep['objective']:.5f} "
            f"success={deep['success']} nfev={deep['nfev']} time={deep['elapsed_s']:.1f}s"
        )

    endpoint_rows = []
    for r in sorted(endpoint_by_restart):
        out = endpoint_by_restart[r]
        cp = fit_params_all(out["kernels"], annual_cache, names, set(names))
        sc = score_countries(out["kernels"], cp, annual_cache)
        met = score_summary(sc, out["objective"])
        endpoint_rows.append({
            "restart": r,
            "objective": out["objective"],
            "success": out["success"],
            "nfev": out["nfev"],
            "nit": out["nit"],
            "elapsed_s": out["elapsed_s"],
            "params_json": json.dumps(out["params"].tolist()),
            **met,
        })
        out["country_params"] = cp
        out["scores"] = sc
        out["metrics"] = met

    endpoint_df = pd.DataFrame(endpoint_rows).sort_values(["objective", "restart"]).reset_index(drop=True)
    best_restart = int(endpoint_df.iloc[0]["restart"])
    best = endpoint_by_restart[best_restart]

    gaps = endpoint_df["objective"] - float(endpoint_df.iloc[0]["objective"])
    accepted = endpoint_df.loc[gaps <= NEAR_OPTIMAL_OBJECTIVE_ABS + 1e-12, "restart"].astype(int).tolist()
    if len(accepted) < MIN_ENSEMBLE_ENDPOINTS:
        accepted = endpoint_df.head(min(MIN_ENSEMBLE_ENDPOINTS, len(endpoint_df)))["restart"].astype(int).tolist()

    ref = best["kernels"]
    aligned = []
    ensemble_rows = []
    for r in accepted:
        out = endpoint_by_restart[r]
        order_to_ref, mean_tv, max_tv = align_kernel_sets(ref, out["kernels"])
        kal = out["kernels"][order_to_ref]
        aligned.append(kal)
        ensemble_rows.append({
            "restart": r,
            "objective": out["objective"],
            "objective_gap": out["objective"] - best["objective"],
            "success": out["success"],
            "mean_TV_to_best": mean_tv,
            "max_TV_to_best": max_tv,
            "holdout_wape": out["metrics"]["mean_country_holdout_wape"],
        })
    A = np.stack(aligned, axis=0)
    kernel_mean = np.mean(A, axis=0)
    kernel_median = np.median(A, axis=0)
    kernel_p10 = np.quantile(A, 0.10, axis=0)
    kernel_p90 = np.quantile(A, 0.90, axis=0)

    band_rows = []
    for j in range(K):
        for li, lag in enumerate(LAGS.astype(int)):
            band_rows.append({
                "K": K,
                "kernel": j + 1,
                "lag": int(lag),
                "weight_mean": float(kernel_mean[j, li]),
                "weight_median": float(kernel_median[j, li]),
                "weight_p10": float(kernel_p10[j, li]),
                "weight_p90": float(kernel_p90[j, li]),
            })

    return {
        "K": K,
        "best_restart": best_restart,
        "best": best,
        "endpoints": endpoint_by_restart,
        "endpoint_summary": endpoint_df,
        "trace": pd.DataFrame(rows),
        "ensemble_restarts": accepted,
        "ensemble_summary": pd.DataFrame(ensemble_rows),
        "kernel_bands": pd.DataFrame(band_rows),
        "ensemble_mean_kernels": kernel_mean,
    }


# =============================================================================
# CV AGGREGATION / BOOTSTRAP MODEL SELECTION
# =============================================================================
def _paired_country_matrix(country_scores: pd.DataFrame) -> pd.DataFrame:
    d = country_scores.copy()
    p = d.pivot_table(index=["country", "fold"], columns="K", values="holdout_wape", aggfunc="first")
    p = p.dropna(subset=list(K_CANDIDATES), how="any")
    if p.empty:
        raise RuntimeError("No complete paired country-fold WAPE rows across K=1,2,3")
    cm = p.groupby(level="country").mean()
    return cm


def cluster_bootstrap_K(country_scores: pd.DataFrame, reps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cm = _paired_country_matrix(country_scores)
    countries = cm.index.to_numpy()
    vals = cm[list(K_CANDIDATES)].to_numpy(float)
    rng = np.random.default_rng(seed)
    boot = np.empty((reps, len(K_CANDIDATES)), float)
    for b in range(reps):
        ix = rng.integers(0, len(countries), size=len(countries))
        boot[b] = np.nanmean(vals[ix, :], axis=0)

    rows = []
    for j, K in enumerate(K_CANDIDATES):
        x = boot[:, j]
        rows.append({
            "K": K,
            "paired_country_mean_wape": float(np.nanmean(vals[:, j])),
            "bootstrap_se": float(np.nanstd(x, ddof=1)),
            "bootstrap_ci_low": float(np.nanquantile(x, 0.025)),
            "bootstrap_ci_high": float(np.nanquantile(x, 0.975)),
            "n_paired_countries": int(len(countries)),
        })
    summary = pd.DataFrame(rows)

    pair_rows = []
    for ka, kb in combinations(K_CANDIDATES, 2):
        ia = K_CANDIDATES.index(ka); ib = K_CANDIDATES.index(kb)
        delta = boot[:, ib] - boot[:, ia]  # negative => more complex Kb is better
        pair_rows.append({
            "comparison": f"K{kb}-K{ka}",
            "K_simple": int(ka),
            "K_complex": int(kb),
            "adjacent_K": bool(int(kb) == int(ka) + 1),
            "delta_wape": float(summary.loc[summary.K == kb, "paired_country_mean_wape"].iloc[0] - summary.loc[summary.K == ka, "paired_country_mean_wape"].iloc[0]),
            "ci_low": float(np.nanquantile(delta, 0.025)),
            "ci_high": float(np.nanquantile(delta, 0.975)),
            "prob_more_complex_better": float(np.mean(delta < 0)),
        })
    pairwise = pd.DataFrame(pair_rows)

    best_counts = {K: 0 for K in K_CANDIDATES}
    for row in boot:
        best_counts[K_CANDIDATES[int(np.nanargmin(row))]] += 1
    win = pd.DataFrame({"K": list(best_counts), "bootstrap_best_frequency": [best_counts[k] / reps for k in best_counts]})
    return summary, pairwise, win


def choose_K_one_se(bootstrap_summary: pd.DataFrame) -> pd.DataFrame:
    s = bootstrap_summary.sort_values("K").copy()
    best_row = s.loc[s["paired_country_mean_wape"].idxmin()]
    best_K = int(best_row["K"])
    threshold = float(best_row["paired_country_mean_wape"] + best_row["bootstrap_se"])
    eligible = s.loc[s["paired_country_mean_wape"] <= threshold + 1e-12, "K"].astype(int).tolist()
    selected_K = min(eligible)
    return pd.DataFrame([{
        "selection_metric": "paired macro mean-country chronological-CV WAPE",
        "selection_rule": "one-standard-error rule; choose smallest K within one bootstrap SE of best K",
        "best_accuracy_K": best_K,
        "best_accuracy_wape": float(best_row["paired_country_mean_wape"]),
        "best_accuracy_bootstrap_se": float(best_row["bootstrap_se"]),
        "one_se_threshold": threshold,
        "eligible_K": ",".join(map(str, eligible)),
        "selected_K": selected_K,
    }])


def aggregate_candidate_summary(country_scores: pd.DataFrame, fold_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for K in K_CANDIDATES:
        d = country_scores[country_scores.K == K]
        ho = d.holdout_wape.dropna()
        den = float(d.holdout_abs_observed.sum())
        fs = fold_summary[fold_summary.K == K].sort_values("fold")
        vals = fs.mean_country_holdout_wape.dropna().to_numpy(float)
        rows.append({
            "K": K,
            "candidate_id": annual_candidate_id(K),
            "mean_country_fold_wape": float(ho.mean()) if len(ho) else math.nan,
            "median_country_fold_wape": float(ho.median()) if len(ho) else math.nan,
            "pooled_wape": float(d.holdout_abs_error.sum()) / den if den > 0 else math.nan,
            "fold_performance_gap": float(np.ptp(vals)) if len(vals) >= 2 else math.nan,
            "n_country_fold_scores": int(len(ho)),
        })
    return pd.DataFrame(rows)


def crossfold_kernel_stability(fold_results: dict[tuple[str, int], dict[str, Any]]) -> pd.DataFrame:
    f1 = MODEL_SELECTION_FOLDS[0][0]
    f2 = MODEL_SELECTION_FOLDS[1][0]
    rows = []
    for K in K_CANDIDATES:
        a = fold_results[(f1, K)]["ensemble_mean_kernels"]
        b = fold_results[(f2, K)]["ensemble_mean_kernels"]
        order, mtv, xtv = align_kernel_sets(a, b)
        b2 = b[order]
        row = {"K": K, "mean_kernel_TV": mtv, "max_kernel_TV": xtv}
        for j in range(K):
            row[f"kernel_{j+1}_TV"] = kernel_tv(a[j], b2[j])
            row[f"kernel_{j+1}_overlap"] = float(np.minimum(a[j], b2[j]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# FINAL COEFFICIENT / PREDICTION UTILITIES
# =============================================================================
def full_country_year_predictions(result: dict[str, Any], annual_cache: dict[str, dict[str, np.ndarray]], candidate: str) -> pd.DataFrame:
    K = result["K"]
    best = result["best"]
    cp = best["country_params"]
    if cp.empty:
        return pd.DataFrame()
    pmap = cp.set_index("country").to_dict("index")
    rows = []
    for c, d in annual_cache.items():
        if c not in pmap:
            continue
        r = pmap[c]
        beta = np.array([numeric(r.get(f"beta_kernel_{j}", 0.0)) for j in range(1, K + 1)])
        R = d["T"] @ best["kernels"].T
        qcomp = float(r["alpha_production"]) * d["Q"]
        comps = R * beta[None, :]
        pred = qcomp + np.sum(comps, axis=1)
        for i, y in enumerate(d["years"]):
            if not (FIT_YEAR_MIN <= int(y) <= FIT_YEAR_MAX):
                continue
            row = {
                "candidate_id": candidate, "country": c, "year": int(y),
                "observed_G_kt": numeric(d["G"][i]), "predicted_G_kt": numeric(pred[i]),
                "Q_kt": numeric(d["Q"][i]),
                "Q_component_kt": numeric(qcomp[i]),
                "is_training": bool(d["train"][i]), "is_holdout": bool(d["test"][i]),
                "alpha_production": numeric(r["alpha_production"]),
            }
            for j in range(K):
                row[f"kernel_{j+1}_release_pool_kt"] = numeric(R[i, j])
                row[f"kernel_{j+1}_component_kt"] = numeric(comps[i, j])
                row[f"beta_kernel_{j+1}"] = numeric(beta[j])
            rows.append(row)
    return pd.DataFrame(rows)


def selected_beta_distribution(result: dict[str, Any], annual_cache: dict[str, dict[str, np.ndarray]], names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    K = result["K"]
    ref = result["best"]["kernels"]
    rows = []
    for r in result["ensemble_restarts"]:
        out = result["endpoints"][r]
        order, _, _ = align_kernel_sets(ref, out["kernels"])
        cp = fit_params_all(out["kernels"], annual_cache, names, set(names))
        if cp.empty:
            continue
        inv = np.asarray(order, int)  # reference kernel j <- current kernel order[j]
        for _, rr in cp.iterrows():
            row = {"country": rr["country"], "restart": int(r), "alpha_production": numeric(rr["alpha_production"])}
            current_beta = np.array([numeric(rr.get(f"beta_kernel_{j}", 0.0)) for j in range(1, K + 1)])
            aligned_beta = current_beta[inv]
            for j in range(K):
                row[f"beta_kernel_{j+1}"] = float(aligned_beta[j])
            rows.append(row)
    all_df = pd.DataFrame(rows)
    if all_df.empty:
        return all_df, pd.DataFrame()
    summary_rows = []
    cols = ["alpha_production"] + [f"beta_kernel_{j}" for j in range(1, K + 1)]
    for c, g in all_df.groupby("country"):
        row = {"country": c, "n_restart": int(g.restart.nunique())}
        for col in cols:
            x = pd.to_numeric(g[col], errors="coerce").dropna().to_numpy(float)
            row[f"{col}_median"] = float(np.median(x)) if len(x) else math.nan
            row[f"{col}_p10"] = float(np.quantile(x, 0.10)) if len(x) else math.nan
            row[f"{col}_p90"] = float(np.quantile(x, 0.90)) if len(x) else math.nan
            row[f"{col}_nonzero_frequency"] = float(np.mean(x > 1e-8)) if len(x) else math.nan
        summary_rows.append(row)
    return all_df, pd.DataFrame(summary_rows).sort_values("country").reset_index(drop=True)



# =============================================================================
# K=3 REPORTING MODEL AND CHINA COEFFICIENT-DRIFT DIAGNOSTICS
# =============================================================================
def predictions_from_fixed_kernels(
    kernels: np.ndarray,
    cparams: pd.DataFrame,
    annual_cache: dict[str, dict[str, np.ndarray]],
    candidate: str,
) -> pd.DataFrame:
    K = len(kernels)
    if cparams.empty:
        return pd.DataFrame()
    pmap = cparams.set_index("country").to_dict("index")
    rows = []
    for c, d in annual_cache.items():
        if c not in pmap:
            continue
        r = pmap[c]
        beta = np.array([numeric(r.get(f"beta_kernel_{j}", 0.0)) for j in range(1, K + 1)])
        R = d["T"] @ kernels.T
        qcomp = float(r["alpha_production"]) * d["Q"]
        comps = R * beta[None, :]
        pred = qcomp + np.sum(comps, axis=1)
        for i, y in enumerate(d["years"]):
            if not (FIT_YEAR_MIN <= int(y) <= FIT_YEAR_MAX):
                continue
            row = {
                "candidate_id": candidate,
                "country": c,
                "year": int(y),
                "observed_G_kt": numeric(d["G"][i]),
                "predicted_G_kt": numeric(pred[i]),
                "Q_kt": numeric(d["Q"][i]),
                "Q_component_kt": numeric(qcomp[i]),
                "is_training": bool(d["train"][i]),
                "is_holdout": bool(d["test"][i]),
                "alpha_production": numeric(r["alpha_production"]),
            }
            for j in range(K):
                row[f"kernel_{j+1}_release_pool_kt"] = numeric(R[i, j])
                row[f"kernel_{j+1}_component_kt"] = numeric(comps[i, j])
                row[f"beta_kernel_{j+1}"] = numeric(beta[j])
            rows.append(row)
    return pd.DataFrame(rows)


def fixed_kernel_country_score(
    kernels: np.ndarray,
    annual_cache: dict[str, dict[str, np.ndarray]],
    country: str,
    train_end: int,
    hold_start: int,
    hold_end: int,
    window_years: int | None,
) -> tuple[dict[str, Any] | None, pd.DataFrame]:
    if country not in annual_cache:
        return None, pd.DataFrame()
    d = annual_cache[country]
    years = np.asarray(d["years"], int)
    R = d["T"] @ kernels.T
    train = years <= int(train_end)
    if window_years is not None:
        train &= years >= int(train_end) - int(window_years) + 1
    sol = solve_country_l1(d["Q"][train], R[train], d["G"][train], d["W"][train])
    if sol is None:
        return None, pd.DataFrame()
    alpha, beta = sol
    pred = alpha * d["Q"] + R @ beta
    test = (years >= int(hold_start)) & (years <= int(hold_end))
    m = test & np.isfinite(d["G"]) & np.isfinite(pred) & np.isfinite(d["W"]) & (d["W"] > 0)
    n = int(m.sum())
    ae = float(np.sum(d["W"][m] * np.abs(d["G"][m] - pred[m]))) if n else math.nan
    ao = float(np.sum(d["W"][m] * np.abs(d["G"][m]))) if n else math.nan
    wape = ae / ao if n >= MIN_HOLDOUT_POINTS and ao > 1e-12 else math.nan
    row: dict[str, Any] = {
        "country": country,
        "train_end": int(train_end),
        "holdout_start": int(hold_start),
        "holdout_end": int(hold_end),
        "coefficient_window_years": "full" if window_years is None else int(window_years),
        "holdout_n": n,
        "holdout_wape": wape,
        "alpha_production": float(alpha),
    }
    for j, b in enumerate(beta, 1):
        row[f"beta_kernel_{j}"] = float(b)
    pred_rows = []
    for i in np.where(test)[0]:
        pred_rows.append({
            "country": country,
            "year": int(years[i]),
            "coefficient_window_years": row["coefficient_window_years"],
            "observed_G_kt": numeric(d["G"][i]),
            "predicted_G_kt": numeric(pred[i]),
        })
    return row, pd.DataFrame(pred_rows)


def china_coefficient_drift_holdout_diagnostics(
    fold_results: dict[tuple[str, int], dict[str, Any]],
    final_result_k3: dict[str, Any],
    fold_bundles: dict[str, dict[str, Any]],
    final_bundle: dict[str, Any],
    windows: tuple[int, ...] = (8, 12, 15),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """No-leakage test: coefficients are frozen at each training cutoff."""
    rows = []
    preds = []
    for fold_name, train_end, hold_start, hold_end in MODEL_SELECTION_FOLDS:
        bundle = fold_bundles[fold_name]
        kernels = fold_results[(fold_name, REPORTING_K)]["ensemble_mean_kernels"]
        for win in (None,) + tuple(windows):
            r, p = fixed_kernel_country_score(
                kernels, bundle["annual"], "China", train_end, hold_start, hold_end, win
            )
            if r is not None:
                r["fold"] = fold_name
                r["kernel_source"] = f"K3 ensemble mean fitted through {train_end}"
                rows.append(r)
            if not p.empty:
                p["fold"] = fold_name
                preds.append(p)

    kernels = final_result_k3["ensemble_mean_kernels"]
    for win in (None,) + tuple(windows):
        r, p = fixed_kernel_country_score(
            kernels, final_bundle["annual"], "China", 2019, 2020, 2024, win
        )
        if r is not None:
            r["fold"] = "2020-2024_report_only"
            r["kernel_source"] = "K3 ensemble mean fitted through 2019"
            rows.append(r)
        if not p.empty:
            p["fold"] = "2020-2024_report_only"
            preds.append(p)
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def china_rolling_beta_path(
    kernels: np.ndarray,
    annual_cache: dict[str, dict[str, np.ndarray]],
    window_years: int = 12,
    start_end_year: int = 2002,
) -> pd.DataFrame:
    """Descriptive rolling coefficient path. Uses data through each endpoint year."""
    if "China" not in annual_cache:
        return pd.DataFrame()
    d = annual_cache["China"]
    years = np.asarray(d["years"], int)
    R = d["T"] @ kernels.T
    rows = []
    for end_year in range(max(int(start_end_year), FIT_YEAR_MIN + MIN_TRAIN_POINTS - 1), FIT_YEAR_MAX + 1):
        m = (
            (years <= end_year)
            & (years >= end_year - int(window_years) + 1)
            & np.isfinite(d["G"])
            & np.isfinite(d["Q"])
            & np.isfinite(d["W"])
            & (d["W"] > 0)
            & np.isfinite(R).all(axis=1)
        )
        if int(m.sum()) < MIN_TRAIN_POINTS:
            continue
        sol = solve_country_l1(d["Q"][m], R[m], d["G"][m], d["W"][m])
        if sol is None:
            continue
        alpha, beta = sol
        pred = alpha * d["Q"][m] + R[m] @ beta
        den = float(np.sum(np.abs(d["G"][m])))
        train_wape = float(np.sum(np.abs(d["G"][m] - pred)) / den) if den > 1e-12 else math.nan
        row = {
            "country": "China",
            "window_years": int(window_years),
            "window_end_year": int(end_year),
            "window_start_year": int(end_year - int(window_years) + 1),
            "n_points": int(m.sum()),
            "window_fit_wape": train_wape,
            "alpha_production": float(alpha),
        }
        for j, b in enumerate(beta, 1):
            row[f"beta_kernel_{j}"] = float(b)
        rows.append(row)
    return pd.DataFrame(rows)



# =============================================================================
# COUNTRY-LEVEL PARTIAL IDENTIFICATION FOR FIXED K=3 KERNELS
# =============================================================================
def _country_nearoptimal_polytope(
    q: np.ndarray,
    R: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    delta_wape: float,
) -> dict[str, Any] | None:
    """Build the LP feasible set with country WAPE <= optimum + delta.

    The fixed-kernel country model is linear in z=(alpha,beta1,beta2,beta3).
    Absolute residuals are represented by auxiliary variables u_t.  Adding a
    cap on weighted L1 residual leaves a linear polytope, so coefficient and
    contribution extrema can be solved globally with HiGHS.
    """
    q = np.asarray(q, float)
    R = np.asarray(R, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    if R.ndim == 1:
        R = R[:, None]
    m = (
        np.isfinite(q) & np.isfinite(y) & np.isfinite(w) & (w > 0)
        & np.isfinite(R).all(axis=1)
    )
    if int(m.sum()) < MIN_TRAIN_POINTS:
        return None
    q, R, y, w = q[m], R[m], y[m], w[m]
    X = np.column_stack([q, R])
    n, p = X.shape
    sol = solve_country_l1(q, R, y, w)
    if sol is None:
        return None
    alpha, beta = sol
    zstar = np.r_[alpha, beta]
    pred = X @ zstar
    den_obs = float(np.sum(w * np.abs(y)))
    if den_obs <= 1e-12:
        return None
    best_loss = float(np.sum(w * np.abs(y - pred)))
    best_wape = best_loss / den_obs
    cap_loss = (best_wape + float(delta_wape)) * den_obs

    # x = [z_0...z_{p-1}, u_1...u_n]
    I = np.eye(n)
    A = np.vstack([
        np.c_[X, -I],
        np.c_[-X, -I],
    ])
    b = np.r_[y, -y]

    beta_row = np.zeros(p + n)
    beta_row[1:p] = 1.0
    loss_row = np.zeros(p + n)
    loss_row[p:] = w
    A = np.vstack([A, beta_row, loss_row])
    b = np.r_[b, OLD_SCRAP_BETA_SUM_UPPER, cap_loss]
    bounds = (
        [HOME_SCRAP_BOUNDS]
        + [(0.0, OLD_SCRAP_BETA_SUM_UPPER)] * (p - 1)
        + [(0.0, None)] * n
    )
    sumX = np.nansum(X, axis=0)
    model_total_star = float(sumX @ zstar)
    return {
        "A": A,
        "b": b,
        "bounds": bounds,
        "p": p,
        "n": n,
        "X": X,
        "y": y,
        "w": w,
        "zstar": zstar,
        "best_wape": best_wape,
        "delta_wape": float(delta_wape),
        "sumX": sumX,
        "model_total_star": model_total_star,
    }


def _lp_linear_extreme(poly: dict[str, Any], coeff_z: np.ndarray, maximize: bool) -> tuple[float, np.ndarray] | None:
    p, n = int(poly["p"]), int(poly["n"])
    a = np.asarray(coeff_z, float).reshape(p)
    c = np.r_[(-a if maximize else a), np.zeros(n)]
    res = linprog(c, A_ub=poly["A"], b_ub=poly["b"], bounds=poly["bounds"], method="highs")
    if not res.success:
        return None
    z = np.asarray(res.x[:p], float)
    val = float(a @ z)
    return val, z


def _fractional_extreme(
    poly: dict[str, Any], numerator: np.ndarray, denominator: np.ndarray, maximize: bool
) -> float:
    """Exact linear-fractional extreme via Dinkelbach iterations of LPs."""
    p = int(poly["p"])
    a = np.asarray(numerator, float).reshape(p)
    d = np.asarray(denominator, float).reshape(p)
    z0 = np.asarray(poly["zstar"], float)
    dz0 = float(d @ z0)
    if not np.isfinite(dz0) or dz0 <= 1e-10:
        return math.nan
    lam = float((a @ z0) / dz0)
    for _ in range(DINKELBACH_MAXITER):
        vec = a - lam * d
        sol = _lp_linear_extreme(poly, vec, maximize=maximize)
        if sol is None:
            return math.nan
        _, z = sol
        dz = float(d @ z)
        if not np.isfinite(dz) or dz <= 1e-10:
            return math.nan
        az = float(a @ z)
        gap = az - lam * dz
        new_lam = az / dz
        if abs(gap) <= DINKELBACH_TOL * max(1.0, abs(az), abs(lam * dz)):
            return float(new_lam)
        lam = float(new_lam)
    return float(lam)


def _standardized_design_diagnostics(X: np.ndarray) -> dict[str, float]:
    X = np.asarray(X, float)
    out: dict[str, float] = {}
    names = ["Q", "H1", "H2", "H3"][: X.shape[1]]
    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            xi, xj = X[:, i], X[:, j]
            m = np.isfinite(xi) & np.isfinite(xj)
            if int(m.sum()) >= 3 and np.std(xi[m]) > 1e-12 and np.std(xj[m]) > 1e-12:
                r = float(np.corrcoef(xi[m], xj[m])[0, 1])
            else:
                r = math.nan
            out[f"corr_{names[i]}_{names[j]}"] = r
    Zcols = []
    for j in range(X.shape[1]):
        x = X[:, j]
        m = np.isfinite(x)
        if int(m.sum()) < 3:
            continue
        sd = float(np.nanstd(x))
        if sd <= 1e-12:
            continue
        Zcols.append((x - float(np.nanmean(x))) / sd)
    if len(Zcols) >= 2:
        Z = np.column_stack(Zcols)
        m = np.isfinite(Z).all(axis=1)
        try:
            out["design_condition_number"] = float(np.linalg.cond(Z[m])) if int(m.sum()) >= len(Zcols) else math.inf
        except Exception:
            out["design_condition_number"] = math.inf
    else:
        out["design_condition_number"] = math.nan
    corr_vals = [abs(v) for k, v in out.items() if k.startswith("corr_") and np.isfinite(v)]
    out["max_abs_predictor_correlation"] = max(corr_vals) if corr_vals else math.nan
    return out


def k3_country_identifiability(
    kernels: np.ndarray,
    annual_cache: dict[str, dict[str, np.ndarray]],
    cparams: pd.DataFrame,
    tolerances: tuple[float, ...] = IDENTIFIABILITY_WAPE_TOLERANCES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Near-optimal LP ranges for country coefficients and contribution shares.

    Returns
    -------
    intervals : one row per country/tolerance with min/max coefficient and share ranges
    summary   : one row per country at the primary tolerance, sorted by sharpness
    collinear : predictor correlations and standardized design condition number
    """
    if cparams.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    pmap = cparams.set_index("country").to_dict("index")
    rows, coll_rows = [], []
    for c, d in annual_cache.items():
        if c not in pmap:
            continue
        m = np.asarray(d["train"], bool)
        Rall = d["T"] @ np.asarray(kernels, float).T
        valid = m & np.isfinite(d["Q"]) & np.isfinite(d["G"]) & np.isfinite(d["W"]) & (d["W"] > 0) & np.isfinite(Rall).all(axis=1)
        if int(valid.sum()) < MIN_TRAIN_POINTS:
            continue
        q, R, y, w = d["Q"][valid], Rall[valid], d["G"][valid], d["W"][valid]
        X = np.column_stack([q, R])
        diag = {"country": c, **_standardized_design_diagnostics(X)}
        coll_rows.append(diag)
        for delta in tolerances:
            poly = _country_nearoptimal_polytope(q, R, y, w, float(delta))
            if poly is None:
                continue
            zstar = np.asarray(poly["zstar"], float)
            sumX = np.asarray(poly["sumX"], float)
            denvec = sumX.copy()
            denom_star = float(denvec @ zstar)
            if denom_star <= 1e-10:
                continue

            row: dict[str, Any] = {
                "country": c,
                "delta_wape": float(delta),
                "delta_wape_pp": 100.0 * float(delta),
                "best_train_wape": float(poly["best_wape"]),
                "nearoptimal_wape_cap": float(poly["best_wape"] + delta),
            }
            coef_names = ["alpha_production", "beta_kernel_1", "beta_kernel_2", "beta_kernel_3"]
            for j, name in enumerate(coef_names):
                e = np.zeros(4); e[j] = 1.0
                lo = _lp_linear_extreme(poly, e, maximize=False)
                hi = _lp_linear_extreme(poly, e, maximize=True)
                row[f"{name}_point"] = float(zstar[j])
                row[f"{name}_min"] = float(lo[0]) if lo is not None else math.nan
                row[f"{name}_max"] = float(hi[0]) if hi is not None else math.nan
                row[f"{name}_width"] = row[f"{name}_max"] - row[f"{name}_min"] if np.isfinite(row[f"{name}_min"]) and np.isfinite(row[f"{name}_max"]) else math.nan

            # Exact normalized modeled-contribution fractions. Q/H1/H2/H3 sum to one.
            cvecs: dict[str, np.ndarray] = {}
            for j, name in enumerate(("Q", "H1", "H2", "H3")):
                v = np.zeros(4); v[j] = sumX[j]; cvecs[name] = v
            cvecs["Fast"] = cvecs["Q"] + cvecs["H1"]
            cvecs["Medium"] = cvecs["H2"]
            cvecs["Long"] = cvecs["H3"]
            for name, a in cvecs.items():
                point = float((a @ zstar) / denom_star)
                lo = _fractional_extreme(poly, a, denvec, maximize=False)
                hi = _fractional_extreme(poly, a, denvec, maximize=True)
                row[f"{name}_share_point"] = point
                row[f"{name}_share_min"] = lo
                row[f"{name}_share_max"] = hi
                row[f"{name}_share_width"] = hi - lo if np.isfinite(lo) and np.isfinite(hi) else math.nan

            widths = [row.get(f"{g}_share_width", math.nan) for g in ("Fast", "Medium", "Long")]
            finite_widths = [x for x in widths if np.isfinite(x)]
            row["identification_sharpness"] = float(np.clip(1.0 - np.mean(finite_widths), 0.0, 1.0)) if finite_widths else math.nan
            point_blocks = {g: row[f"{g}_share_point"] for g in ("Fast", "Medium", "Long")}
            dominant = max(point_blocks, key=point_blocks.get)
            row["point_dominant_block"] = dominant

            # Exact robustness of the point-dominant block: find the worst near-optimal
            # solution for its margin over each alternative. Positive => dominant in all.
            min_margin = math.inf
            for other in ("Fast", "Medium", "Long"):
                if other == dominant:
                    continue
                diff = cvecs[dominant] - cvecs[other]
                margin = _fractional_extreme(poly, diff, denvec, maximize=False)
                if np.isfinite(margin):
                    min_margin = min(min_margin, margin)
            row["dominance_min_margin"] = float(min_margin) if np.isfinite(min_margin) else math.nan
            row["dominant_block_robust"] = bool(np.isfinite(min_margin) and min_margin > 1e-8)

            # Q-vs-H1 split is reported only if Fast itself cannot collapse below 2%.
            if np.isfinite(row["Fast_share_min"]) and row["Fast_share_min"] >= IDENTIFIABILITY_FAST_MIN_SHARE_FOR_SPLIT:
                fast_den = cvecs["Fast"]
                qnum = cvecs["Q"]
                row["Q_fraction_within_fast_point"] = float((qnum @ zstar) / max(float(fast_den @ zstar), 1e-12))
                row["Q_fraction_within_fast_min"] = _fractional_extreme(poly, qnum, fast_den, maximize=False)
                row["Q_fraction_within_fast_max"] = _fractional_extreme(poly, qnum, fast_den, maximize=True)
                if np.isfinite(row["Q_fraction_within_fast_min"]) and np.isfinite(row["Q_fraction_within_fast_max"]):
                    row["Q_fraction_within_fast_width"] = row["Q_fraction_within_fast_max"] - row["Q_fraction_within_fast_min"]
                else:
                    row["Q_fraction_within_fast_width"] = math.nan
            else:
                row["Q_fraction_within_fast_point"] = math.nan
                row["Q_fraction_within_fast_min"] = math.nan
                row["Q_fraction_within_fast_max"] = math.nan
                row["Q_fraction_within_fast_width"] = math.nan
            rows.append(row)

    intervals = pd.DataFrame(rows)
    collinear = pd.DataFrame(coll_rows)
    if intervals.empty:
        return intervals, pd.DataFrame(), collinear
    primary = intervals[np.isclose(intervals.delta_wape, IDENTIFIABILITY_PRIMARY_TOL)].copy()
    if not collinear.empty:
        primary = primary.merge(collinear, on="country", how="left")
    primary["interpretation_class"] = np.select(
        [
            (primary.identification_sharpness >= 0.85) & primary.dominant_block_robust,
            (primary.identification_sharpness >= 0.70),
        ],
        ["strong", "moderate"],
        default="weak",
    )
    primary = primary.sort_values(["identification_sharpness", "country"], ascending=[False, True]).reset_index(drop=True)
    return intervals, primary, collinear


def plot_k3_identification_sharpness(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    d = summary.sort_values("identification_sharpness", ascending=True).copy()
    fig, axs = plt.subplots(1, 2, figsize=(13.5, max(6.5, 0.42 * len(d) + 2.0)))
    y = np.arange(len(d))
    axs[0].barh(y, d.identification_sharpness)
    axs[0].set_yticks(y); axs[0].set_yticklabels(d.country)
    axs[0].set_xlim(0, 1.02); axs[0].set_xlabel("Identification sharpness (0–1)")
    axs[0].set_title("Near-optimal Fast / Medium / Long decomposition")
    for yy, (_, r) in zip(y, d.iterrows()):
        tag = "robust" if bool(r.dominant_block_robust) else "ambiguous"
        axs[0].text(min(float(r.identification_sharpness) + 0.02, 0.97), yy, f"{r.point_dominant_block}, {tag}", va="center", fontsize=8)
    axs[0].grid(axis="x", alpha=0.2)

    x = pd.to_numeric(d.get("max_abs_predictor_correlation"), errors="coerce")
    yyv = pd.to_numeric(d.identification_sharpness, errors="coerce")
    axs[1].scatter(x, yyv, s=42)
    for _, r in d.iterrows():
        xv = numeric(r.get("max_abs_predictor_correlation")); yv = numeric(r.get("identification_sharpness"))
        if np.isfinite(xv) and np.isfinite(yv):
            axs[1].annotate(str(r.country), (xv, yv), fontsize=8, xytext=(3, 3), textcoords="offset points")
    axs[1].set_xlim(0, 1.02); axs[1].set_ylim(0, 1.02)
    axs[1].set_xlabel("Maximum absolute predictor correlation")
    axs[1].set_ylabel("Identification sharpness")
    axs[1].set_title("Collinearity vs decomposition sharpness")
    axs[1].grid(alpha=0.2)
    fig.suptitle("K=3 country-level identification diagnostic (WAPE tolerance +0.5 pp)")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path, dpi=210, bbox_inches="tight"); plt.close(fig)


def plot_k3_identification_ranges(intervals: pd.DataFrame, path: Path, delta: float = IDENTIFIABILITY_PRIMARY_TOL) -> None:
    d = intervals[np.isclose(intervals.delta_wape, delta)].copy()
    if d.empty:
        return
    d = d.sort_values("identification_sharpness" if "identification_sharpness" in d else "country", ascending=False)
    # merge/order by directly calculated sharpness if not present in interval rows
    if "identification_sharpness" not in d:
        widths = d[["Fast_share_width", "Medium_share_width", "Long_share_width"]].mean(axis=1)
        d["identification_sharpness"] = 1 - widths
        d = d.sort_values(["identification_sharpness", "country"], ascending=[False, True])
    fig_h = max(7.0, 0.48 * len(d) + 2.0)
    fig, ax = plt.subplots(figsize=(11.5, fig_h))
    ypos = np.arange(len(d))
    offsets = {"Fast": -0.18, "Medium": 0.0, "Long": 0.18}
    markers = {"Fast": "o", "Medium": "s", "Long": "^"}
    for block in ("Fast", "Medium", "Long"):
        point = d[f"{block}_share_point"].to_numpy(float)
        lo = d[f"{block}_share_min"].to_numpy(float)
        hi = d[f"{block}_share_max"].to_numpy(float)
        ax.errorbar(point, ypos + offsets[block], xerr=np.vstack([point-lo, hi-point]), fmt=markers[block], capsize=2.5, label=block, markersize=4.5, linewidth=1.2)
    ax.set_yticks(ypos); ax.set_yticklabels(d.country); ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02); ax.set_xlabel("Modeled contribution share")
    ax.set_title(f"K=3 near-optimal contribution ranges (training WAPE ≤ optimum + {100*delta:.1f} pp)")
    ax.grid(axis="x", alpha=0.2); ax.legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(path, dpi=210, bbox_inches="tight"); plt.close(fig)


def plot_k3_identification_examples(intervals: pd.DataFrame, path: Path) -> None:
    examples = [c for c in ["Germany", "Japan", "China", "United States", "Romania", "South Korea"] if c in set(intervals.country)]
    if not examples:
        return
    fig, axs = plt.subplots(len(examples), 1, figsize=(10.5, 2.35 * len(examples)), squeeze=False)
    for ax, c in zip(axs[:, 0], examples):
        dc = intervals[intervals.country == c].sort_values("delta_wape")
        y0 = np.array([0, 1, 2], float)
        for ii, (_, r) in enumerate(dc.iterrows()):
            off = (-0.10 if ii == 0 else 0.10)
            for jj, block in enumerate(("Fast", "Medium", "Long")):
                p = float(r[f"{block}_share_point"]); lo = float(r[f"{block}_share_min"]); hi = float(r[f"{block}_share_max"])
                ax.errorbar(p, y0[jj] + off, xerr=np.array([[p-lo], [hi-p]]), fmt="o" if ii == 0 else "s", capsize=2.5, linewidth=1.1,
                            label=f"+{float(r.delta_wape_pp):.1f} pp" if jj == 0 else None)
        ax.set_yticks(y0); ax.set_yticklabels(["Fast (Q+H1)", "Medium (H2)", "Long (H3)"])
        ax.set_xlim(-0.02, 1.02); ax.grid(axis="x", alpha=0.18); ax.set_title(c, loc="left", fontsize=11)
        ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    axs[-1, 0].set_xlabel("Modeled contribution share")
    fig.suptitle("Representative country decomposition: point estimates and near-optimal identification ranges")
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(path, dpi=210, bbox_inches="tight"); plt.close(fig)


def empirical_kernel_diagnostics(kernels: np.ndarray) -> pd.DataFrame:
    rows = []
    for j, k in enumerate(np.asarray(kernels, float), 1):
        kk = np.maximum(k, 0.0)
        kk = kk / kk.sum()
        centroid = float(np.dot(LAGS, kk))
        var = float(np.dot((LAGS - centroid) ** 2, kk))
        rows.append({
            "kernel": j,
            "centroid_years": centroid,
            "std_years": math.sqrt(max(var, 0.0)),
            "mode_lag_years": int(LAGS[np.argmax(kk)]),
            "mass_lag_1_3": float(kk[:3].sum()),
            "mass_lag_1_5": float(kk[:5].sum()),
            "mass_lag_1_10": float(kk[:10].sum()),
        })
    return pd.DataFrame(rows)




def k3_component_share_summary(decomp: pd.DataFrame, train_end: int = 2019) -> pd.DataFrame:
    """Summarize realized K=3 prediction contributions on the historical fit window.

    Shares are based on the sum of modeled components, not on beta alone.  This
    distinguishes a small beta from a small release pool R_k.  No arbitrary
    threshold is used to classify countries; the dominant component is simply
    the largest cumulative modeled contribution.
    """
    if decomp.empty:
        return pd.DataFrame()
    rows = []
    comp_cols = ["Q_component_kt"] + [f"kernel_{j}_component_kt" for j in range(1, REPORTING_K + 1)]
    pool_cols = [f"kernel_{j}_release_pool_kt" for j in range(1, REPORTING_K + 1)]
    beta_cols = [f"beta_kernel_{j}" for j in range(1, REPORTING_K + 1)]
    for c, g0 in decomp.groupby("country"):
        g = g0[(g0.year >= FIT_YEAR_MIN) & (g0.year <= int(train_end))].copy()
        if g.empty:
            continue
        for col in comp_cols + pool_cols + beta_cols + ["observed_G_kt", "predicted_G_kt", "Q_kt", "alpha_production"]:
            if col in g:
                g[col] = pd.to_numeric(g[col], errors="coerce")
        sums = {col: float(np.nansum(g[col].to_numpy(float))) for col in comp_cols}
        total = float(sum(sums.values()))
        if not np.isfinite(total) or total <= 1e-12:
            continue
        shares = {col.replace("_component_kt", "_share"): sums[col] / total for col in comp_cols}
        release_share = float(sum(shares[f"kernel_{j}_share"] for j in range(1, REPORTING_K + 1)))
        dominant_key = max(
            [("Q", shares["Q_share"])] + [(f"H{j}", shares[f"kernel_{j}_share"]) for j in range(1, REPORTING_K + 1)],
            key=lambda x: x[1],
        )[0]
        row = {
            "country": c,
            "train_start": int(g.year.min()),
            "train_end": int(g.year.max()),
            "n_years": int(g.year.nunique()),
            "modeled_total_kt": total,
            "observed_total_kt": float(np.nansum(g.observed_G_kt.to_numpy(float))),
            "production_share": shares["Q_share"],
            "release_share": release_share,
            "dominant_component": dominant_key,
            "alpha_production": float(g.alpha_production.dropna().iloc[0]) if g.alpha_production.notna().any() else math.nan,
        }
        for j in range(1, REPORTING_K + 1):
            row[f"beta_kernel_{j}"] = float(g[f"beta_kernel_{j}"].dropna().iloc[0]) if g[f"beta_kernel_{j}"].notna().any() else math.nan
            row[f"kernel_{j}_component_share"] = shares[f"kernel_{j}_share"]
            pool = pd.to_numeric(g[f"kernel_{j}_release_pool_kt"], errors="coerce")
            row[f"kernel_{j}_mean_release_pool_kt"] = float(pool.mean()) if pool.notna().any() else math.nan
            comp = pd.to_numeric(g[f"kernel_{j}_component_kt"], errors="coerce")
            row[f"kernel_{j}_mean_contribution_kt"] = float(comp.mean()) if comp.notna().any() else math.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["release_share", "country"], ascending=[False, True]).reset_index(drop=True)


def k3_country_period_fit_diagnostics(decomp: pd.DataFrame) -> pd.DataFrame:
    """WAPE and signed bias by broad period, using the fixed K=3 reporting model."""
    if decomp.empty:
        return pd.DataFrame()
    periods = [
        ("1990s", 1990, 1999),
        ("2000s", 2000, 2009),
        ("2010s", 2010, 2019),
        ("2020-2024_report_only", 2020, 2024),
    ]
    rows = []
    for c, gc in decomp.groupby("country"):
        for label, y0, y1 in periods:
            g = gc[(gc.year >= y0) & (gc.year <= y1)].copy()
            obs = pd.to_numeric(g.observed_G_kt, errors="coerce").to_numpy(float)
            pred = pd.to_numeric(g.predicted_G_kt, errors="coerce").to_numpy(float)
            m = np.isfinite(obs) & np.isfinite(pred)
            if int(m.sum()) < 2:
                continue
            den = float(np.sum(np.abs(obs[m])))
            if den <= 1e-12:
                continue
            err = obs[m] - pred[m]
            rows.append({
                "country": c,
                "period": label,
                "period_start": y0,
                "period_end": y1,
                "n_years": int(m.sum()),
                "wape": float(np.sum(np.abs(err)) / den),
                "signed_bias_fraction": float(np.sum(err) / den),
                "mean_residual_kt": float(np.mean(err)),
                "same_sign_residual_share": float(max(np.mean(err > 0), np.mean(err < 0))),
            })
    return pd.DataFrame(rows)


def merge_reporting_coefficients_and_shares(
    report_cp: pd.DataFrame,
    component_summary: pd.DataFrame,
) -> pd.DataFrame:
    if report_cp.empty:
        return component_summary.copy()
    if component_summary.empty:
        return report_cp.copy()
    return report_cp.merge(component_summary, on="country", how="left", suffixes=("", "_component_summary"))

# =============================================================================
# VISUALIZATION: ANNUAL MODEL; MA5 IS DISPLAY ONLY
# =============================================================================
def _savefig(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_selection_dashboard(
    boot: pd.DataFrame,
    fold_summary: pd.DataFrame,
    stability: pd.DataFrame,
    decision: pd.DataFrame,
    pairwise: pd.DataFrame,
    endpoint_all: pd.DataFrame,
    baseline_cv: pd.DataFrame,
    path: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax = axes[0, 0]
    s = boot.sort_values("K")
    x = s.K.to_numpy(float)
    y = 100 * s.paired_country_mean_wape.to_numpy(float)
    lo = 100 * (s.paired_country_mean_wape - s.bootstrap_ci_low).to_numpy(float)
    hi = 100 * (s.bootstrap_ci_high - s.paired_country_mean_wape).to_numpy(float)
    ax.errorbar(x, y, yerr=np.vstack([lo, hi]), marker="o", capsize=4, linewidth=1.7, label="paired CV mean ±95% CI")
    for fold, g in fold_summary.groupby("fold"):
        g = g.sort_values("K")
        ax.plot(g.K, 100 * g.mean_country_holdout_wape, marker="x", linestyle="--", alpha=0.7, label=fold)
    thr = 100 * float(decision.one_se_threshold.iloc[0])
    cv_sel = int(decision.selected_K.iloc[0])
    ax.axhline(thr, linestyle=":", linewidth=1.2, label="one-SE threshold")
    ax.scatter([REPORTING_K], [float(y[list(x).index(REPORTING_K)])], s=180, facecolors="none", linewidths=1.8, label="K=3 reporting model")
    ax.annotate(f"one-SE K={cv_sel}", (cv_sel, float(y[list(x).index(cv_sel)])), xytext=(6, -16), textcoords="offset points")
    if not baseline_cv.empty:
        for method, gg in baseline_cv.groupby("candidate_id"):
            val = 100 * float(gg.holdout_wape.mean())
            ax.axhline(val, linestyle="--", linewidth=0.8, alpha=0.45, label=method)
    ax.set_xticks(list(K_CANDIDATES))
    ax.set_xlabel("Number of shared kernels K")
    ax.set_ylabel("Mean-country CV WAPE (%)")
    ax.set_title("A  Predictive complexity check")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[0, 1]
    d = boot.merge(stability, on="K", how="left")
    for _, r in d.iterrows():
        xx = 100 * r.paired_country_mean_wape
        yy = r.mean_kernel_TV
        xerr = [[100 * (r.paired_country_mean_wape - r.bootstrap_ci_low)], [100 * (r.bootstrap_ci_high - r.paired_country_mean_wape)]]
        ax.errorbar(xx, yy, xerr=np.asarray(xerr), marker="o", capsize=3)
        ax.annotate(f"K={int(r.K)}", (xx, yy), xytext=(5, 5), textcoords="offset points")
    rr = d[d.K == REPORTING_K].iloc[0]
    ax.scatter([100 * rr.paired_country_mean_wape], [rr.mean_kernel_TV], s=190, facecolors="none", linewidths=1.8)
    ax.set_xlabel("CV WAPE (%)  ← better")
    ax.set_ylabel("Cross-fold mean kernel TV  ← stable")
    ax.set_title("B  Accuracy vs kernel reproducibility")
    ax.grid(alpha=0.18)

    ax = axes[1, 0]
    pre = endpoint_all[endpoint_all.fold.isin([x[0] for x in MODEL_SELECTION_FOLDS])].copy()
    xpos = {1: 1.0, 2: 2.0, 3: 3.0}
    offsets = {MODEL_SELECTION_FOLDS[0][0]: -0.09, MODEL_SELECTION_FOLDS[1][0]: 0.09}
    for fold, gg in pre.groupby("fold"):
        for K in K_CANDIDATES:
            vals = 100 * gg.loc[gg.K == K, "mean_country_holdout_wape"].dropna().to_numpy(float)
            if len(vals):
                xx = np.full(len(vals), xpos[K] + offsets.get(fold, 0.0))
                ax.scatter(xx, vals, s=20, alpha=0.55, label=fold if K == 1 else None)
    ax.set_xticks([1, 2, 3], ["K=1", "K=2", "K=3"])
    ax.set_ylabel("Holdout WAPE across refined starts (%)")
    ax.set_title("C  Restart sensitivity")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    if not pairwise.empty:
        yy = np.arange(len(pairwise))
        xx = 100 * pairwise.delta_wape.to_numpy(float)
        elo = xx - 100 * pairwise.ci_low.to_numpy(float)
        ehi = 100 * pairwise.ci_high.to_numpy(float) - xx
        ax.errorbar(xx, yy, xerr=np.vstack([elo, ehi]), fmt="o", capsize=4)
        ax.axvline(0, linestyle="--", linewidth=1.0)
        ax.set_yticks(yy, pairwise.comparison.tolist())
    ax.set_xlabel("Δ WAPE (pp); negative favors larger K")
    ax.set_title("D  Incremental complexity gain")
    ax.grid(axis="x", alpha=0.18)

    fig.suptitle("Annual K=1/2/3 checks; K=3 is the fixed reporting model", fontsize=12)
    _savefig(path)


def plot_k3_kernel_summary(
    fold_results: dict[tuple[str, int], dict[str, Any]],
    final_result: dict[str, Any],
    path: Path,
):
    f1, f2 = MODEL_SELECTION_FOLDS[0][0], MODEL_SELECTION_FOLDS[1][0]
    a = fold_results[(f1, REPORTING_K)]["ensemble_mean_kernels"]
    b = fold_results[(f2, REPORTING_K)]["ensemble_mean_kernels"]
    order, mean_tv, max_tv = align_kernel_sets(a, b)
    b = b[order]
    final_k = final_result["ensemble_mean_kernels"]
    diag = empirical_kernel_diagnostics(final_k)
    bands = final_result["kernel_bands"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), sharex=True)
    ax = axes[0]
    line_colors = []
    for j in range(REPORTING_K):
        g = bands[bands.kernel == j + 1].sort_values("lag")
        label = f"H{j+1}: centroid {diag.iloc[j].centroid_years:.1f} y, mode {int(diag.iloc[j].mode_lag_years)} y"
        ln, = ax.plot(g.lag, g.weight_mean, linewidth=2.0, label=label)
        line_colors.append(ln.get_color())
        ax.fill_between(g.lag, g.weight_p10, g.weight_p90, alpha=0.15, color=ln.get_color())
    ax.set_title("A  Final K=3 kernel ensemble (train ≤2019)")
    ax.set_xlabel("Lag (years)")
    ax.set_ylabel("Normalized weight")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=7)

    ax = axes[1]
    for j in range(REPORTING_K):
        ax.plot(LAGS, a[j], linewidth=1.8, color=line_colors[j], label=f"H{j+1} {f1}")
        ax.plot(LAGS, b[j], linewidth=1.5, linestyle="--", color=line_colors[j], label=f"H{j+1} {f2}")
    ax.set_title(f"B  Cross-fold K=3 stability: mean TV={mean_tv:.3f}, max={max_tv:.3f}")
    ax.set_xlabel("Lag (years)")
    ax.set_ylabel("Normalized weight")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=7, ncol=2)
    fig.suptitle("K=3 release kernels: shape, uncertainty, and temporal reproducibility", fontsize=12)
    _savefig(path)


def plot_2020_eval_summary(eval_summary: pd.DataFrame, path: Path):
    d = eval_summary.sort_values("mean_country_wape", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.barh(d.method, 100 * d.mean_country_wape)
    ax.set_xlabel("2020–2024 mean-country WAPE (%)")
    ax.set_title("Report-only 2020–2024 comparison; never used to choose K")
    ax.grid(axis="x", alpha=0.18)
    _savefig(path)


def plot_k3_country_fits_pdf(
    decomp: pd.DataFrame,
    scores: pd.DataFrame,
    component_summary: pd.DataFrame,
    path: Path,
):
    """One compact mechanism page per country: fit, components, residuals."""
    smap = scores.set_index("country").to_dict("index") if not scores.empty else {}
    cmap = component_summary.set_index("country").to_dict("index") if not component_summary.empty else {}
    with PdfPages(path) as pdf:
        for c, g in decomp.groupby("country"):
            g = g.sort_values("year").copy()
            obs = pd.Series(g.observed_G_kt.to_numpy(float), index=g.year.to_numpy(int))
            pred = pd.Series(g.predicted_G_kt.to_numpy(float), index=g.year.to_numpy(int))
            obs_ma = calendar_ma(obs, MA_WINDOW)
            pred_ma = calendar_ma(pred, MA_WINDOW)
            resid = obs - pred
            resid_ma = calendar_ma(resid, MA_WINDOW)
            sr = smap.get(c, {})
            cr = cmap.get(c, {})
            train_w = numeric(sr.get("train_wape", math.nan))
            test_w = numeric(sr.get("holdout_wape", math.nan))

            fig, axes = plt.subplots(
                3, 1, figsize=(9.6, 8.4), sharex=True,
                gridspec_kw={"height_ratios": [2.0, 1.35, 0.9]}
            )
            ax = axes[0]
            ax.plot(g.year, g.observed_G_kt / 1000, linewidth=0.8, alpha=0.24, label="Observed annual")
            ax.plot(g.year, g.predicted_G_kt / 1000, linewidth=0.8, alpha=0.35, label="K=3 annual prediction")
            ax.plot(obs_ma.index, obs_ma.values / 1000, linewidth=2.0, label="Observed MA5 (display only)")
            ax.plot(pred_ma.index, pred_ma.values / 1000, linewidth=1.8, linestyle="--", label="Model MA5 (display only)")
            ax.axvline(2020, linestyle=":", linewidth=1.0)
            ax.axvspan(2020, 2024, alpha=0.05)
            ttl = f"{c} — K=3 structural reporting model"
            metrics = []
            if math.isfinite(train_w): metrics.append(f"train WAPE {100*train_w:.1f}%")
            if math.isfinite(test_w): metrics.append(f"2020–24 {100*test_w:.1f}%")
            if metrics: ttl += " | " + ", ".join(metrics)
            ax.set_title(ttl, fontsize=10)
            ax.set_ylabel("G (Mt)")
            ax.grid(alpha=0.12)
            ax.legend(fontsize=7, ncol=2)

            ax = axes[1]
            years = g.year.to_numpy(int)
            comps = [
                np.nan_to_num(pd.to_numeric(g.Q_component_kt, errors="coerce").to_numpy(float) / 1000, nan=0.0),
                *[
                    np.nan_to_num(pd.to_numeric(g[f"kernel_{j}_component_kt"], errors="coerce").to_numpy(float) / 1000, nan=0.0)
                    for j in range(1, REPORTING_K + 1)
                ],
            ]
            labels = ["alpha Q", "beta1 R1", "beta2 R2", "beta3 R3"]
            ax.stackplot(years, comps, labels=labels, alpha=0.72)
            ax.axvline(2020, linestyle=":", linewidth=1.0)
            ax.axvspan(2020, 2024, alpha=0.05)
            ax.set_ylabel("Modeled contribution (Mt)")
            ax.set_title("Component decomposition", fontsize=9)
            ax.grid(axis="y", alpha=0.10)
            ax.legend(fontsize=7, ncol=4, loc="upper left")

            if cr:
                coeff = [numeric(cr.get("alpha_production", math.nan))] + [numeric(cr.get(f"beta_kernel_{j}", math.nan)) for j in range(1, 4)]
                shares = [numeric(cr.get("production_share", math.nan))] + [numeric(cr.get(f"kernel_{j}_component_share", math.nan)) for j in range(1, 4)]
                txt = (
                    rf"$\alpha$={coeff[0]:.3f}, $\beta_1$={coeff[1]:.3f}, $\beta_2$={coeff[2]:.3f}, $\beta_3$={coeff[3]:.3f}" + "\n" +
                    "1990–2019 modeled shares: " + ", ".join(
                        [f"Q {100*shares[0]:.0f}%", f"H1 {100*shares[1]:.0f}%", f"H2 {100*shares[2]:.0f}%", f"H3 {100*shares[3]:.0f}%"]
                    )
                )
                ax.text(0.995, 0.98, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.85))

            ax = axes[2]
            ax.axhline(0, linewidth=0.8)
            ax.plot(resid.index, resid.values / 1000, linewidth=0.8, alpha=0.32, label="Annual residual")
            ax.plot(resid_ma.index, resid_ma.values / 1000, linewidth=1.7, label="Residual MA5")
            ax.axvline(2020, linestyle=":", linewidth=1.0)
            ax.axvspan(2020, 2024, alpha=0.05)
            ax.set_ylabel("Obs − model (Mt)")
            ax.set_xlabel("Year")
            ax.set_title("Residual", fontsize=9)
            ax.grid(alpha=0.12)
            ax.legend(fontsize=7)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

def plot_k3_major_country_grid(decomp: pd.DataFrame, scores: pd.DataFrame, path: Path):
    countries = [c for c in MAJOR_COUNTRIES if c in set(decomp.country)][:6]
    if not countries:
        return
    smap = scores.set_index("country").to_dict("index") if not scores.empty else {}
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.5), sharex=True)
    axes = np.asarray(axes).ravel()
    for ax, c in zip(axes, countries):
        g = decomp[decomp.country == c].sort_values("year")
        obs = pd.Series(g.observed_G_kt.to_numpy(float), index=g.year.to_numpy(int))
        pred = pd.Series(g.predicted_G_kt.to_numpy(float), index=g.year.to_numpy(int))
        ax.plot(g.year, g.observed_G_kt / 1000, linewidth=0.8, alpha=0.25)
        ax.plot(g.year, g.predicted_G_kt / 1000, linewidth=0.8, alpha=0.35)
        ax.plot(obs.index, calendar_ma(obs, 5).values / 1000, linewidth=2.0, label="Observed MA5")
        ax.plot(pred.index, calendar_ma(pred, 5).values / 1000, linewidth=1.8, linestyle="--", label="K3 model MA5")
        ax.axvline(2020, linestyle=":", linewidth=0.9)
        sr = smap.get(c, {})
        tw = numeric(sr.get("train_wape", math.nan)); hw = numeric(sr.get("holdout_wape", math.nan))
        metrics = []
        if math.isfinite(tw): metrics.append(f"train {100*tw:.1f}%")
        if math.isfinite(hw): metrics.append(f"eval {100*hw:.1f}%")
        ax.set_title(c + ("\n" + ", ".join(metrics) if metrics else ""), fontsize=9)
        ax.grid(alpha=0.12)
    for ax in axes[len(countries):]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.suptitle("Annual K=3 country fits; MA5 is visualization only")
    fig.supxlabel("Year")
    fig.supylabel("Domestic scrap generation (Mt)")
    _savefig(path)


def plot_k3_coefficients_and_component_shares(
    beta_summary: pd.DataFrame,
    component_summary: pd.DataFrame,
    path: Path,
):
    if beta_summary.empty or component_summary.empty:
        return
    common = set(beta_summary.country) & set(component_summary.country)
    countries = [c for c in MAJOR_COUNTRIES if c in common]
    if not countries:
        countries = component_summary[component_summary.country.isin(common)].sort_values("release_share", ascending=False).country.tolist()[:15]
    # Order the displayed major countries by realized release share so mechanism is visible.
    order_df = component_summary.set_index("country").reindex(countries)
    countries = order_df.sort_values("release_share", ascending=False).index.tolist()

    b = beta_summary.set_index("country").reindex(countries)
    c = component_summary.set_index("country").reindex(countries)
    coef_cols = ["alpha_production_median"] + [f"beta_kernel_{j}_median" for j in range(1, REPORTING_K + 1)]
    share_cols = ["production_share"] + [f"kernel_{j}_component_share" for j in range(1, REPORTING_K + 1)]
    A = b[coef_cols].to_numpy(float)
    B = c[share_cols].to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, max(4.8, 0.38 * len(countries) + 1.5)), sharey=True)
    ax = axes[0]
    im = ax.imshow(A, aspect="auto", vmin=0)
    ax.set_yticks(np.arange(len(countries)), countries)
    ax.set_xticks(np.arange(4), ["alpha(Q)", "beta H1", "beta H2", "beta H3"])
    ax.set_title("A  Coefficients across near-optimal K=3 restarts\n(median)")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isfinite(A[i, j]):
                ax.text(j, i, f"{A[i,j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

    ax = axes[1]
    im2 = ax.imshow(B, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(4), ["alpha Q", "beta1 R1", "beta2 R2", "beta3 R3"])
    ax.set_title("B  Realized contribution shares, 1990–2019")
    for i in range(B.shape[0]):
        for j in range(B.shape[1]):
            if np.isfinite(B[i, j]):
                ax.text(j, i, f"{100*B[i,j]:.0f}%", ha="center", va="center", fontsize=7)
    fig.colorbar(im2, ax=ax, fraction=0.035, pad=0.02)
    fig.suptitle("K=3 country mechanism: coefficients are not the same as realized contribution")
    _savefig(path)


def plot_k3_period_fit_heatmap(period_scores: pd.DataFrame, path: Path):
    if period_scores.empty:
        return
    common = [c for c in MAJOR_COUNTRIES if c in set(period_scores.country)]
    if not common:
        common = sorted(period_scores.country.unique().tolist())[:15]
    order = ["1990s", "2000s", "2010s", "2020-2024_report_only"]
    pivot = period_scores[period_scores.country.isin(common)].pivot(index="country", columns="period", values="wape").reindex(index=common, columns=order)
    bias = period_scores[period_scores.country.isin(common)].pivot(index="country", columns="period", values="signed_bias_fraction").reindex(index=common, columns=order)
    A = 100 * pivot.to_numpy(float)
    Z = 100 * bias.to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.6, max(4.6, 0.36 * len(common) + 1.7)))
    im = ax.imshow(A, aspect="auto", vmin=0)
    ax.set_yticks(np.arange(len(common)), common)
    ax.set_xticks(np.arange(len(order)), ["1990s", "2000s", "2010s", "2020–24\nreport only"])
    ax.set_title("K=3 fit by period; cell = WAPE, signed bias in parentheses")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isfinite(A[i, j]):
                btxt = f"{Z[i,j]:+.0f}" if np.isfinite(Z[i,j]) else ""
                ax.text(j, i, f"{A[i,j]:.1f}%\n({btxt} pp)", ha="center", va="center", fontsize=7)
    ax.set_xlabel("Period")
    ax.set_ylabel("Country")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="WAPE (%)")
    _savefig(path)

def plot_china_beta_drift(
    rolling: pd.DataFrame,
    holdout: pd.DataFrame,
    holdout_preds: pd.DataFrame,
    path: Path,
):
    if rolling.empty and holdout.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    ax = axes[0, 0]
    if not rolling.empty:
        ax.plot(rolling.window_end_year, rolling.alpha_production, linewidth=1.5, label="alpha(Q)")
        for j in range(1, REPORTING_K + 1):
            ax.plot(rolling.window_end_year, rolling[f"beta_kernel_{j}"], linewidth=1.5, label=f"beta H{j}")
        ax.axvline(2020, linestyle=":", linewidth=1.0)
    ax.set_title("A  China rolling 12-year coefficient estimates")
    ax.set_xlabel("Window end year")
    ax.set_ylabel("Coefficient")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[0, 1]
    if not holdout.empty:
        h = holdout.copy()
        labels = [x[0] for x in MODEL_SELECTION_FOLDS] + ["2020-2024_report_only"]
        for fold in labels:
            g = h[h.fold == fold].copy()
            if g.empty: continue
            def _ord(v):
                return 99 if str(v) == "full" else int(v)
            g["_ord"] = g.coefficient_window_years.map(_ord)
            g = g.sort_values("_ord")
            xx = np.arange(len(g))
            ax.plot(xx, 100 * g.holdout_wape, marker="o", label=fold)
        # common labels if all expected windows exist
        base = h[h.fold == h.fold.iloc[0]] if len(h) else pd.DataFrame()
        if not base.empty:
            labs = [str(v) for v in base.assign(_ord=base.coefficient_window_years.map(lambda v: 99 if str(v)=="full" else int(v))).sort_values("_ord").coefficient_window_years]
            ax.set_xticks(np.arange(len(labs)), [f"{x}y" if x != "full" else "full" for x in labs])
    ax.set_title("B  Does recent-window beta improve holdout WAPE?")
    ax.set_xlabel("Coefficient estimation window")
    ax.set_ylabel("China holdout WAPE (%)")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    if not holdout_preds.empty:
        g = holdout_preds[holdout_preds.fold == "2020-2024_report_only"].copy()
        obs = g[["year", "observed_G_kt"]].drop_duplicates("year").sort_values("year")
        ax.plot(obs.year, obs.observed_G_kt / 1000, marker="o", linewidth=2.0, label="Observed")
        for win in ["full", 12, 8, 15]:
            gg = g[g.coefficient_window_years.astype(str) == str(win)].sort_values("year")
            if not gg.empty:
                lab = "static full-history beta" if str(win) == "full" else f"recent {win}y beta"
                ax.plot(gg.year, gg.predicted_G_kt / 1000, marker="o", linestyle="--", linewidth=1.3, label=lab)
    ax.set_title("C  China 2020–2024 report-only prediction")
    ax.set_xlabel("Year")
    ax.set_ylabel("Scrap generation (Mt)")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    ax.axis("off")
    if not holdout.empty:
        txt = ["Primary coefficient-drift test: recent 12-year beta vs full-history beta", ""]
        for fold in [x[0] for x in MODEL_SELECTION_FOLDS] + ["2020-2024_report_only"]:
            g = holdout[holdout.fold == fold]
            if g.empty: continue
            rf = g[g.coefficient_window_years.astype(str) == "full"]
            r12 = g[g.coefficient_window_years.astype(str) == "12"]
            if not rf.empty and not r12.empty:
                wf = 100 * float(rf.holdout_wape.iloc[0]); w12 = 100 * float(r12.holdout_wape.iloc[0])
                txt.append(f"{fold}: full {wf:.1f}% → recent12 {w12:.1f}%  (Δ {w12-wf:+.1f} pp)")
        txt += ["", "Rolling coefficients are descriptive only.", "The 2020–2024 row is report-only and does not select a window."]
        ax.text(0.02, 0.96, "\n".join(txt), va="top", ha="left", fontsize=9)
    ax.set_title("D  Interpretation guide")

    fig.suptitle("China K=3 coefficient-stationarity diagnostic (global kernels fixed)", fontsize=12)
    _savefig(path)




# =============================================================================
# V40 DIRECT ROLLING-ORIGIN FORECAST OBJECTIVE
# =============================================================================

# =============================================================================
# V40 DIRECT ROLLING-ORIGIN FORECAST OBJECTIVE
# =============================================================================

PRE2020_FOLDS = (
    ("fold1_2010_2014", 2009, 2010, 2014),
    ("fold2_2015_2019", 2014, 2015, 2019),
)
FINAL_TRAIN_END = 2019
FINAL_TEST_START = 2020
FINAL_TEST_END = 2024

# Normal-mode screen/refine budgets requested for V40.
SCREEN_POINTS_BY_K = {2: 48, 3: 80}
REFINE_STARTS_BY_K = {2: 5, 3: 7}
POLISH_TOP_BY_K = {2: 2, 3: 2}
BASE_MAXFEV_BY_K = {2: 560, 3: 760}
POLISH_MAXFEV_V40_BY_K = {2: 320, 3: 420}

# Annual data do not justify sub-month kernel optimization.
BASE_XTOL = 0.04
BASE_FTOL = 2e-4
POLISH_XTOL_V40 = 0.012
POLISH_FTOL_V40 = 5e-5
SCREEN_DIVERSITY_V40 = 0.08
OBJECTIVE_CACHE_DECIMALS = 7

# Quick mode is diagnostic only.
QUICK_SCREEN_POINTS_BY_K = {2: 20, 3: 32}
QUICK_REFINE_STARTS_BY_K = {2: 3, 3: 4}
QUICK_POLISH_TOP_BY_K = {2: 1, 3: 1}
QUICK_MAXFEV_BY_K = {2: 280, 3: 380}

BOOTSTRAP_REPS = 2500
BOOTSTRAP_SEED = 20260821

V39_RESULT_DIR = (
    SCRIPT_DIR.parent / "save2" / "steel" / "scrap_gamma_weighted_static_K23_results"
).resolve()

# Process-worker globals are used ONLY during independent Sobol screening.
_SCREEN_WORKER_FOLDS = None
_SCREEN_WORKER_K = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="K=2/3 static-beta model calibrated by direct pooled rolling-origin forecast WAPE"
    )
    p.add_argument("--input-pickle", help="scrap_stock_core.pkl; defaults to inherited stable core")
    p.add_argument("--output-dir", help="optional output directory override")
    p.add_argument("--exclude-tsu-identity-fail", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="diagnostic budgets only; normal mode is the reported result")
    p.add_argument("--rebuild-fits", action="store_true",
                   help="ignore persistent nonlinear-fit cache")
    p.add_argument("--no-fit-cache", action="store_true")
    p.add_argument(
        "--workers", type=int,
        default=max(1, min(4, int(os.cpu_count() or 1))),
        help="parallel workers for Sobol screening only; 1 disables parallelism",
    )
    return p.parse_args()


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _atomic_pickle_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp_{os.getpid()}_{time.time_ns()}")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _optimization_code_fingerprint() -> str:
    import inspect
    funcs = [
        lognormal_kernel, canonical_params, kernels_from_params,
        solve_country_l1, profile_one_forecast_fold,
        evaluate_forecast_objective, forecast_objective_value,
        make_forecast_screen_pool, select_diverse_screen_starts,
        optimize_one_forecast_start, fit_forecast_K,
    ]
    try:
        payload = "\n".join(inspect.getsource(f) for f in funcs).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    except Exception:
        return sha256_file(Path(__file__).resolve())


def compact_fold_bundle(
    fold_label: str,
    train_end: int,
    hold_start: int,
    hold_end: int,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Keep only objective-relevant precomputed arrays; never rebuild TSU inside objective."""
    return {
        "label": str(fold_label),
        "train_end": int(train_end),
        "hold_start": int(hold_start),
        "hold_end": int(hold_end),
        "names": list(bundle["names"]),
        "annual": bundle["annual"],
    }


def profile_one_forecast_fold(
    kernels: np.ndarray,
    fold: dict[str, Any],
    return_details: bool = False,
) -> dict[str, Any] | None:
    """
    Refit STATIC alpha/beta on this fold's training observations only, then score
    the frozen coefficients on the five-year holdout.  No future G enters the LP.
    """
    kernels = np.asarray(kernels, float)
    K = len(kernels)
    train_end = int(fold["train_end"])
    hold_start = int(fold["hold_start"])
    hold_end = int(fold["hold_end"])
    ae_total = 0.0
    den_total = 0.0
    country_rows = []
    coeff_rows = []

    for c in fold["names"]:
        d = fold["annual"][c]
        years = np.asarray(d["years"], int)
        R = np.asarray(d["T"], float) @ kernels.T

        m_train = (
            np.asarray(d["train"], bool)
            & (years <= train_end)
            & np.isfinite(d["Q"]) & np.isfinite(d["G"])
            & np.isfinite(d["W"]) & (d["W"] > 0)
            & np.isfinite(R).all(axis=1)
        )
        if int(m_train.sum()) < MIN_TRAIN_POINTS:
            return None
        if np.any(years[m_train] > train_end):
            raise AssertionError("Leakage: fold coefficient fit used year > train_end")

        sol = solve_country_l1(
            d["Q"][m_train], R[m_train], d["G"][m_train], d["W"][m_train]
        )
        if sol is None:
            return None
        alpha, beta = sol

        pred = float(alpha) * d["Q"] + R @ np.asarray(beta, float)
        m_hold = (
            np.asarray(d["test"], bool)
            & (years >= hold_start) & (years <= hold_end)
            & np.isfinite(d["G"]) & np.isfinite(pred)
            & np.isfinite(d["W"]) & (d["W"] > 0)
        )
        n = int(m_hold.sum())
        if n:
            ae = float(np.sum(d["W"][m_hold] * np.abs(d["G"][m_hold] - pred[m_hold])))
            den = float(np.sum(d["W"][m_hold] * np.abs(d["G"][m_hold])))
        else:
            ae = 0.0
            den = 0.0

        ae_total += ae
        den_total += den

        if return_details:
            row = {
                "fold": fold["label"],
                "train_end": train_end,
                "holdout_start": hold_start,
                "holdout_end": hold_end,
                "country": c,
                "numerator_AE": ae,
                "denominator_G": den,
                "WAPE": ae/den if den > 1e-12 else math.nan,
                "n_obs": n,
            }
            country_rows.append(row)
            cr = {
                "fold": fold["label"],
                "train_end": train_end,
                "country": c,
                "alpha_production": float(alpha),
            }
            for j, b in enumerate(beta, 1):
                cr[f"beta_kernel_{j}"] = float(b)
            coeff_rows.append(cr)

    if den_total <= 1e-12:
        return None

    out = {
        "fold": fold["label"],
        "train_end": train_end,
        "holdout_start": hold_start,
        "holdout_end": hold_end,
        "numerator_AE": ae_total,
        "denominator_G": den_total,
        "pooled_wape": ae_total/den_total,
    }
    if return_details:
        cdf = pd.DataFrame(country_rows)
        valid = cdf[np.isfinite(pd.to_numeric(cdf["WAPE"], errors="coerce"))]
        out["country_scores"] = cdf
        out["coefficients"] = pd.DataFrame(coeff_rows)
        out["mean_country_wape"] = (
            float(valid.WAPE.mean()) if len(valid) else math.nan
        )
        out["median_country_wape"] = (
            float(valid.WAPE.median()) if len(valid) else math.nan
        )
        out["n_country_rows"] = int(len(valid))
    return out


def evaluate_forecast_objective(
    params: np.ndarray,
    K: int,
    folds: list[dict[str, Any]],
    memo: dict[tuple[int, tuple[float, ...]], dict[str, Any] | None] | None = None,
    return_details: bool = False,
) -> dict[str, Any] | None:
    """
    PRIMARY V40 objective:
      sum all fold/country weighted AE,
      sum all fold/country weighted |G|,
      divide ONCE.
    """
    p = canonical_params(np.asarray(params, float), K)
    pkey = tuple(np.round(p.ravel(), OBJECTIVE_CACHE_DECIMALS))
    key = (int(K), pkey)

    # Detail-free cached results are sufficient for nonlinear optimization.
    if not return_details and memo is not None and key in memo:
        return memo[key]

    kernels = kernels_from_params(p, K)
    fold_results = []
    total_ae = 0.0
    total_den = 0.0
    for fold in folds:
        fr = profile_one_forecast_fold(kernels, fold, return_details=return_details)
        if fr is None:
            if not return_details and memo is not None:
                memo[key] = None
            return None
        fold_results.append(fr)
        total_ae += float(fr["numerator_AE"])
        total_den += float(fr["denominator_G"])

    if total_den <= 1e-12:
        if not return_details and memo is not None:
            memo[key] = None
        return None

    out = {
        "objective": total_ae/total_den,
        "combined_numerator_AE": total_ae,
        "combined_denominator_G": total_den,
        "params": p,
    }
    for idx, fr in enumerate(fold_results, 1):
        out[f"fold{idx}_pooled_wape"] = float(fr["pooled_wape"])
        out[f"fold{idx}_numerator_AE"] = float(fr["numerator_AE"])
        out[f"fold{idx}_denominator_G"] = float(fr["denominator_G"])

    if return_details:
        out["fold_results"] = fold_results
        cdf = pd.concat(
            [fr["country_scores"] for fr in fold_results],
            ignore_index=True
        )
        valid = cdf[np.isfinite(pd.to_numeric(cdf["WAPE"], errors="coerce"))]
        out["country_scores"] = cdf
        out["coefficients"] = pd.concat(
            [fr["coefficients"] for fr in fold_results],
            ignore_index=True
        )
        out["mean_country_fold_wape"] = (
            float(valid.WAPE.mean()) if len(valid) else math.nan
        )
        out["median_country_fold_wape"] = (
            float(valid.WAPE.median()) if len(valid) else math.nan
        )
        out["n_country_fold_rows"] = int(len(valid))
    elif memo is not None:
        memo[key] = out
    return out


def forecast_objective_value(
    params: np.ndarray,
    K: int,
    folds: list[dict[str, Any]],
    memo: dict[tuple[int, tuple[float, ...]], dict[str, Any] | None] | None = None,
) -> float:
    out = evaluate_forecast_objective(params, K, folds, memo, return_details=False)
    return float(out["objective"]) if out is not None else 1e6


def load_v39_warm_starts() -> dict[int, np.ndarray]:
    """Optional V39 selected-gamma final kernels; absence never blocks V40."""
    path = V39_RESULT_DIR / "11_final_kernel_diagnostics.csv"
    if not path.is_file():
        return {}
    try:
        d = pd.read_csv(path)
        if "model_role" in d.columns:
            x = d[d["model_role"].astype(str) == "selected_gamma"].copy()
            if x.empty:
                x = d.copy()
        else:
            x = d.copy()
        out = {}
        for K in K_CANDIDATES:
            g = x[pd.to_numeric(x["K"], errors="coerce") == K].copy()
            if g.empty:
                continue
            g = g.sort_values("kernel")
            if len(g) < K:
                continue
            p = g[["mean_parameter_years", "std_parameter_years"]].to_numpy(float)[:K]
            out[K] = canonical_params(p, K)
        return out
    except Exception as exc:
        print(f"[V39 WARM START SKIPPED] {exc}")
        return {}


def load_v39_gamma1_reference() -> pd.DataFrame:
    """Optional previous gamma=1 pre-2020 holdout comparison."""
    path = V39_RESULT_DIR / "03_gamma_cv_country_scores.csv"
    if not path.is_file():
        return pd.DataFrame([{
            "available": False,
            "K": math.nan,
            "v39_gamma1_pre2020_pooled_wape": math.nan,
            "source": str(path),
        }])
    try:
        d = pd.read_csv(path)
        d = d[np.isclose(pd.to_numeric(d["gamma"], errors="coerce"), 1.0)].copy()
        rows = []
        for K, g in d.groupby("K"):
            ae_col = "holdout_abs_error"
            den_col = "holdout_abs_observed"
            den = float(pd.to_numeric(g[den_col], errors="coerce").sum())
            ae = float(pd.to_numeric(g[ae_col], errors="coerce").sum())
            rows.append({
                "available": True,
                "K": int(K),
                "v39_gamma1_pre2020_pooled_wape": ae/den if den > 1e-12 else math.nan,
                "source": str(path),
            })
        return pd.DataFrame(rows)
    except Exception as exc:
        return pd.DataFrame([{
            "available": False,
            "K": math.nan,
            "v39_gamma1_pre2020_pooled_wape": math.nan,
            "source": f"{path} | read error: {exc}",
        }])


def make_forecast_screen_pool(
    K: int,
    n_points: int,
    seed: int,
    v39_params: np.ndarray | None = None,
    best_k2_params: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    starts: list[dict[str, Any]] = []

    if v39_params is not None:
        starts.append({
            "start_type": "v39_selected_gamma",
            "params": canonical_params(v39_params, K),
        })

    if K == 2:
        anchors = [
            np.array([[6.5, 3.0], [32.0, 5.0]]),
            np.array([[8.0, 4.0], [22.0, 5.0]]),
            np.array([[10.0, 5.0], [30.0, 8.0]]),
            np.array([[4.0, 2.5], [27.0, 7.0]]),
        ]
    else:
        anchors = [
            np.array([[2.0, 2.0], [9.0, 3.0], [30.0, 4.0]]),
            np.array([[3.0, 3.0], [10.0, 5.0], [25.0, 7.0]]),
            np.array([[6.0, 4.0], [15.0, 6.0], [32.0, 4.0]]),
        ]
        if best_k2_params is not None:
            k2 = canonical_params(best_k2_params, 2)
            for m, s in ((12.0, 4.5), (15.0, 5.0), (18.0, 6.0),
                         (25.0, 6.0), (29.0, 5.0), (33.0, 3.5)):
                starts.append({
                    "start_type": "K2_expand",
                    "params": canonical_params(np.vstack([k2, [m, s]]), 3),
                })

    for p in anchors:
        starts.append({
            "start_type": "physical_anchor",
            "params": canonical_params(p, K),
        })

    # Fill the requested total screen budget with Sobol points.
    need = max(int(n_points) - len(starts), 0)
    if need:
        m = int(math.ceil(math.log2(max(need, 1))))
        sampler = qmc.Sobol(d=2*K, scramble=True, seed=int(seed + 97*K))
        pts = sampler.random_base2(m=m)[:need]
        for u in pts:
            starts.append({
                "start_type": "sobol_screen",
                "params": _map_unit_to_params(u, K),
            })

    uniq = []
    seen = set()
    for st in starts:
        p = canonical_params(st["params"], K)
        key = tuple(np.round(p.ravel(), 7))
        if key in seen:
            continue
        seen.add(key)
        uniq.append({"start_type": st["start_type"], "params": p})

    # If de-duplication lowered count, append a few deterministic Sobol points.
    if len(uniq) < int(n_points):
        sampler = qmc.Sobol(d=2*K, scramble=True, seed=int(seed + 271*K))
        extra = sampler.random(max(8, int(n_points)-len(uniq)))
        for u in extra:
            p = _map_unit_to_params(u, K)
            key = tuple(np.round(p.ravel(), 7))
            if key in seen:
                continue
            seen.add(key)
            uniq.append({"start_type": "sobol_screen_extra", "params": p})
            if len(uniq) >= int(n_points):
                break
    return uniq[:int(n_points)]


def _screen_worker_init(folds: list[dict[str, Any]], K: int) -> None:
    global _SCREEN_WORKER_FOLDS, _SCREEN_WORKER_K
    _SCREEN_WORKER_FOLDS = folds
    _SCREEN_WORKER_K = int(K)
    # Best-effort prevention of nested BLAS parallelism.
    for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_name] = "1"
    try:
        from threadpoolctl import threadpool_limits
        global _SCREEN_THREADPOOL_LIMITER
        _SCREEN_THREADPOOL_LIMITER = threadpool_limits(limits=1)
    except Exception:
        pass


def _screen_worker_eval(payload: tuple[int, np.ndarray]) -> tuple[int, float, dict[str, float] | None]:
    idx, params = payload
    out = evaluate_forecast_objective(
        params, int(_SCREEN_WORKER_K), _SCREEN_WORKER_FOLDS,
        memo=None, return_details=False
    )
    if out is None:
        return idx, 1e6, None
    compact = {
        k: float(v)
        for k, v in out.items()
        if k not in ("params",) and isinstance(v, (int, float, np.floating))
    }
    return idx, float(out["objective"]), compact


def evaluate_screen_pool(
    K: int,
    folds: list[dict[str, Any]],
    pool: list[dict[str, Any]],
    workers: int,
    memo: dict[tuple[int, tuple[float, ...]], dict[str, Any] | None],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows = []
    results: dict[int, tuple[float, dict[str, float] | None]] = {}
    t0 = time.time()

    # Parallelism is deliberately limited to independent screen evaluations.
    if int(workers) > 1 and len(pool) >= 8:
        try:
            with ProcessPoolExecutor(
                max_workers=int(workers),
                initializer=_screen_worker_init,
                initargs=(folds, K),
            ) as ex:
                futs = {
                    ex.submit(_screen_worker_eval, (idx, st["params"])): idx
                    for idx, st in enumerate(pool)
                }
                for fut in as_completed(futs):
                    idx, obj, compact = fut.result()
                    results[int(idx)] = (float(obj), compact)
            print(
                f"    parallel screen K={K}: {len(pool)} points, "
                f"workers={workers}, {time.time()-t0:.1f}s"
            )
        except Exception as exc:
            print(f"[PARALLEL SCREEN FALLBACK] {exc}")
            results.clear()

    if len(results) != len(pool):
        results.clear()
        t0 = time.time()
        for idx, st in enumerate(pool):
            out = evaluate_forecast_objective(
                st["params"], K, folds, memo=memo, return_details=False
            )
            obj = float(out["objective"]) if out is not None else 1e6
            compact = None if out is None else {
                k: float(v)
                for k, v in out.items()
                if k not in ("params",) and isinstance(v, (int, float, np.floating))
            }
            results[idx] = (obj, compact)
        print(f"    serial screen K={K}: {len(pool)} points in {time.time()-t0:.1f}s")
    else:
        # Populate parent memo with the parallel results so exact repeats are free.
        for idx, st in enumerate(pool):
            p = canonical_params(st["params"], K)
            key = (K, tuple(np.round(p.ravel(), OBJECTIVE_CACHE_DECIMALS)))
            obj, compact = results[idx]
            if compact is None or not math.isfinite(obj) or obj >= 1e5:
                memo[key] = None
            else:
                memo[key] = {"objective": obj, "params": p, **compact}

    recs = []
    for idx, st in enumerate(pool):
        obj, compact = results[idx]
        rec = {
            "screen_index": idx,
            "start_type": st["start_type"],
            "objective": float(obj),
            "params": canonical_params(st["params"], K),
        }
        if compact:
            rec.update(compact)
        recs.append(rec)
        rows.append({
            "restart": -1,
            "stage": "screen",
            "start_type": st["start_type"],
            "screen_index": idx,
            "objective": float(obj),
            "success": bool(math.isfinite(obj) and obj < 1e5),
            "nfev": 1,
            "nit": 0,
            "elapsed_s": math.nan,
            "params_json": json.dumps(rec["params"].tolist()),
            "message": "direct pooled rolling-origin forecast objective screen",
        })
    recs.sort(key=lambda r: (r["objective"], r["screen_index"]))
    return recs, pd.DataFrame(rows)


def select_diverse_screen_starts(
    scored: list[dict[str, Any]],
    K: int,
    n_refine: int,
) -> list[dict[str, Any]]:
    selected = []
    for rec in scored:
        if not math.isfinite(rec["objective"]) or rec["objective"] >= 1e5:
            continue
        if not selected:
            selected.append(rec)
        else:
            mind = min(
                _normalized_param_distance(rec["params"], s["params"], K)
                for s in selected
            )
            if mind >= SCREEN_DIVERSITY_V40:
                selected.append(rec)
        if len(selected) >= int(n_refine):
            break

    # Guarantee requested restart count even if the objective landscape is tight.
    if len(selected) < int(n_refine):
        chosen = {x["screen_index"] for x in selected}
        for rec in scored:
            if rec["screen_index"] in chosen or rec["objective"] >= 1e5:
                continue
            selected.append(rec)
            chosen.add(rec["screen_index"])
            if len(selected) >= int(n_refine):
                break
    return selected


def optimize_one_forecast_start(
    K: int,
    folds: list[dict[str, Any]],
    p0: np.ndarray,
    maxfev: int,
    xtol: float,
    ftol: float,
    memo: dict[tuple[int, tuple[float, ...]], dict[str, Any] | None],
) -> dict[str, Any]:
    def obj(x):
        return forecast_objective_value(np.asarray(x, float), K, folds, memo)

    t0 = time.time()
    res = minimize(
        obj,
        canonical_params(p0, K).ravel(),
        method="Powell",
        bounds=_kernel_bounds(K),
        options={
            "maxfev": int(maxfev),
            "maxiter": int(MAXITER_BY_K[K]),
            "xtol": float(xtol),
            "ftol": float(ftol),
            "disp": False,
        },
    )
    p = canonical_params(np.asarray(res.x, float), K)
    ev = evaluate_forecast_objective(p, K, folds, memo=memo, return_details=False)
    f = float(ev["objective"]) if ev is not None else 1e6
    return {
        "objective": f,
        "params": p,
        "kernels": kernels_from_params(p, K),
        "success": bool(res.success),
        "message": str(res.message),
        "nfev": int(getattr(res, "nfev", -1)),
        "nit": int(getattr(res, "nit", -1)),
        "elapsed_s": float(time.time()-t0),
    }


def fit_forecast_K(
    K: int,
    folds: list[dict[str, Any]],
    n_screen: int,
    n_refine: int,
    n_polish: int,
    base_maxfev: int,
    polish_maxfev: int,
    workers: int,
    v39_params: np.ndarray | None,
    best_k2_params: np.ndarray | None,
    seed: int,
) -> dict[str, Any]:
    memo: dict[tuple[int, tuple[float, ...]], dict[str, Any] | None] = {}
    pool = make_forecast_screen_pool(
        K, n_screen, seed,
        v39_params=v39_params,
        best_k2_params=best_k2_params,
    )
    scored, screen_trace = evaluate_screen_pool(K, folds, pool, workers, memo)
    starts = select_diverse_screen_starts(scored, K, n_refine)
    if not starts:
        raise RuntimeError(f"No valid screen starts for K={K}")

    print(
        f"[FORECAST FIT] K={K}: screen={len(pool)}, "
        f"refine={len(starts)}, base maxfev={base_maxfev}"
    )
    endpoints: dict[int, dict[str, Any]] = {}
    trace_rows = screen_trace.to_dict("records")

    for rr, st in enumerate(starts):
        out = optimize_one_forecast_start(
            K, folds, st["params"],
            base_maxfev, BASE_XTOL, BASE_FTOL, memo
        )
        endpoints[rr] = out
        trace_rows.append({
            "restart": rr,
            "stage": "refine",
            "start_type": st["start_type"],
            "screen_index": st["screen_index"],
            "screen_objective": st["objective"],
            "objective": out["objective"],
            "success": out["success"],
            "nfev": out["nfev"],
            "nit": out["nit"],
            "elapsed_s": out["elapsed_s"],
            "params_json": json.dumps(out["params"].tolist()),
            "message": out["message"],
        })
        print(
            f"    refine {rr+1:02d}/{len(starts):02d}: "
            f"{st['start_type']:<18} {st['objective']:.5f} -> "
            f"{out['objective']:.5f} ({out['elapsed_s']:.1f}s)"
        )

    # Second-pass precision on only the top requested endpoints.
    order = sorted(endpoints, key=lambda r: endpoints[r]["objective"])
    for rr in order[:min(int(n_polish), len(order))]:
        base = endpoints[rr]
        pol = optimize_one_forecast_start(
            K, folds, base["params"],
            polish_maxfev, POLISH_XTOL_V40, POLISH_FTOL_V40, memo
        )
        trace_rows.append({
            "restart": rr,
            "stage": "polish",
            "start_type": "polish_top",
            "screen_index": -1,
            "screen_objective": math.nan,
            "objective": pol["objective"],
            "success": pol["success"],
            "nfev": pol["nfev"],
            "nit": pol["nit"],
            "elapsed_s": pol["elapsed_s"],
            "params_json": json.dumps(pol["params"].tolist()),
            "message": pol["message"],
        })
        if pol["objective"] <= base["objective"] + 1e-12:
            endpoints[rr] = pol

    best_r = min(endpoints, key=lambda r: endpoints[r]["objective"])
    best = endpoints[best_r]
    detailed = evaluate_forecast_objective(
        best["params"], K, folds, memo=None, return_details=True
    )
    if detailed is None:
        raise RuntimeError(f"Best K={K} failed detailed re-evaluation")
    best["forecast_details"] = detailed

    ref = np.asarray(best["kernels"], float)
    shape_rows = []
    endpoint_rows = []
    for rr, out in sorted(endpoints.items()):
        _, mtv, xtv = align_kernel_sets(ref, np.asarray(out["kernels"], float))
        gap = float(out["objective"] - best["objective"])
        endpoint_rows.append({
            "restart": rr,
            "objective": out["objective"],
            "objective_gap": gap,
            "success": out["success"],
            "nfev": out["nfev"],
            "nit": out["nit"],
            "elapsed_s": out["elapsed_s"],
            "params_json": json.dumps(out["params"].tolist()),
        })
        shape_rows.append({
            "restart": rr,
            "objective": out["objective"],
            "objective_gap": gap,
            "mean_TV_to_best": mtv,
            "max_TV_to_best": xtv,
            "within_0p1pp": bool(gap <= 0.001 + 1e-12),
            "within_0p2pp": bool(gap <= 0.002 + 1e-12),
        })

    # Scientific assertions on the selected kernel.
    p = canonical_params(best["params"], K)
    if not np.all(np.diff(p[:, 0]) >= -1e-12):
        raise AssertionError("Kernel order is not deterministic by mean lifetime")
    if np.any(p[:, 0] < MEAN_BOUNDS[0]-1e-12) or np.any(p[:, 0] > MEAN_BOUNDS[1]+1e-12):
        raise AssertionError("Kernel mean outside inherited V39 bounds")
    if np.any(p[:, 1] < STD_BOUNDS[0]-1e-12) or np.any(p[:, 1] > STD_BOUNDS[1]+1e-12):
        raise AssertionError("Kernel std outside inherited V39 bounds")
    if not np.allclose(np.asarray(best["kernels"]).sum(axis=1), 1.0, atol=1e-10):
        raise AssertionError("Kernel weights do not sum to 1")

    return {
        "K": K,
        "best_restart": int(best_r),
        "best": best,
        "endpoint_summary": pd.DataFrame(endpoint_rows).sort_values("objective"),
        "restart_shape": pd.DataFrame(shape_rows).sort_values("objective"),
        "trace": pd.DataFrame(trace_rows),
    }


def _fit_cache_key_forecast(
    input_sha256: str,
    optimization_sha256: str,
    K: int,
    n_screen: int,
    n_refine: int,
    n_polish: int,
    base_maxfev: int,
    polish_maxfev: int,
    quick: bool,
    exclude_identity_fail: bool,
) -> str:
    payload = {
        "schema": OPTIMIZATION_CACHE_SCHEMA,
        "input_sha256": input_sha256,
        "optimization_sha256": optimization_sha256,
        "K": int(K),
        "folds": list(PRE2020_FOLDS),
        "screen": int(n_screen),
        "refine": int(n_refine),
        "polish": int(n_polish),
        "base_maxfev": int(base_maxfev),
        "polish_maxfev": int(polish_maxfev),
        "base_xtol": BASE_XTOL,
        "base_ftol": BASE_FTOL,
        "polish_xtol": POLISH_XTOL_V40,
        "polish_ftol": POLISH_FTOL_V40,
        "diversity": SCREEN_DIVERSITY_V40,
        "cache_decimals": OBJECTIVE_CACHE_DECIMALS,
        "quick": bool(quick),
        "exclude_identity_fail": bool(exclude_identity_fail),
        "mean_bounds": list(MEAN_BOUNDS),
        "std_bounds": list(STD_BOUNDS),
        "max_lag": MAX_LAG,
        "home_bounds": list(HOME_SCRAP_BOUNDS),
        "beta_sum_upper": OLD_SCRAP_BETA_SUM_UPPER,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fit_forecast_K_cached(
    *,
    input_sha256: str,
    optimization_sha256: str,
    K: int,
    folds: list[dict[str, Any]],
    n_screen: int,
    n_refine: int,
    n_polish: int,
    base_maxfev: int,
    polish_maxfev: int,
    workers: int,
    v39_params: np.ndarray | None,
    best_k2_params: np.ndarray | None,
    quick: bool,
    exclude_identity_fail: bool,
    use_cache: bool,
    rebuild: bool,
) -> dict[str, Any]:
    key = _fit_cache_key_forecast(
        input_sha256, optimization_sha256, K,
        n_screen, n_refine, n_polish, base_maxfev, polish_maxfev,
        quick, exclude_identity_fail,
    )
    path = FIT_CACHE_DIR / f"K{K}_{key[:24]}.pkl"
    if use_cache and not rebuild and path.is_file():
        try:
            with path.open("rb") as f:
                w = pickle.load(f)
            if isinstance(w, dict) and w.get("cache_key") == key:
                print(f"[FIT CACHE HIT] K={K}: {path.name}")
                return w["result"]
        except Exception as exc:
            print(f"[FIT CACHE INVALID] {path.name}: {exc}")

    out = fit_forecast_K(
        K=K, folds=folds, n_screen=n_screen, n_refine=n_refine,
        n_polish=n_polish, base_maxfev=base_maxfev,
        polish_maxfev=polish_maxfev, workers=workers,
        v39_params=v39_params, best_k2_params=best_k2_params,
        seed=SOBOL_SEED + 4000*K,
    )
    if use_cache:
        try:
            _atomic_pickle_dump({
                "cache_key": key,
                "created_unix": time.time(),
                "result": out,
            }, path)
            print(f"[FIT CACHE WRITE] {path.name}")
        except Exception as exc:
            print(f"[FIT CACHE WRITE SKIPPED] {exc}")
    return out


def bootstrap_K_selection(
    country_scores: pd.DataFrame,
    objective_summary: pd.DataFrame,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Country-cluster bootstrap: a sampled country carries all available fold rows.
    If K2 is within one SE of K3 (when K3 is point-best), choose K2.
    """
    Ks = sorted(int(x) for x in objective_summary.K.unique())
    countries = sorted(country_scores.country.astype(str).unique())
    rng = np.random.default_rng(seed)

    point = {
        int(r.K): float(r.best_objective_combined_pooled_wape)
        for _, r in objective_summary.iterrows()
    }
    boot = np.full((reps, len(Ks)), np.nan, float)

    grouped = {
        (K, c): country_scores[
            (country_scores.K == K)
            & (country_scores.country.astype(str) == c)
        ]
        for K in Ks for c in countries
    }

    for b in range(reps):
        samp = rng.choice(countries, size=len(countries), replace=True)
        for j, K in enumerate(Ks):
            ae = 0.0
            den = 0.0
            for c in samp:
                g = grouped[(K, c)]
                if g.empty:
                    continue
                ae += float(g.numerator_AE.sum())
                den += float(g.denominator_G.sum())
            if den > 1e-12:
                boot[b, j] = ae/den

    se = {K: float(np.nanstd(boot[:, j], ddof=1)) for j, K in enumerate(Ks)}
    best_K = min(Ks, key=lambda k: point[k])

    if best_K == 2:
        selected_K = 2
    else:
        threshold = point[best_K] + se[best_K]
        selected_K = 2 if point.get(2, math.inf) <= threshold + 1e-12 else best_K

    rows = []
    threshold = point[best_K] + se[best_K]
    for j, K in enumerate(Ks):
        rows.append({
            "K": K,
            "point_pre2020_pooled_wape": point[K],
            "bootstrap_se": se[K],
            "bootstrap_p2p5": float(np.nanpercentile(boot[:, j], 2.5)),
            "bootstrap_p97p5": float(np.nanpercentile(boot[:, j], 97.5)),
            "selected_by_point": bool(K == best_K),
            "one_se_threshold": threshold,
            "within_one_se": bool(point[K] <= threshold + 1e-12),
            "selected_K_one_se": bool(K == selected_K),
        })

    bdf = pd.DataFrame({"replicate": np.arange(reps, dtype=int)})
    for j, K in enumerate(Ks):
        bdf[f"K{K}_pooled_wape"] = boot[:, j]
    if 2 in Ks and 3 in Ks:
        bdf["K3_minus_K2"] = bdf["K3_pooled_wape"] - bdf["K2_pooled_wape"]
    return pd.DataFrame(rows), bdf


def fit_final_static_coefficients(
    kernels: np.ndarray,
    annual_cache: dict[str, dict[str, np.ndarray]],
    names: list[str],
    calibration_names: set[str],
) -> pd.DataFrame:
    """Inherited static weighted-L1 country fit, frozen at train<=2019."""
    return fit_params_all(kernels, annual_cache, names, calibration_names)


def add_beta_boundary_diagnostics(coeff: pd.DataFrame, K: int) -> pd.DataFrame:
    if coeff.empty:
        return pd.DataFrame()
    d = coeff.copy()
    beta_cols = [f"beta_kernel_{j}" for j in range(1, K+1)]
    B = d[beta_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    d["beta_sum"] = np.nansum(B, axis=1)
    d["n_beta_at_zero"] = np.sum(np.isfinite(B) & (B <= 1e-10), axis=1)
    d["beta_sum_at_upper_bound"] = np.isclose(
        d["beta_sum"].to_numpy(float), OLD_SCRAP_BETA_SUM_UPPER,
        atol=1e-8, rtol=0
    )
    d["K"] = int(K)
    return d


def attach_prediction_weights(
    pred: pd.DataFrame,
    annual_cache: dict[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    if pred.empty:
        return pred
    rows = []
    for c, d in annual_cache.items():
        for y, w in zip(d["years"], d["W"]):
            rows.append({"country": c, "year": int(y), "fit_weight": numeric(w)})
    wm = pd.DataFrame(rows)
    return pred.merge(wm, on=["country", "year"], how="left")


def summarize_oos_model(
    scores: pd.DataFrame,
    persistence_scores: pd.DataFrame,
    linear_scores: pd.DataFrame,
    K: int,
) -> dict[str, Any]:
    g = scores[scores.K == K].copy()
    valid = g[np.isfinite(pd.to_numeric(g["holdout_wape"], errors="coerce"))]
    den = float(g.holdout_abs_observed.sum())
    model_ae = float(g.holdout_abs_error.sum())
    pooled = model_ae/den if den > 1e-12 else math.nan

    p = persistence_scores.copy()
    pden = float(p.holdout_abs_observed.sum()) if not p.empty else math.nan
    pae = float(p.holdout_abs_error.sum()) if not p.empty else math.nan
    pwape = pae/pden if pden and pden > 1e-12 else math.nan

    l = linear_scores.copy()
    lden = float(l.holdout_abs_observed.sum()) if not l.empty else math.nan
    lae = float(l.holdout_abs_error.sum()) if not l.empty else math.nan
    lwape = lae/lden if lden and lden > 1e-12 else math.nan

    merged = g[["country", "holdout_wape"]].merge(
        p[["country", "holdout_wape"]].rename(
            columns={"holdout_wape": "persistence_wape"}
        ),
        on="country", how="inner"
    )
    beat = (
        float((merged.holdout_wape < merged.persistence_wape).mean())
        if len(merged) else math.nan
    )
    return {
        "K": K,
        "pooled_wape": pooled,
        "mean_country_wape": float(valid.holdout_wape.mean()) if len(valid) else math.nan,
        "median_country_wape": float(valid.holdout_wape.median()) if len(valid) else math.nan,
        "persistence_pooled_wape": pwape,
        "last5_linear_pooled_wape": lwape,
        "pooled_skill_vs_persistence": (
            1.0-model_ae/pae if math.isfinite(pae) and pae > 1e-12 else math.nan
        ),
        "pct_countries_beating_persistence": beat,
        "n_countries": int(len(valid)),
    }


def horizon_skill_table(
    model_pred: pd.DataFrame,
    persistence_pred: pd.DataFrame,
    K: int,
) -> pd.DataFrame:
    """
    h=1..5 pooled WAPE and skill_h = 1 - AE_model_h/AE_persistence_h.
    Uses the same inherited quality weights as model scoring.
    """
    m = model_pred[model_pred.K == K].copy()
    p = persistence_pred.copy()
    if m.empty or p.empty:
        return pd.DataFrame()

    p = p[p.candidate_id == "last_value"].copy()
    p = p.rename(columns={
        "predicted_G_kt": "persistence_predicted_G_kt",
        "observed_G_kt": "persistence_observed_G_kt",
    })
    keep = [
        "country", "year", "persistence_predicted_G_kt",
        "persistence_observed_G_kt", "fit_weight",
    ]
    p = p[[c for c in keep if c in p.columns]]
    if "fit_weight" in m.columns and "fit_weight" in p.columns:
        p = p.drop(columns=["fit_weight"])

    z = m.merge(p, on=["country", "year"], how="inner")
    z["horizon"] = z["year"].astype(int) - FINAL_TRAIN_END

    rows = []
    for h in range(1, 6):
        g = z[z.horizon == h].copy()
        w = pd.to_numeric(g.fit_weight, errors="coerce").to_numpy(float)
        obs = pd.to_numeric(g.observed_G_kt, errors="coerce").to_numpy(float)
        mp = pd.to_numeric(g.predicted_G_kt, errors="coerce").to_numpy(float)
        pp = pd.to_numeric(g.persistence_predicted_G_kt, errors="coerce").to_numpy(float)
        good = np.isfinite(w)&(w>0)&np.isfinite(obs)&np.isfinite(mp)&np.isfinite(pp)
        mae = float(np.sum(w[good]*np.abs(obs[good]-mp[good]))) if good.any() else 0.0
        pae = float(np.sum(w[good]*np.abs(obs[good]-pp[good]))) if good.any() else 0.0
        den = float(np.sum(w[good]*np.abs(obs[good]))) if good.any() else 0.0
        rows.append({
            "K": K,
            "horizon": h,
            "year": FINAL_TRAIN_END+h,
            "model_AE": mae,
            "persistence_AE": pae,
            "denominator_G": den,
            "model_pooled_wape": mae/den if den > 1e-12 else math.nan,
            "persistence_pooled_wape": pae/den if den > 1e-12 else math.nan,
            "skill_vs_persistence": 1.0-mae/pae if pae > 1e-12 else math.nan,
            "n_country_years": int(good.sum()),
        })

    # pooled h=1..5 row
    g = z[z.horizon.between(1, 5)].copy()
    w = pd.to_numeric(g.fit_weight, errors="coerce").to_numpy(float)
    obs = pd.to_numeric(g.observed_G_kt, errors="coerce").to_numpy(float)
    mp = pd.to_numeric(g.predicted_G_kt, errors="coerce").to_numpy(float)
    pp = pd.to_numeric(g.persistence_predicted_G_kt, errors="coerce").to_numpy(float)
    good = np.isfinite(w)&(w>0)&np.isfinite(obs)&np.isfinite(mp)&np.isfinite(pp)
    mae = float(np.sum(w[good]*np.abs(obs[good]-mp[good]))) if good.any() else 0.0
    pae = float(np.sum(w[good]*np.abs(obs[good]-pp[good]))) if good.any() else 0.0
    den = float(np.sum(w[good]*np.abs(obs[good]))) if good.any() else 0.0
    rows.append({
        "K": K,
        "horizon": 0,
        "year": "all_2020_2024",
        "model_AE": mae,
        "persistence_AE": pae,
        "denominator_G": den,
        "model_pooled_wape": mae/den if den > 1e-12 else math.nan,
        "persistence_pooled_wape": pae/den if den > 1e-12 else math.nan,
        "skill_vs_persistence": 1.0-mae/pae if pae > 1e-12 else math.nan,
        "n_country_years": int(good.sum()),
    })
    return pd.DataFrame(rows)


def major_country_component_drift(pred: pd.DataFrame) -> pd.DataFrame:
    if pred.empty:
        return pd.DataFrame()
    countries = [
        "China", "United States", "Germany", "Italy", "France", "Japan",
        "South Korea", "India", "Russia", "Brazil", "Mexico",
    ]
    d = pred[pred.country.isin(countries)].copy()
    if d.empty:
        return d
    component_cols = [
        c for c in d.columns
        if c.startswith("kernel_") and c.endswith("_component_kt")
    ]
    rows = []
    for (K, country, year), g in d.groupby(["K", "country", "year"]):
        r = g.iloc[0]
        total_release = sum(numeric(r.get(c, 0.0)) for c in component_cols)
        prompt = numeric(r.get("alpha_production")) * math.nan
        # Q itself is not included by inherited prediction_table, so report release
        # components and residual drift, which are sufficient to diagnose runaway.
        rows.append({
            "K": int(K),
            "country": country,
            "year": int(year),
            "observed_G_kt": numeric(r.observed_G_kt),
            "predicted_G_kt": numeric(r.predicted_G_kt),
            "residual_kt": numeric(r.predicted_G_kt)-numeric(r.observed_G_kt),
            "release_components_total_kt": total_release,
            **{c: numeric(r.get(c)) for c in component_cols},
        })
    return pd.DataFrame(rows)


def plot_forecast_selected_kernels(results: dict[int, dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), squeeze=False)
    for ax, K in zip(axes[0], K_CANDIDATES):
        res = results[K]
        kernels = np.asarray(res["best"]["kernels"], float)
        diag = kernel_diagnostics(kernels, res["best"]["params"])
        for j in range(K):
            rr = diag.iloc[j]
            ax.plot(
                LAGS, kernels[j], linewidth=2,
                label=f"H{j+1}: mean={rr.mean_parameter_years:.1f}, std={rr.std_parameter_years:.1f}"
            )
        ax.set_title(f"K={K} | pre-2020 pooled forecast WAPE={res['best']['objective']:.3f}")
        ax.set_xlabel("Lag (years)")
        ax.set_ylabel("Normalized kernel weight")
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.suptitle("Forecast-selected globally shared lifetime kernels")
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_pre2020_fold_comparison(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    x = np.arange(len(summary))
    width = .34
    ax.bar(x-width/2, 100*summary.fold1_pooled_wape, width, label="2010-2014")
    ax.bar(x+width/2, 100*summary.fold2_pooled_wape, width, label="2015-2019")
    ax.set_xticks(x, [f"K={int(k)}" for k in summary.K])
    ax.set_ylabel("Fold pooled WAPE (%)")
    ax.set_title("Pre-2020 rolling-origin forecast performance")
    ax.grid(axis="y", alpha=.15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_oos_summary(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    d = summary.sort_values("K")
    x = np.arange(len(d))
    width = .35
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    ax.bar(x-width/2, 100*d.pooled_wape, width, label="Model")
    ax.bar(x+width/2, 100*d.persistence_pooled_wape, width, label="Last value")
    ax.set_xticks(x, [f"K={int(k)}" for k in d.K])
    ax.set_ylabel("2020-2024 pooled WAPE (%)")
    ax.set_title("External OOS confirmation")
    ax.grid(axis="y", alpha=.15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_major_country_oos(pred: pd.DataFrame, path: Path) -> None:
    if pred.empty:
        return
    countries = [
        "China", "United States", "Germany", "Italy", "France", "Japan",
        "South Korea", "India", "Russia", "Brazil", "Mexico",
    ]
    with PdfPages(path) as pdf:
        for K in K_CANDIDATES:
            dk = pred[pred.K == K]
            for c in countries:
                g = dk[dk.country == c].sort_values("year")
                if g.empty:
                    continue
                fig, ax = plt.subplots(figsize=(8.7, 4.6))
                ax.plot(
                    g.year, g.observed_G_kt/1000,
                    marker="o", linewidth=2.2, label="Observed"
                )
                ax.plot(
                    g.year, g.predicted_G_kt/1000,
                    marker="o", linestyle="--", linewidth=1.7,
                    label=f"Forecast-selected K={K}"
                )
                ax.set_title(f"{c} — 2020-2024 external OOS")
                ax.set_xlabel("Year")
                ax.set_ylabel("Scrap generation (Mt)")
                ax.grid(alpha=.15)
                ax.legend()
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)



def full_history_prediction_table(
    kernels: np.ndarray,
    cparams: pd.DataFrame,
    annual_cache: dict[str, dict[str, np.ndarray]],
    K: int,
    method_id: str,
) -> pd.DataFrame:
    """
    Full 1990-2024 fitted + external-OOS trajectory for visualization/reporting.

    IMPORTANT: this function is reporting-only.  It never enters kernel
    optimization, K selection, coefficient estimation, or OOS scoring.
    Coefficients supplied here have already been fit on <=2019 only.
    """
    if cparams.empty:
        return pd.DataFrame()

    pmap = cparams.set_index("country").to_dict("index")
    kernels = np.asarray(kernels, float)
    rows = []

    for c, d in annual_cache.items():
        if c not in pmap:
            continue
        r = pmap[c]
        years = np.asarray(d["years"], int)
        beta = np.array(
            [numeric(r.get(f"beta_kernel_{j}", 0.0)) for j in range(1, K + 1)],
            float,
        )
        R = np.asarray(d["T"], float) @ kernels.T
        qcomp = float(r["alpha_production"]) * np.asarray(d["Q"], float)
        pred = qcomp + R @ beta

        for ii, year in enumerate(years):
            if year < FIT_YEAR_MIN or year > FINAL_TEST_END:
                continue
            # Keep a row whenever the model prediction is defined.  Observed G may
            # be missing for a few country-years and remains NaN rather than being
            # silently imputed.
            if not math.isfinite(numeric(pred[ii])):
                continue

            obs = numeric(d["G"][ii])
            row = {
                "candidate_id": method_id,
                "K": int(K),
                "country": c,
                "year": int(year),
                "period": "fit_1990_2019" if year <= FINAL_TRAIN_END else "oos_2020_2024",
                "is_training_period": bool(year <= FINAL_TRAIN_END),
                "is_oos_period": bool(FINAL_TEST_START <= year <= FINAL_TEST_END),
                "observed_G_kt": obs,
                "predicted_G_kt": numeric(pred[ii]),
                "residual_obs_minus_model_kt": (
                    obs - numeric(pred[ii]) if math.isfinite(obs) else math.nan
                ),
                "Q_component_kt": numeric(qcomp[ii]),
                "alpha_production": numeric(r["alpha_production"]),
                "fit_weight": numeric(d["W"][ii]),
            }
            for j in range(K):
                row[f"kernel_{j+1}_component_kt"] = numeric(R[ii, j] * beta[j])
                row[f"beta_kernel_{j+1}"] = numeric(beta[j])
            rows.append(row)

    return pd.DataFrame(rows)


def _country_score_map(scores: pd.DataFrame, K: int) -> dict[str, dict[str, Any]]:
    if scores.empty:
        return {}
    d = scores[scores.K == K].copy() if "K" in scores.columns else scores.copy()
    return d.set_index("country").to_dict("index") if not d.empty else {}


def plot_all_country_full_history_fits(
    full_pred: pd.DataFrame,
    scores: pd.DataFrame,
    K: int,
    path: Path,
) -> None:
    """
    One page per country, restoring the earlier full-history visualization:
      1) observed vs fitted/predicted annual series + MA5 display-only curves,
      2) prompt / kernel contribution decomposition,
      3) residuals.

    1990-2019 is explicitly labeled FIT and 2020-2024 is shaded as external OOS.
    """
    d = full_pred[full_pred.K == K].copy()
    if d.empty:
        return
    smap = _country_score_map(scores, K)

    with PdfPages(path) as pdf:
        for country, g in d.groupby("country"):
            g = g.sort_values("year").copy()
            obs = pd.Series(
                pd.to_numeric(g.observed_G_kt, errors="coerce").to_numpy(float),
                index=g.year.to_numpy(int),
            )
            pred = pd.Series(
                pd.to_numeric(g.predicted_G_kt, errors="coerce").to_numpy(float),
                index=g.year.to_numpy(int),
            )
            obs_ma = calendar_ma(obs, 5)
            pred_ma = calendar_ma(pred, 5)
            resid = obs - pred
            resid_ma = calendar_ma(resid, 5)

            sr = smap.get(country, {})
            train_w = numeric(sr.get("train_wape", math.nan))
            test_w = numeric(sr.get("holdout_wape", math.nan))

            fig, axes = plt.subplots(
                3, 1, figsize=(9.8, 8.6), sharex=True,
                gridspec_kw={"height_ratios": [2.05, 1.35, 0.9]},
            )

            # Panel 1: observed + model across BOTH fit and OOS periods.
            ax = axes[0]
            ax.plot(
                g.year, g.observed_G_kt / 1000,
                linewidth=0.8, alpha=0.28, label="Observed annual",
            )
            ax.plot(
                g.year, g.predicted_G_kt / 1000,
                linewidth=0.85, alpha=0.38, label=f"K={K} model annual",
            )
            ax.plot(
                obs_ma.index, obs_ma.values / 1000,
                linewidth=2.0, label="Observed MA5 (display only)",
            )
            ax.plot(
                pred_ma.index, pred_ma.values / 1000,
                linewidth=1.8, linestyle="--",
                label=f"K={K} model MA5 (display only)",
            )
            ax.axvline(FINAL_TEST_START, linestyle=":", linewidth=1.1)
            ax.axvspan(FINAL_TEST_START, FINAL_TEST_END, alpha=0.06)
            ax.text(
                0.012, 0.03, "FIT: 1990–2019",
                transform=ax.transAxes, fontsize=7.5, va="bottom",
            )
            ax.text(
                0.985, 0.03, "External OOS: 2020–2024",
                transform=ax.transAxes, fontsize=7.5, va="bottom", ha="right",
            )
            metrics = []
            if math.isfinite(train_w):
                metrics.append(f"fit WAPE {100*train_w:.1f}%")
            if math.isfinite(test_w):
                metrics.append(f"2020–24 WAPE {100*test_w:.1f}%")
            ttl = f"{country} — reconstruction-selected K={K}"
            if metrics:
                ttl += " | " + ", ".join(metrics)
            ax.set_title(ttl, fontsize=10)
            ax.set_ylabel("Scrap generation G (Mt)")
            ax.grid(alpha=0.12)
            ax.legend(fontsize=7, ncol=2)

            # Panel 2: component decomposition over full visible history.
            ax = axes[1]
            years = g.year.to_numpy(int)
            comps = [
                np.nan_to_num(
                    pd.to_numeric(g.Q_component_kt, errors="coerce").to_numpy(float) / 1000,
                    nan=0.0,
                )
            ]
            labels = [r"$\alpha Q$"]
            for j in range(1, K + 1):
                col = f"kernel_{j}_component_kt"
                comps.append(
                    np.nan_to_num(
                        pd.to_numeric(g[col], errors="coerce").to_numpy(float) / 1000,
                        nan=0.0,
                    )
                )
                labels.append(rf"$\beta_{j}R_{j}$")
            ax.stackplot(years, comps, labels=labels, alpha=0.72)
            ax.axvline(FINAL_TEST_START, linestyle=":", linewidth=1.0)
            ax.axvspan(FINAL_TEST_START, FINAL_TEST_END, alpha=0.06)
            ax.set_ylabel("Modeled contribution (Mt)")
            ax.set_title("Component decomposition", fontsize=9)
            ax.grid(axis="y", alpha=0.10)
            ax.legend(fontsize=7, ncol=max(2, K + 1), loc="upper left")

            # Show static coefficients on the component panel.
            try:
                alpha = float(g.alpha_production.iloc[0])
                betas = [
                    float(g[f"beta_kernel_{j}"].iloc[0])
                    for j in range(1, K + 1)
                ]
                txt = rf"$\alpha$={alpha:.3f}; " + ", ".join(
                    rf"$\beta_{j}$={b:.3f}" for j, b in enumerate(betas, 1)
                )
                ax.text(
                    0.995, 0.98, txt,
                    transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.86),
                )
            except Exception:
                pass

            # Panel 3: residuals across fit and OOS.
            ax = axes[2]
            ax.axhline(0, linewidth=0.8)
            ax.plot(
                resid.index, resid.values / 1000,
                linewidth=0.8, alpha=0.34, label="Annual residual",
            )
            ax.plot(
                resid_ma.index, resid_ma.values / 1000,
                linewidth=1.7, label="Residual MA5",
            )
            ax.axvline(FINAL_TEST_START, linestyle=":", linewidth=1.0)
            ax.axvspan(FINAL_TEST_START, FINAL_TEST_END, alpha=0.06)
            ax.set_ylabel("Obs − model (Mt)")
            ax.set_xlabel("Year")
            ax.set_title("Residual", fontsize=9)
            ax.grid(alpha=0.12)
            ax.legend(fontsize=7)

            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def plot_major_country_full_history_grid(
    full_pred: pd.DataFrame,
    scores: pd.DataFrame,
    K: int,
    path: Path,
) -> None:
    """
    Compact earlier-style overview for the largest / diagnostic countries.
    """
    d = full_pred[full_pred.K == K].copy()
    countries = [c for c in MAJOR_COUNTRIES if c in set(d.country)]
    if not countries:
        return
    smap = _country_score_map(scores, K)

    ncols = 3
    nrows = int(math.ceil(len(countries) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(13.2, 3.35*nrows), sharex=True
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, country in zip(axes, countries):
        g = d[d.country == country].sort_values("year")
        obs = pd.Series(
            g.observed_G_kt.to_numpy(float), index=g.year.to_numpy(int)
        )
        pp = pd.Series(
            g.predicted_G_kt.to_numpy(float), index=g.year.to_numpy(int)
        )
        ax.plot(g.year, g.observed_G_kt/1000, linewidth=0.7, alpha=0.24)
        ax.plot(g.year, g.predicted_G_kt/1000, linewidth=0.7, alpha=0.34)
        ax.plot(
            obs.index, calendar_ma(obs, 5).values/1000,
            linewidth=1.8, label="Observed MA5",
        )
        ax.plot(
            pp.index, calendar_ma(pp, 5).values/1000,
            linewidth=1.6, linestyle="--", label=f"K{K} model MA5",
        )
        ax.axvline(FINAL_TEST_START, linestyle=":", linewidth=0.9)
        ax.axvspan(FINAL_TEST_START, FINAL_TEST_END, alpha=0.06)
        sr = smap.get(country, {})
        tw = numeric(sr.get("train_wape", math.nan))
        hw = numeric(sr.get("holdout_wape", math.nan))
        subtitle = []
        if math.isfinite(tw):
            subtitle.append(f"fit {100*tw:.1f}%")
        if math.isfinite(hw):
            subtitle.append(f"OOS {100*hw:.1f}%")
        ax.set_title(
            country + ("\n" + ", ".join(subtitle) if subtitle else ""),
            fontsize=9,
        )
        ax.grid(alpha=0.12)

    for ax in axes[len(countries):]:
        ax.axis("off")
    if len(countries):
        axes[0].legend(fontsize=7)
    fig.suptitle(
        f"Full-history observed vs fitted/predicted — reconstruction-selected K={K}\n"
        "MA5 is visualization only; 2020–2024 shaded as external OOS",
        fontsize=12,
    )
    fig.supxlabel("Year")
    fig.supylabel("Domestic scrap generation (Mt)")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.95))
    fig.savefig(path, dpi=210, bbox_inches="tight")
    plt.close(fig)


def create_result_zip(build_dir: Path, zip_name: str) -> Path:
    target = build_dir / zip_name
    tmp = build_dir / (zip_name + f".tmp_{os.getpid()}")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for p in sorted(build_dir.iterdir()):
            if not p.is_file() or p == target or p == tmp:
                continue
            z.write(p, p.name)
    os.replace(tmp, target)
    return target


def publish_all_files(build_dir: Path, output_dir: Path, meta: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(build_dir.iterdir()) if p.is_file()]
    if not files:
        raise RuntimeError("No build artifacts to publish")
    marker = {
        "status": "in_progress",
        "created_unix": time.time(),
        "publish_mode": "file_by_file_lock_safe",
        "artifacts": [p.name for p in files],
        **meta,
    }
    write_json_retry(output_dir/"PUBLISH_COMPLETE.json", marker)
    new_names = {p.name for p in files}
    for p in files:
        if p.stat().st_size <= 0:
            raise RuntimeError(f"Empty build artifact: {p.name}")
        copy_with_retry(p, output_dir/p.name)
    for old in output_dir.iterdir():
        if old.is_file() and old.name not in new_names and old.name != "PUBLISH_COMPLETE.json":
            try:
                old.unlink()
            except OSError:
                pass
    marker["status"] = "complete"
    marker["completed_unix"] = time.time()
    write_json_retry(output_dir/"PUBLISH_COMPLETE.json", marker)
    return output_dir


def _synthetic_forecast_folds_for_selftest(K: int = 2) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20260821)
    years = np.arange(1990, 2015)
    folds = []
    params = np.array([[6.0, 3.0], [25.0, 6.0]])[:K]
    kernels = kernels_from_params(params, K)

    annual = {}
    for ci, c in enumerate(("A", "B", "C")):
        Q = 1000 + 4*np.arange(len(years)) + 50*ci
        T = rng.uniform(20, 150, size=(len(years), N_LAGS))
        R = T @ kernels.T
        alpha = .10 + .01*ci
        beta = np.array([.25, .18])[:K]
        G = alpha*Q + R@beta
        annual[c] = {
            "years": years.copy(),
            "Q": Q.astype(float),
            "G": G.astype(float),
            "W": np.ones(len(years), float),
            "T": T.astype(float),
            "train": years <= 2009,
            "test": (years >= 2010) & (years <= 2014),
        }
    folds.append({
        "label": "synthetic",
        "train_end": 2009,
        "hold_start": 2010,
        "hold_end": 2014,
        "names": ["A", "B", "C"],
        "annual": annual,
    })
    return folds


def _self_test_v40() -> None:
    folds = _synthetic_forecast_folds_for_selftest(2)
    p = np.array([[6.0, 3.0], [25.0, 6.0]])

    # Cache on/off objective identity.
    a = evaluate_forecast_objective(p, 2, folds, memo=None, return_details=False)
    memo = {}
    b = evaluate_forecast_objective(p, 2, folds, memo=memo, return_details=False)
    c = evaluate_forecast_objective(p, 2, folds, memo=memo, return_details=False)
    assert a is not None and b is not None and c is not None
    assert abs(a["objective"]-b["objective"]) < 1e-12
    assert abs(b["objective"]-c["objective"]) < 1e-12

    # Country row-order invariance.
    rev = [dict(folds[0])]
    rev[0]["names"] = list(reversed(folds[0]["names"]))
    d = evaluate_forecast_objective(p, 2, rev, memo=None, return_details=False)
    assert d is not None
    assert abs(a["objective"]-d["objective"]) < 1e-12

    # Combined objective reconstructed from detailed country rows.
    det = evaluate_forecast_objective(p, 2, folds, memo=None, return_details=True)
    rows = det["country_scores"]
    direct = float(rows.numerator_AE.sum()/rows.denominator_G.sum())
    assert abs(det["objective"]-direct) < 1e-12

    # Kernels normalized, ordered, bounded.
    cp = canonical_params(p, 2)
    kk = kernels_from_params(cp, 2)
    assert np.allclose(kk.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.diff(cp[:, 0]) >= 0)
    assert np.all((cp[:, 0] >= MEAN_BOUNDS[0]) & (cp[:, 0] <= MEAN_BOUNDS[1]))
    assert np.all((cp[:, 1] >= STD_BOUNDS[0]) & (cp[:, 1] <= STD_BOUNDS[1]))




# =============================================================================
# V47 COUNTRY-SPECIFIC K=1..5 DIAGNOSTIC
# =============================================================================

from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import io
import traceback

K_VALUES_V47 = (1, 2, 3, 4, 5)

# Fast but still multi-start budgets.  Country LPs are cheap, so the expensive
# part is only the low-dimensional kernel search.
COUNTRY_SCREEN = {1: 24, 2: 36, 3: 50, 4: 68, 5: 88}
COUNTRY_REFINE = {1: 6, 2: 8, 3: 10, 4: 12, 5: 14}
COUNTRY_MAXFEV = {1: 300, 2: 380, 3: 480, 4: 600, 5: 760}
COUNTRY_MAXITER = {1: 36, 2: 44, 3: 54, 4: 66, 5: 80}
COUNTRY_POLISH_MAXFEV = {1: 220, 2: 280, 3: 360, 4: 440, 5: 540}
COUNTRY_POLISH_MAXITER = {1: 32, 2: 40, 3: 50, 4: 60, 5: 72}

QUICK_SCREEN = {1: 8, 2: 10, 3: 12, 4: 14, 5: 16}
QUICK_REFINE = {1: 2, 2: 2, 3: 2, 4: 2, 5: 3}
QUICK_MAXFEV = {1: 90, 2: 120, 3: 150, 4: 180, 5: 220}
QUICK_MAXITER = {1: 16, 2: 18, 3: 22, 4: 26, 5: 30}
QUICK_POLISH_MAXFEV = {1: 80, 2: 100, 3: 120, 4: 140, 5: 160}
QUICK_POLISH_MAXITER = {1: 16, 2: 18, 3: 22, 4: 26, 5: 30}

PARSIMONY_TOL_PRIMARY = 0.005   # 0.5 percentage point
PARSIMONY_TOL_SENS = 0.010      # 1.0 percentage point

COUNTRY_MIN_TRAIN_POINTS = max(15, MIN_TRAIN_POINTS)
COUNTRY_MIN_HOLDOUT_POINTS = MIN_HOLDOUT_POINTS


def parse_args_v47() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fit country-specific K=1..5 scrap lifetime kernels with 2020-2024 holdout"
    )
    p.add_argument("--input-pickle", help="scrap_stock_core.pkl; default canonical project core")
    p.add_argument("--output-dir", help="optional output directory override")
    p.add_argument("--train-end", type=int, default=2019)
    p.add_argument("--holdout-end", type=int, default=2024)
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2)//2)),
                   help="parallel countries; default=min(4, half CPU count)")
    p.add_argument("--quick", action="store_true",
                   help="smaller nonlinear budgets for exploratory smoke runs")
    p.add_argument("--no-fit-cache", action="store_true")
    p.add_argument("--rebuild-fits", action="store_true")
    p.add_argument("--exclude-tsu-identity-fail", action="store_true")
    p.add_argument("--countries",
                   help="optional comma-separated country subset, e.g. China,Japan,Germany")
    p.add_argument("--write-country-pngs", action="store_true",
                   help="also write individual country PNG pages; PDF is always written")
    return p.parse_args()


def _safe_country_token_v47(country: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(country)).strip("_")
    return s[:80] or "country"


def _country_cache_path_v47(
    input_sha: str,
    country: str,
    train_end: int,
    holdout_end: int,
    quick: bool,
) -> Path:
    payload = {
        "schema": OPTIMIZATION_CACHE_SCHEMA,
        "input_sha256": input_sha,
        "country": country,
        "train_end": int(train_end),
        "holdout_end": int(holdout_end),
        "quick": bool(quick),
        "K_values": list(K_VALUES_V47),
        "max_lag": int(MAX_LAG),
        "mean_bounds": list(MEAN_BOUNDS),
        "std_bounds": list(STD_BOUNDS),
        "home_bounds": list(HOME_SCRAP_BOUNDS),
        "beta_sum_upper": float(OLD_SCRAP_BETA_SUM_UPPER),
        "screen": QUICK_SCREEN if quick else COUNTRY_SCREEN,
        "refine": QUICK_REFINE if quick else COUNTRY_REFINE,
        "maxfev": QUICK_MAXFEV if quick else COUNTRY_MAXFEV,
    }
    key = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    return FIT_CACHE_DIR / f"{_safe_country_token_v47(country)}_{key}.pkl"


def _atomic_pickle_v47(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp_{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _single_country_objective_v47(
    params: np.ndarray,
    K: int,
    d: dict[str, np.ndarray],
    memo: dict[tuple[float, ...], float] | None = None,
) -> float:
    p = canonical_params(params, K)
    key = tuple(np.round(p.ravel(), 8))
    if memo is not None and key in memo:
        return memo[key]
    kernels = kernels_from_params(p, K)
    R = np.asarray(d["T"], float) @ kernels.T
    m = (
        np.asarray(d["train"], bool)
        & np.isfinite(d["Q"])
        & np.isfinite(d["G"])
        & np.isfinite(d["W"])
        & (d["W"] > 0)
        & np.isfinite(R).all(axis=1)
    )
    if int(m.sum()) < COUNTRY_MIN_TRAIN_POINTS:
        val = 1e6
    else:
        sol = solve_country_l1(
            np.asarray(d["Q"])[m],
            R[m],
            np.asarray(d["G"])[m],
            np.asarray(d["W"])[m],
        )
        if sol is None:
            val = 1e6
        else:
            alpha, beta = sol
            pred = alpha*np.asarray(d["Q"])[m] + R[m]@beta
            den = float(np.sum(np.asarray(d["W"])[m]*np.abs(np.asarray(d["G"])[m])))
            ae = float(np.sum(np.asarray(d["W"])[m]*np.abs(np.asarray(d["G"])[m]-pred)))
            val = ae/den if den > 1e-12 else 1e6
    if memo is not None:
        memo[key] = float(val)
    return float(val)


def _fit_country_one_K_v47(
    country: str,
    d: dict[str, np.ndarray],
    K: int,
    prev_best: np.ndarray | None,
    quick: bool,
    seed: int,
) -> dict[str, Any]:
    screen_n = QUICK_SCREEN[K] if quick else COUNTRY_SCREEN[K]
    refine_n = QUICK_REFINE[K] if quick else COUNTRY_REFINE[K]
    maxfev = QUICK_MAXFEV[K] if quick else COUNTRY_MAXFEV[K]
    maxiter = QUICK_MAXITER[K] if quick else COUNTRY_MAXITER[K]
    polish_maxfev = QUICK_POLISH_MAXFEV[K] if quick else COUNTRY_POLISH_MAXFEV[K]
    polish_maxiter = QUICK_POLISH_MAXITER[K] if quick else COUNTRY_POLISH_MAXITER[K]

    pool = make_screen_pool(K, screen_n, seed, prev_best)
    memo: dict[tuple[float, ...], float] = {}

    scored = []
    for pi, st in enumerate(pool):
        f = _single_country_objective_v47(st["params"], K, d, memo)
        scored.append({
            "pool_index": pi,
            "start_type": st["start_type"],
            "params": canonical_params(st["params"], K),
            "objective": float(f),
        })
    scored.sort(key=lambda r: (r["objective"], r["pool_index"]))

    # Good + diverse starts.
    selected = []
    for rec in scored:
        if not selected:
            selected.append(rec)
        else:
            md = min(
                _normalized_param_distance(rec["params"], s["params"], K)
                for s in selected
            )
            if md >= SCREEN_DIVERSITY_MIN:
                selected.append(rec)
        if len(selected) >= refine_n:
            break
    if len(selected) < refine_n:
        used = {x["pool_index"] for x in selected}
        for rec in scored:
            if rec["pool_index"] not in used:
                selected.append(rec)
                used.add(rec["pool_index"])
            if len(selected) >= refine_n:
                break

    bounds = _kernel_bounds(K)
    endpoints = []
    trace = []

    def obj(x):
        return _single_country_objective_v47(np.asarray(x, float), K, d, memo)

    for ri, st in enumerate(selected):
        p0 = canonical_params(st["params"], K)
        t0 = time.time()
        res = minimize(
            obj,
            p0.ravel(),
            method="Powell",
            bounds=bounds,
            options={
                "maxfev": int(maxfev),
                "maxiter": int(maxiter),
                "xtol": float(POWELL_XTOL),
                "ftol": float(POWELL_FTOL),
                "disp": False,
            },
        )
        p1 = canonical_params(np.asarray(res.x, float), K)
        f1 = obj(p1)

        # Powell occasionally worsens a good screen point.  Never discard the
        # better already-evaluated point.
        if float(st["objective"]) < f1:
            pbest = p0
            fbest = float(st["objective"])
            status = "screen_retained"
        else:
            pbest = p1
            fbest = float(f1)
            status = "powell"

        endpoints.append({
            "restart": ri,
            "objective": fbest,
            "params": pbest,
            "success": bool(res.success),
            "status": status,
            "nfev": int(getattr(res, "nfev", -1)),
            "nit": int(getattr(res, "nit", -1)),
            "elapsed_s": float(time.time()-t0),
        })
        trace.append({
            "country": country, "K": K, "restart": ri, "stage": "base",
            "start_type": st["start_type"],
            "screen_objective": float(st["objective"]),
            "objective": fbest,
            "success": bool(res.success),
            "status": status,
            "nfev": int(getattr(res, "nfev", -1)),
            "nit": int(getattr(res, "nit", -1)),
            "elapsed_s": float(time.time()-t0),
            "params_json": json.dumps(pbest.tolist()),
        })

    if not endpoints:
        raise RuntimeError(f"No endpoints for {country} K={K}")

    best = min(endpoints, key=lambda r: (r["objective"], r["restart"]))

    # One polish pass only: fast and stable.
    t0 = time.time()
    res = minimize(
        obj,
        canonical_params(best["params"], K).ravel(),
        method="Powell",
        bounds=bounds,
        options={
            "maxfev": int(polish_maxfev),
            "maxiter": int(polish_maxiter),
            "xtol": float(POLISH_XTOL),
            "ftol": float(POLISH_FTOL),
            "disp": False,
        },
    )
    pp = canonical_params(np.asarray(res.x, float), K)
    fp = obj(pp)
    if fp < best["objective"] - 1e-12:
        best = {
            "restart": int(best["restart"]),
            "objective": float(fp),
            "params": pp,
            "success": bool(res.success),
            "status": "polish",
            "nfev": int(getattr(res, "nfev", -1)),
            "nit": int(getattr(res, "nit", -1)),
            "elapsed_s": float(time.time()-t0),
        }
    trace.append({
        "country": country, "K": K, "restart": int(best["restart"]), "stage": "polish",
        "start_type": "best_endpoint",
        "screen_objective": math.nan,
        "objective": float(fp),
        "success": bool(res.success),
        "status": "polish",
        "nfev": int(getattr(res, "nfev", -1)),
        "nit": int(getattr(res, "nit", -1)),
        "elapsed_s": float(time.time()-t0),
        "params_json": json.dumps(pp.tolist()),
    })

    p = canonical_params(best["params"], K)
    kernels = kernels_from_params(p, K)
    R = np.asarray(d["T"], float) @ kernels.T
    train = np.asarray(d["train"], bool)
    sol = solve_country_l1(
        np.asarray(d["Q"])[train],
        R[train],
        np.asarray(d["G"])[train],
        np.asarray(d["W"])[train],
    )
    if sol is None:
        raise RuntimeError(f"Final LP failed: {country} K={K}")
    alpha, beta = sol

    pred = alpha*np.asarray(d["Q"], float) + R@beta

    def score(mask):
        m = (
            np.asarray(mask, bool)
            & np.isfinite(d["G"])
            & np.isfinite(pred)
            & np.isfinite(d["W"])
            & (d["W"] > 0)
        )
        n = int(m.sum())
        ae = float(np.sum(d["W"][m]*np.abs(d["G"][m]-pred[m]))) if n else 0.0
        den = float(np.sum(d["W"][m]*np.abs(d["G"][m]))) if n else 0.0
        wape = ae/den if den > 1e-12 else math.nan
        return n, ae, den, wape

    train_n, train_ae, train_den, train_wape = score(d["train"])
    hold_n, hold_ae, hold_den, hold_wape = score(d["test"])
    if hold_n < COUNTRY_MIN_HOLDOUT_POINTS:
        hold_wape = math.nan

    h = np.asarray(beta, float) @ kernels
    hsum = float(np.sum(h))
    hnorm = h/hsum if hsum > 1e-12 else np.full(N_LAGS, np.nan)
    mean_age = float(np.sum(LAGS*hnorm)) if np.isfinite(hnorm).all() else math.nan
    var_age = (
        float(np.sum((LAGS-mean_age)**2*hnorm))
        if math.isfinite(mean_age) else math.nan
    )

    kernel_rows = []
    for j in range(K):
        kd = kernel_diagnostics(kernels[[j]], p[[j]]).iloc[0].to_dict()
        kernel_rows.append({
            **kd,
            "country": country,
            "K": K,
            "kernel": j+1,
            "beta": float(beta[j]),
        })

    overlap = pairwise_kernel_table(kernels)
    overlap_rows = []
    if not overlap.empty:
        for _, rr in overlap.iterrows():
            overlap_rows.append({
                "country": country,
                "K": K,
                **rr.to_dict(),
            })

    curve_rows = []
    for li, lag in enumerate(LAGS.astype(int)):
        curve_rows.append({
            "country": country,
            "K": K,
            "lag": int(lag),
            "effective_release_weight": float(h[li]),
            "normalized_release_age_weight": (
                float(hnorm[li]) if np.isfinite(hnorm[li]) else math.nan
            ),
        })

    pred_rows = []
    for ii, year in enumerate(np.asarray(d["years"], int)):
        if year < FIT_YEAR_MIN or year > int(np.max(d["years"])):
            continue
        if not math.isfinite(numeric(pred[ii])):
            continue
        row = {
            "country": country,
            "K": K,
            "year": int(year),
            "period": "train" if bool(d["train"][ii]) else (
                "holdout" if bool(d["test"][ii]) else "other"
            ),
            "observed_G_kt": numeric(d["G"][ii]),
            "predicted_G_kt": numeric(pred[ii]),
            "fit_weight": numeric(d["W"][ii]),
            "Q_component_kt": numeric(alpha*d["Q"][ii]),
        }
        for j in range(K):
            row[f"kernel_{j+1}_component_kt"] = numeric(R[ii,j]*beta[j])
        pred_rows.append(row)

    endpoint_rows = []
    best_obj = float(min(e["objective"] for e in endpoints))
    ref = kernels
    for e in endpoints:
        ek = kernels_from_params(e["params"], K)
        _, mtv, xtv = align_kernel_sets(ref, ek)
        endpoint_rows.append({
            "country": country,
            "K": K,
            "restart": int(e["restart"]),
            "objective": float(e["objective"]),
            "objective_gap": float(e["objective"]-best_obj),
            "success": bool(e["success"]),
            "status": e["status"],
            "mean_TV_to_best": float(mtv),
            "max_TV_to_best": float(xtv),
            "params_json": json.dumps(canonical_params(e["params"],K).tolist()),
        })

    summary = {
        "country": country,
        "K": K,
        "train_n": train_n,
        "train_abs_error": train_ae,
        "train_abs_observed": train_den,
        "train_wape": train_wape,
        "holdout_n": hold_n,
        "holdout_abs_error": hold_ae,
        "holdout_abs_observed": hold_den,
        "holdout_wape": hold_wape,
        "alpha_production": float(alpha),
        "beta_sum": float(np.sum(beta)),
        "effective_response_mass": hsum,
        "effective_mean_release_age": mean_age,
        "effective_std_release_age": math.sqrt(max(var_age,0.0)) if math.isfinite(var_age) else math.nan,
        "effective_mass_lag_1_5": float(np.nansum(hnorm[:5])) if hsum>1e-12 else math.nan,
        "effective_mass_lag_1_10": float(np.nansum(hnorm[:10])) if hsum>1e-12 else math.nan,
        "effective_mass_lag_11_25": float(np.nansum(hnorm[10:25])) if hsum>1e-12 else math.nan,
        "effective_mass_lag_26_35": float(np.nansum(hnorm[25:35])) if hsum>1e-12 else math.nan,
        "best_restart": int(best["restart"]),
        "best_objective": float(best["objective"]),
    }

    coeff = {
        "country": country,
        "K": K,
        "alpha_production": float(alpha),
        "beta_sum": float(np.sum(beta)),
    }
    for j in range(K):
        coeff[f"beta_kernel_{j+1}"] = float(beta[j])

    return {
        "summary": summary,
        "coeff": coeff,
        "kernel_rows": kernel_rows,
        "overlap_rows": overlap_rows,
        "curve_rows": curve_rows,
        "pred_rows": pred_rows,
        "endpoint_rows": endpoint_rows,
        "trace_rows": trace,
        "best_params": p.tolist(),
    }


def _fit_country_all_K_worker_v47(payload: dict[str, Any]) -> dict[str, Any]:
    country = payload["country"]
    d = payload["annual"]
    input_sha = payload["input_sha"]
    train_end = int(payload["train_end"])
    holdout_end = int(payload["holdout_end"])
    quick = bool(payload["quick"])
    use_cache = bool(payload["use_cache"])
    rebuild = bool(payload["rebuild"])

    cp = _country_cache_path_v47(input_sha, country, train_end, holdout_end, quick)
    if use_cache and cp.is_file() and not rebuild:
        try:
            with open(cp, "rb") as f:
                z = pickle.load(f)
            if (z.get("schema") == OPTIMIZATION_CACHE_SCHEMA
                    and not z.get("errors")
                    and {int(r["K"]) for r in z.get("summaries", [])} == set(K_VALUES_V47)):
                z["cache_hit"] = True
                return z
        except Exception:
            pass

    # Suppress noisy scipy/restart logs inside parallel workers.
    sink = io.StringIO()
    result = {
        "schema": OPTIMIZATION_CACHE_SCHEMA,
        "country": country,
        "summaries": [],
        "coefficients": [],
        "kernels": [],
        "overlaps": [],
        "curves": [],
        "predictions": [],
        "endpoints": [],
        "traces": [],
        "errors": [],
        "cache_hit": False,
    }

    prev_best = None
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        for K in K_VALUES_V47:
            try:
                out = _fit_country_one_K_v47(
                    country=country,
                    d=d,
                    K=K,
                    prev_best=prev_best,
                    quick=quick,
                    seed=SOBOL_SEED + 997*K + sum(ord(ch) for ch in country),
                )
                result["summaries"].append(out["summary"])
                result["coefficients"].append(out["coeff"])
                result["kernels"].extend(out["kernel_rows"])
                result["overlaps"].extend(out["overlap_rows"])
                result["curves"].extend(out["curve_rows"])
                result["predictions"].extend(out["pred_rows"])
                result["endpoints"].extend(out["endpoint_rows"])
                result["traces"].extend(out["trace_rows"])
                prev_best = np.asarray(out["best_params"], float)
            except Exception as exc:
                result["errors"].append({
                    "country": country,
                    "K": K,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                })
                # Keep trying higher K from Sobol only.
                prev_best = None

    if use_cache and not result["errors"] and {int(r["K"]) for r in result["summaries"]} == set(K_VALUES_V47):
        _atomic_pickle_v47(result, cp)
    return result


def _country_eligibility_v47(
    annual: dict[str, dict[str,np.ndarray]],
    latest_G: dict[str,float],
) -> pd.DataFrame:
    rows=[]
    for c,d in annual.items():
        train=(
            np.asarray(d["train"],bool)
            & np.isfinite(d["Q"])
            & np.isfinite(d["G"])
            & np.isfinite(d["W"])
            & (d["W"]>0)
            & np.isfinite(d["T"]).all(axis=1)
        )
        test=(
            np.asarray(d["test"],bool)
            & np.isfinite(d["Q"])
            & np.isfinite(d["G"])
            & np.isfinite(d["W"])
            & (d["W"]>0)
            & np.isfinite(d["T"]).all(axis=1)
        )
        ntr=int(train.sum()); nte=int(test.sum())
        reasons=[]
        if ntr < COUNTRY_MIN_TRAIN_POINTS:
            reasons.append("too_few_training_points")
        if not np.isfinite(d["T"][train]).all() if ntr else True:
            reasons.append("lagged_TSU_missing")
        rows.append({
            "country":c,
            "train_points":ntr,
            "holdout_points":nte,
            "latest_observed_G_kt":latest_G.get(c,math.nan),
            "eligible_for_fit":len(reasons)==0,
            "holdout_score_available":nte>=COUNTRY_MIN_HOLDOUT_POINTS,
            "exclusion_reasons":"|".join(reasons),
        })
    return pd.DataFrame(rows).sort_values(
        ["eligible_for_fit","latest_observed_G_kt","country"],
        ascending=[False,False,True]
    )


def _summarize_country_K_v47(
    scores: pd.DataFrame,
    curves: pd.DataFrame,
) -> tuple[pd.DataFrame,pd.DataFrame]:
    rows=[]
    stab_rows=[]
    for country,g in scores.groupby("country",sort=True):
        gg=g.sort_values("K").copy()
        valid_train=gg[np.isfinite(pd.to_numeric(gg.train_wape,errors="coerce"))]
        if valid_train.empty:
            continue
        best_train=float(valid_train.train_wape.min())
        train_best_K=int(valid_train.loc[valid_train.train_wape.idxmin(),"K"])

        within05=valid_train[valid_train.train_wape<=best_train+PARSIMONY_TOL_PRIMARY+1e-12]
        within10=valid_train[valid_train.train_wape<=best_train+PARSIMONY_TOL_SENS+1e-12]
        k05=int(within05.K.min()) if len(within05) else train_best_K
        k10=int(within10.K.min()) if len(within10) else train_best_K

        valid_hold=gg[np.isfinite(pd.to_numeric(gg.holdout_wape,errors="coerce"))]
        hold_best_K=(
            int(valid_hold.loc[valid_hold.holdout_wape.idxmin(),"K"])
            if len(valid_hold) else math.nan
        )
        row={
            "country":country,
            "train_best_K":train_best_K,
            "train_best_wape":best_train,
            "parsimonious_K_within_0p5pp":k05,
            "parsimonious_K_within_1p0pp":k10,
            "holdout_best_K_diagnostic_only":hold_best_K,
            "holdout_best_wape_diagnostic_only":(
                float(valid_hold.holdout_wape.min()) if len(valid_hold) else math.nan
            ),
            "latest_observed_G_kt":numeric(gg.latest_observed_G_kt.iloc[0])
                if "latest_observed_G_kt" in gg.columns else math.nan,
        }
        for K in K_VALUES_V47:
            r=gg[gg.K==K]
            if len(r):
                row[f"K{K}_train_wape"]=numeric(r.train_wape.iloc[0])
                row[f"K{K}_holdout_wape"]=numeric(r.holdout_wape.iloc[0])
                row[f"K{K}_effective_mean_age"]=numeric(r.effective_mean_release_age.iloc[0])
                row[f"K{K}_beta_sum"]=numeric(r.beta_sum.iloc[0])
        rows.append(row)

        # Effective-response stabilization from K to K+1.
        for K in range(1,5):
            a=curves[(curves.country==country)&(curves.K==K)].sort_values("lag")
            b=curves[(curves.country==country)&(curves.K==K+1)].sort_values("lag")
            if len(a)!=MAX_LAG or len(b)!=MAX_LAG:
                continue
            ha=pd.to_numeric(a.effective_release_weight,errors="coerce").to_numpy(float)
            hb=pd.to_numeric(b.effective_release_weight,errors="coerce").to_numpy(float)
            sa=float(np.nansum(ha)); sb=float(np.nansum(hb))
            pa=ha/sa if sa>1e-12 else np.full_like(ha,np.nan)
            pb=hb/sb if sb>1e-12 else np.full_like(hb,np.nan)
            tv=0.5*float(np.nansum(np.abs(pa-pb))) if np.isfinite(pa).all() and np.isfinite(pb).all() else math.nan
            amp=abs(sb-sa)
            stab_rows.append({
                "country":country,
                "K_from":K,
                "K_to":K+1,
                "normalized_effective_curve_TV":tv,
                "effective_response_mass_abs_change":amp,
                "train_wape_improvement_pp":(
                    100*(
                        numeric(gg.loc[gg.K==K,"train_wape"].iloc[0])
                        - numeric(gg.loc[gg.K==K+1,"train_wape"].iloc[0])
                    )
                    if len(gg[gg.K==K]) and len(gg[gg.K==K+1]) else math.nan
                ),
            })

    return pd.DataFrame(rows),pd.DataFrame(stab_rows)


def _global_summary_v47(scores: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for K,g in scores.groupby("K"):
        tr=g[np.isfinite(pd.to_numeric(g.train_wape,errors="coerce"))].copy()
        ho=g[np.isfinite(pd.to_numeric(g.holdout_wape,errors="coerce"))].copy()
        train_den=float(pd.to_numeric(tr.train_abs_observed,errors="coerce").sum())
        hold_den=float(pd.to_numeric(ho.holdout_abs_observed,errors="coerce").sum())
        rows.append({
            "K":int(K),
            "n_train_countries":int(len(tr)),
            "mean_country_train_wape":float(tr.train_wape.mean()) if len(tr) else math.nan,
            "median_country_train_wape":float(tr.train_wape.median()) if len(tr) else math.nan,
            "pooled_train_wape":(
                float(tr.train_abs_error.sum())/train_den if train_den>1e-12 else math.nan
            ),
            "n_holdout_countries":int(len(ho)),
            "mean_country_holdout_wape":float(ho.holdout_wape.mean()) if len(ho) else math.nan,
            "median_country_holdout_wape":float(ho.holdout_wape.median()) if len(ho) else math.nan,
            "pooled_holdout_wape":(
                float(ho.holdout_abs_error.sum())/hold_den if hold_den>1e-12 else math.nan
            ),
        })
    return pd.DataFrame(rows).sort_values("K")


def _latest_G_map_v47(series:dict[str,pd.DataFrame],holdout_end:int)->dict[str,float]:
    out={}
    for c,g in series.items():
        z=g[(g.year<=holdout_end)&g.G.notna()].sort_values("year")
        if len(z):
            out[c]=float(z.iloc[-1].G)
    return out


def _moving_average_display_v47(years:np.ndarray,vals:np.ndarray,window:int=5)->np.ndarray:
    s=pd.Series(vals,index=years,dtype=float)
    return s.rolling(window,center=True,min_periods=max(2,window//2)).mean().to_numpy(float)


def _country_page_v47(
    country:str,
    scores:pd.DataFrame,
    kernels:pd.DataFrame,
    curves:pd.DataFrame,
    predictions:pd.DataFrame,
    country_summary:pd.DataFrame,
) -> plt.Figure:
    sg=scores[scores.country==country].sort_values("K")
    kg=kernels[kernels.country==country].copy()
    cg=curves[curves.country==country].copy()
    pg=predictions[predictions.country==country].copy()

    cs=country_summary[country_summary.country==country]
    kpars=int(cs.parsimonious_K_within_0p5pp.iloc[0]) if len(cs) else 1
    khold=cs.holdout_best_K_diagnostic_only.iloc[0] if len(cs) else math.nan
    latest=numeric(cs.latest_observed_G_kt.iloc[0]) if len(cs) else math.nan

    fig,axes=plt.subplots(2,2,figsize=(12.5,8.6))
    ax=axes[0,0]
    for K in K_VALUES_V47:
        z=cg[cg.K==K].sort_values("lag")
        if len(z):
            ax.plot(z.lag,z.effective_release_weight,linewidth=1.8,label=f"K={K}")
    ax.set_title("Effective release-age response  h(lag)=ΣβH")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)")
    ax.set_ylabel("Effective response weight")
    ax.grid(alpha=.15)
    ax.legend(ncol=3,fontsize=8)

    ax=axes[0,1]
    # Observed once.
    obs=pg.dropna(subset=["observed_G_kt"]).sort_values("year").drop_duplicates("year")
    if len(obs):
        ax.plot(obs.year,obs.observed_G_kt/1000.0,linewidth=2.3,label="Observed")
    for K in K_VALUES_V47:
        z=pg[pg.K==K].sort_values("year")
        if len(z):
            ax.plot(z.year,z.predicted_G_kt/1000.0,linewidth=1.15,alpha=.85,label=f"K={K}")
    if len(pg):
        hold_start=int(pg.loc[pg.period=="holdout","year"].min()) if (pg.period=="holdout").any() else 2020
        hold_end=int(pg.loc[pg.period=="holdout","year"].max()) if (pg.period=="holdout").any() else 2024
        ax.axvspan(hold_start-0.5,hold_end+0.5,alpha=.08)
    ax.set_title("Observed vs K=1..5 fitted / holdout trajectories")
    ax.set_xlabel("Year")
    ax.set_ylabel("Domestic scrap generation (Mt)")
    ax.grid(alpha=.15)
    ax.legend(ncol=3,fontsize=7)

    ax=axes[1,0]
    ax.plot(sg.K,100*sg.train_wape,marker="o",label="Train reconstruction")
    if np.isfinite(pd.to_numeric(sg.holdout_wape,errors="coerce")).any():
        ax.plot(sg.K,100*sg.holdout_wape,marker="o",label="2020-2024 holdout")
    ax.axvline(kpars,linestyle="--",linewidth=1,label=f"Parsimonious K={kpars}")
    ax.set_xticks(list(K_VALUES_V47))
    ax.set_xlabel("K")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Fit improvement vs holdout generalization")
    ax.grid(alpha=.15)
    ax.legend(fontsize=8)

    ax=axes[1,1]
    zz=kg[kg.K==kpars].sort_values("kernel")
    for _,r in zz.iterrows():
        m=numeric(r.mean_parameter_years); s=numeric(r.std_parameter_years)
        beta=numeric(r.beta)
        h=lognormal_kernel(m,s)
        ax.plot(LAGS,beta*h,linewidth=1.8,
                label=f"β{int(r.kernel)}H{int(r.kernel)}  μ={m:.1f}, β={beta:.2f}")
    ax.set_title(f"Weighted latent components for parsimonious K={kpars}")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)")
    ax.set_ylabel("β × kernel weight")
    ax.grid(alpha=.15)
    ax.legend(fontsize=8)

    khold_txt="NA" if not math.isfinite(numeric(khold)) else str(int(khold))
    latest_txt="NA" if not math.isfinite(latest) else f"{latest/1000:.1f} Mt"
    fig.suptitle(
        f"{country} — country-specific K=1..5 diagnostic\n"
        f"Latest G={latest_txt} | parsimonious train K={kpars} | holdout-best K={khold_txt} (diagnostic only)",
        fontsize=13
    )
    fig.tight_layout(rect=(0,0,1,.94))
    return fig


def _write_all_country_pdf_v47(
    path:Path,
    countries:list[str],
    scores:pd.DataFrame,
    kernels:pd.DataFrame,
    curves:pd.DataFrame,
    predictions:pd.DataFrame,
    country_summary:pd.DataFrame,
    png_dir:Path|None=None,
) -> None:
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        for idx,country in enumerate(countries,1):
            fig=_country_page_v47(
                country,scores,kernels,curves,predictions,country_summary
            )
            pdf.savefig(fig,bbox_inches="tight")
            if png_dir is not None:
                png_dir.mkdir(parents=True,exist_ok=True)
                fig.savefig(
                    png_dir/f"{idx:03d}_{_safe_country_token_v47(country)}.png",
                    dpi=170,bbox_inches="tight"
                )
            plt.close(fig)


def _plot_global_K_summary_v47(global_summary:pd.DataFrame,path:Path)->None:
    fig,ax=plt.subplots(figsize=(8.8,5.0))
    ax.plot(global_summary.K,100*global_summary.mean_country_train_wape,
            marker="o",label="Mean country train")
    ax.plot(global_summary.K,100*global_summary.mean_country_holdout_wape,
            marker="o",label="Mean country holdout")
    ax.plot(global_summary.K,100*global_summary.pooled_holdout_wape,
            marker="o",label="Pooled holdout")
    ax.set_xticks(list(K_VALUES_V47))
    ax.set_xlabel("Country-specific K")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Country-specific K=1..5: complexity vs generalization")
    ax.grid(alpha=.15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path,dpi=220,bbox_inches="tight")
    plt.close(fig)


def _plot_K_distribution_v47(summary:pd.DataFrame,path:Path)->None:
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),sharey=True)
    for ax,col,title in [
        (axes[0],"parsimonious_K_within_0p5pp","Smallest K within 0.5 pp of best train"),
        (axes[1],"holdout_best_K_diagnostic_only","Holdout-best K (diagnostic only)"),
    ]:
        vals=pd.to_numeric(summary[col],errors="coerce").dropna().astype(int)
        counts=vals.value_counts().reindex(K_VALUES_V47,fill_value=0)
        ax.bar(list(K_VALUES_V47),counts.values)
        ax.set_xticks(list(K_VALUES_V47))
        ax.set_xlabel("K")
        ax.set_title(title)
        ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Number of countries")
    fig.tight_layout()
    fig.savefig(path,dpi=220,bbox_inches="tight")
    plt.close(fig)


def _plot_top_country_holdout_v47(
    scores:pd.DataFrame,
    summary:pd.DataFrame,
    path:Path,
    n:int=15,
)->None:
    order=summary.sort_values("latest_observed_G_kt",ascending=False).head(n).country.tolist()
    fig,ax=plt.subplots(figsize=(10,max(5.5,.34*len(order)+1.5)))
    y=np.arange(len(order))
    width=.15
    for idx,K in enumerate(K_VALUES_V47):
        vals=[]
        for c in order:
            z=scores[(scores.country==c)&(scores.K==K)]
            vals.append(100*numeric(z.holdout_wape.iloc[0]) if len(z) else math.nan)
        ax.barh(y+(idx-2)*width,vals,height=width,label=f"K={K}")
    ax.set_yticks(y,order)
    ax.invert_yaxis()
    ax.set_xlabel("2020-2024 holdout WAPE (%)")
    ax.set_title("Largest scrap-producing countries: country-specific K=1..5 holdout")
    ax.grid(axis="x",alpha=.15)
    ax.legend(ncol=5,fontsize=8)
    fig.tight_layout()
    fig.savefig(path,dpi=220,bbox_inches="tight")
    plt.close(fig)


def _self_test_v47() -> None:
    years=np.arange(1990,2025)
    n=len(years)
    T=np.tile(np.linspace(100,200,N_LAGS),(n,1))
    d={
        "years":years,
        "Q":np.linspace(100,130,n),
        "G":np.linspace(80,100,n),
        "W":np.ones(n),
        "T":T,
        "train":years<=2019,
        "test":years>=2020,
    }
    p=np.array([[6.0,3.0]])
    f=_single_country_objective_v47(p,1,d,{})
    assert math.isfinite(f)
    assert 0<=f<1e6



# =============================================================================
# V48 MULTI-CUTOFF / MULTI-RESTART STABILITY LAYER
# =============================================================================

CUTOFF_SPECS_V48 = (
    ("asof2004", 2004, 2005, 2009),
    ("asof2009", 2009, 2010, 2014),
    ("asof2014", 2014, 2015, 2019),
    ("asof2019", 2019, 2020, 2024),
)
PRE2020_CUTOFFS_V48 = (2004, 2009, 2014)
FINAL_CUTOFF_V48 = 2019

NEAR_OPT_GAPS_V48 = (0.001, 0.002, 0.005)  # +0.1/+0.2/+0.5 percentage point
ACTIVE_BETA_ABS_V48 = 0.01
ACTIVE_BETA_SHARE_V48 = 0.05
OVERLAP_MODERATE_V48 = 0.50
OVERLAP_STRONG_V48 = 0.75
OVERLAP_DUPLICATE_V48 = 0.90

CV_PARSIMONY_TOL_V48 = 0.005
STABLE_CUTOFF_EFFECTIVE_TV_V48 = 0.25
STABLE_RESTART_EFFECTIVE_MAX_TV_V48 = 0.30


def parse_args_v48() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V48 rigorous country-specific K1..K5 multi-cutoff stability diagnostic"
    )
    p.add_argument("--input-pickle", help="scrap_stock_core.pkl; default canonical project core")
    p.add_argument("--output-dir", help="optional output directory override")
    p.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2)//2)),
                   help="parallel country-cutoff tasks; default=min(6, half CPU count)")
    p.add_argument("--quick", action="store_true",
                   help="reduced fit budgets for a fast first pass")
    p.add_argument("--no-fit-cache", action="store_true")
    p.add_argument("--rebuild-fits", action="store_true")
    p.add_argument("--exclude-tsu-identity-fail", action="store_true")
    p.add_argument("--countries",
                   help="optional comma-separated country subset")
    p.add_argument("--write-country-pngs", action="store_true",
                   help="also export individual diagnostic pages as PNG ZIP")
    return p.parse_args()


def _annotate_result_cutoff_v48(z: dict[str, Any], label: str, cutoff: int,
                                hold_start: int, hold_end: int) -> dict[str, Any]:
    z = dict(z)
    z["cutoff_label"] = label
    z["cutoff"] = int(cutoff)
    z["holdout_start"] = int(hold_start)
    z["holdout_end"] = int(hold_end)
    return z


def _flatten_results_v48(results: list[dict[str, Any]], key: str) -> pd.DataFrame:
    rows = []
    for z in results:
        for r in z.get(key, []):
            rr = dict(r)
            rr["cutoff_label"] = z["cutoff_label"]
            rr["cutoff"] = int(z["cutoff"])
            rr["holdout_start"] = int(z["holdout_start"])
            rr["holdout_end"] = int(z["holdout_end"])
            rows.append(rr)
    return pd.DataFrame(rows)


def _active_component_mask_v48(beta: np.ndarray) -> np.ndarray:
    beta = np.asarray(beta, float)
    s = float(np.nansum(beta))
    if s <= 1e-12:
        return np.zeros(len(beta), dtype=bool)
    threshold = max(ACTIVE_BETA_ABS_V48, ACTIVE_BETA_SHARE_V48*s)
    return np.isfinite(beta) & (beta >= threshold)


def _distinct_components_from_overlap_v48(kernels: np.ndarray, active: np.ndarray,
                                          threshold: float = OVERLAP_STRONG_V48) -> int:
    active_idx = [i for i, x in enumerate(active) if x]
    if not active_idx:
        return 0
    parent = {i: i for i in active_idx}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for ia, i in enumerate(active_idx):
        for j in active_idx[ia+1:]:
            ov = float(np.minimum(kernels[i], kernels[j]).sum())
            if ov >= threshold:
                union(i, j)
    return len({find(i) for i in active_idx})


def _selected_overlap_diagnostics_v48(kernels_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_rows = []
    summary_rows = []
    if kernels_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    for (country, cutoff, K), g in kernels_df.groupby(["country","cutoff","K"], sort=True):
        g = g.sort_values("kernel")
        params = g[["mean_parameter_years","std_parameter_years"]].to_numpy(float)
        kk = kernels_from_params(params, int(K))
        beta = pd.to_numeric(g["beta"], errors="coerce").fillna(0).to_numpy(float)
        active = _active_component_mask_v48(beta)
        beta_sum = float(beta.sum())
        active_count = int(active.sum())
        max_all = 0.0
        max_active = 0.0
        any_mod = any_strong = any_dup = False

        for i in range(int(K)):
            for j in range(i+1, int(K)):
                ov = float(np.minimum(kk[i], kk[j]).sum())
                tv = kernel_tv(kk[i], kk[j])
                corr = (
                    float(np.corrcoef(kk[i],kk[j])[0,1])
                    if np.std(kk[i])>0 and np.std(kk[j])>0 else math.nan
                )
                both = bool(active[i] and active[j])
                max_all = max(max_all, ov)
                if both:
                    max_active = max(max_active, ov)
                    any_mod |= ov >= OVERLAP_MODERATE_V48
                    any_strong |= ov >= OVERLAP_STRONG_V48
                    any_dup |= ov >= OVERLAP_DUPLICATE_V48
                ci = float(np.dot(LAGS,kk[i]))
                cj = float(np.dot(LAGS,kk[j]))
                pair_rows.append({
                    "country":country, "cutoff":int(cutoff), "K":int(K),
                    "kernel_a":i+1, "kernel_b":j+1,
                    "beta_a":float(beta[i]), "beta_b":float(beta[j]),
                    "beta_share_a":float(beta[i]/beta_sum) if beta_sum>1e-12 else math.nan,
                    "beta_share_b":float(beta[j]/beta_sum) if beta_sum>1e-12 else math.nan,
                    "active_a":bool(active[i]), "active_b":bool(active[j]),
                    "both_active":both,
                    "overlap":ov,
                    "TV_distance":tv,
                    "correlation":corr,
                    "centroid_separation_years":abs(ci-cj),
                    "moderate_overlap":bool(ov>=OVERLAP_MODERATE_V48),
                    "strong_redundancy":bool(ov>=OVERLAP_STRONG_V48),
                    "near_duplicate":bool(ov>=OVERLAP_DUPLICATE_V48),
                })

        distinct = _distinct_components_from_overlap_v48(kk, active, OVERLAP_STRONG_V48)
        summary_rows.append({
            "country":country, "cutoff":int(cutoff), "K":int(K),
            "beta_sum":beta_sum,
            "n_active_components":active_count,
            "n_effectively_distinct_active_components_overlap075":distinct,
            "max_overlap_all_pairs":max_all if int(K)>1 else 0.0,
            "max_overlap_active_pairs":max_active if active_count>1 else 0.0,
            "any_active_moderate_overlap_ge050":bool(any_mod),
            "any_active_strong_redundancy_ge075":bool(any_strong),
            "any_active_near_duplicate_ge090":bool(any_dup),
            "distinct_mode_interpretation_ok":bool(not any_strong),
        })
    return pd.DataFrame(pair_rows), pd.DataFrame(summary_rows)


def _endpoint_effective_stability_v48(
    endpoints: pd.DataFrame,
    annual_by_cutoff: dict[int, dict[str, dict[str,np.ndarray]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Re-profile alpha/beta for every nonlinear restart endpoint and compare:
    - raw aligned kernels to the selected endpoint;
    - effective h(lag)=sum beta H to the selected endpoint.
    """
    detail_rows = []
    summary_rows = []
    if endpoints.empty:
        return pd.DataFrame(), pd.DataFrame()

    for (country, cutoff, K), g in endpoints.groupby(["country","cutoff","K"], sort=True):
        if cutoff not in annual_by_cutoff or country not in annual_by_cutoff[cutoff]:
            continue
        d = annual_by_cutoff[cutoff][country]
        gg = g.sort_values(["objective","restart"]).copy()
        best_row = gg.iloc[0]
        try:
            pbest = canonical_params(np.asarray(json.loads(best_row.params_json),float),int(K))
            kbest = kernels_from_params(pbest,int(K))
        except Exception:
            continue

        Rbest = np.asarray(d["T"],float) @ kbest.T
        train = (
            np.asarray(d["train"],bool)
            & np.isfinite(d["Q"]) & np.isfinite(d["G"])
            & np.isfinite(d["W"]) & (d["W"]>0)
            & np.isfinite(Rbest).all(axis=1)
        )
        solbest = solve_country_l1(
            np.asarray(d["Q"])[train], Rbest[train],
            np.asarray(d["G"])[train], np.asarray(d["W"])[train]
        )
        if solbest is None:
            continue
        _, bbest = solbest
        hbest = np.asarray(bbest,float) @ kbest
        sbest = float(hbest.sum())
        p_hbest = hbest/sbest if sbest>1e-12 else np.full(N_LAGS,np.nan)

        for _, r in gg.iterrows():
            try:
                pp = canonical_params(np.asarray(json.loads(r.params_json),float),int(K))
                kk = kernels_from_params(pp,int(K))
            except Exception:
                continue
            R = np.asarray(d["T"],float) @ kk.T
            m = (
                np.asarray(d["train"],bool)
                & np.isfinite(d["Q"]) & np.isfinite(d["G"])
                & np.isfinite(d["W"]) & (d["W"]>0)
                & np.isfinite(R).all(axis=1)
            )
            sol = solve_country_l1(
                np.asarray(d["Q"])[m], R[m],
                np.asarray(d["G"])[m], np.asarray(d["W"])[m]
            )
            if sol is None:
                continue
            alpha, beta = sol
            h = np.asarray(beta,float) @ kk
            sh = float(h.sum())
            ph = h/sh if sh>1e-12 else np.full(N_LAGS,np.nan)
            order, mean_tv, max_tv = align_kernel_sets(kbest,kk)
            eff_tv = (
                0.5*float(np.sum(np.abs(ph-p_hbest)))
                if np.isfinite(ph).all() and np.isfinite(p_hbest).all()
                else math.nan
            )
            active = _active_component_mask_v48(beta)
            distinct = _distinct_components_from_overlap_v48(kk,active,OVERLAP_STRONG_V48)
            max_active_overlap = 0.0
            for i in range(int(K)):
                for j in range(i+1,int(K)):
                    if active[i] and active[j]:
                        max_active_overlap=max(
                            max_active_overlap,float(np.minimum(kk[i],kk[j]).sum())
                        )
            detail_rows.append({
                "country":country, "cutoff":int(cutoff), "K":int(K),
                "restart":int(r.restart),
                "objective":numeric(r.objective),
                "objective_gap":numeric(r.objective)-numeric(best_row.objective),
                "success":bool(r.get("success",True)),
                "raw_kernel_mean_TV_to_best":mean_tv,
                "raw_kernel_max_TV_to_best":max_tv,
                "effective_response_TV_to_best":eff_tv,
                "alpha_production":float(alpha),
                "beta_sum":float(np.sum(beta)),
                "n_active_components":int(active.sum()),
                "n_effectively_distinct_active_components_overlap075":int(distinct),
                "max_overlap_active_pairs":max_active_overlap,
            })

        dd = pd.DataFrame([x for x in detail_rows
                           if x["country"]==country and x["cutoff"]==int(cutoff) and x["K"]==int(K)])
        if dd.empty:
            continue
        for gap in NEAR_OPT_GAPS_V48:
            z = dd[dd.objective_gap <= gap+1e-12]
            if z.empty:
                continue
            summary_rows.append({
                "country":country, "cutoff":int(cutoff), "K":int(K),
                "objective_gap_threshold":gap,
                "objective_gap_threshold_pp":100*gap,
                "n_near_optimal_endpoints":len(z),
                "median_raw_kernel_max_TV":_finite_median_v491(z.raw_kernel_max_TV_to_best),
                "max_raw_kernel_max_TV":_finite_max_v491(z.raw_kernel_max_TV_to_best),
                "median_effective_response_TV":_finite_median_v491(z.effective_response_TV_to_best),
                "max_effective_response_TV":_finite_max_v491(z.effective_response_TV_to_best),
                "max_active_overlap_across_endpoints":float(z.max_overlap_active_pairs.max()),
            })
    return pd.DataFrame(detail_rows), pd.DataFrame(summary_rows)


def _curve_from_group_v48(g: pd.DataFrame) -> np.ndarray | None:
    z = g.sort_values("lag")
    if len(z) != MAX_LAG:
        return None
    h = pd.to_numeric(z.effective_release_weight,errors="coerce").to_numpy(float)
    s = float(np.nansum(h))
    if s <= 1e-12 or not np.isfinite(h).all():
        return None
    return h/s


def _cross_cutoff_stability_v48(curves: pd.DataFrame, kernels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if curves.empty:
        return pd.DataFrame()

    cutoffs = [x[1] for x in CUTOFF_SPECS_V48]
    pairs = list(zip(cutoffs[:-1],cutoffs[1:])) + [(c,FINAL_CUTOFF_V48) for c in cutoffs[:-1]]

    for country in sorted(curves.country.unique()):
        for K in K_VALUES_V47:
            for a,b in pairs:
                ca = _curve_from_group_v48(
                    curves[(curves.country==country)&(curves.cutoff==a)&(curves.K==K)]
                )
                cb = _curve_from_group_v48(
                    curves[(curves.country==country)&(curves.cutoff==b)&(curves.K==K)]
                )
                if ca is None or cb is None:
                    continue
                eff_tv = 0.5*float(np.sum(np.abs(ca-cb)))

                ga = kernels[(kernels.country==country)&(kernels.cutoff==a)&(kernels.K==K)].sort_values("kernel")
                gb = kernels[(kernels.country==country)&(kernels.cutoff==b)&(kernels.K==K)].sort_values("kernel")
                raw_mean_tv=raw_max_tv=math.nan
                if len(ga)==K and len(gb)==K:
                    ka=kernels_from_params(
                        ga[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K
                    )
                    kb=kernels_from_params(
                        gb[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K
                    )
                    _,raw_mean_tv,raw_max_tv=align_kernel_sets(ka,kb)

                ma=float(np.sum(LAGS*ca))
                mb=float(np.sum(LAGS*cb))
                rows.append({
                    "country":country, "K":int(K),
                    "cutoff_a":int(a), "cutoff_b":int(b),
                    "comparison_type":"adjacent" if b-a==5 else "to_final2019",
                    "effective_response_TV":eff_tv,
                    "effective_mean_age_a":ma,
                    "effective_mean_age_b":mb,
                    "effective_mean_age_abs_change":abs(mb-ma),
                    "raw_kernel_mean_TV_aligned":raw_mean_tv,
                    "raw_kernel_max_TV_aligned":raw_max_tv,
                })
    return pd.DataFrame(rows)


def _pre2020_cv_summary_v48(scores: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    pre=scores[scores.cutoff.isin(PRE2020_CUTOFFS_V48)].copy()
    for (country,K),g in pre.groupby(["country","K"],sort=True):
        valid=g[
            np.isfinite(pd.to_numeric(g.holdout_wape,errors="coerce"))
            & (pd.to_numeric(g.holdout_n,errors="coerce")>=COUNTRY_MIN_HOLDOUT_POINTS)
        ].copy()
        ae=float(pd.to_numeric(valid.holdout_abs_error,errors="coerce").sum())
        den=float(pd.to_numeric(valid.holdout_abs_observed,errors="coerce").sum())
        rows.append({
            "country":country, "K":int(K),
            "n_pre2020_folds":int(valid.cutoff.nunique()),
            "pooled_pre2020_holdout_wape":ae/den if den>1e-12 else math.nan,
            "mean_fold_holdout_wape":float(valid.holdout_wape.mean()) if len(valid) else math.nan,
            "median_fold_holdout_wape":float(valid.holdout_wape.median()) if len(valid) else math.nan,
        })
    return pd.DataFrame(rows)


def _aggregate_stability_by_country_K_v48(
    cross: pd.DataFrame,
    restart_summary: pd.DataFrame,
    overlap_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows=[]
    countries=sorted(set(cross.country if len(cross) else []) |
                     set(overlap_summary.country if len(overlap_summary) else []))
    for country in countries:
        for K in K_VALUES_V47:
            adj=cross[
                (cross.country==country)&(cross.K==K)&(cross.comparison_type=="adjacent")
            ]
            r=restart_summary[
                (restart_summary.country==country)
                &(restart_summary.cutoff==FINAL_CUTOFF_V48)
                &(restart_summary.K==K)
                &np.isclose(restart_summary.objective_gap_threshold,0.002)
            ]
            o=overlap_summary[
                (overlap_summary.country==country)
                &(overlap_summary.cutoff==FINAL_CUTOFF_V48)
                &(overlap_summary.K==K)
            ]
            med_cut=float(adj.effective_response_TV.median()) if len(adj) else math.nan
            max_cut=float(adj.effective_response_TV.max()) if len(adj) else math.nan
            restart_max=numeric(r.max_effective_response_TV.iloc[0]) if len(r) else math.nan
            strong=bool(o.any_active_strong_redundancy_ge075.iloc[0]) if len(o) else False
            dup=bool(o.any_active_near_duplicate_ge090.iloc[0]) if len(o) else False
            nactive=int(o.n_active_components.iloc[0]) if len(o) else 0
            ndist=int(o.n_effectively_distinct_active_components_overlap075.iloc[0]) if len(o) else 0
            stable=(
                math.isfinite(med_cut) and med_cut<=STABLE_CUTOFF_EFFECTIVE_TV_V48
                and math.isfinite(restart_max) and restart_max<=STABLE_RESTART_EFFECTIVE_MAX_TV_V48
                and not strong
            )
            rows.append({
                "country":country,"K":int(K),
                "n_adjacent_cutoff_comparisons":int(len(adj)),
                "median_adjacent_cutoff_effective_TV":med_cut,
                "max_adjacent_cutoff_effective_TV":max_cut,
                "final_nearopt_0p2pp_max_effective_TV":restart_max,
                "final_n_active_components":nactive,
                "final_n_effectively_distinct_components_overlap075":ndist,
                "final_strong_redundancy_ge075":strong,
                "final_near_duplicate_ge090":dup,
                "passes_stability_filter":bool(stable),
            })
    return pd.DataFrame(rows)


def _country_selection_v48(
    cv: pd.DataFrame,
    stability: pd.DataFrame,
    scores: pd.DataFrame,
    latest_G: dict[str,float],
) -> pd.DataFrame:
    rows=[]
    final_scores=scores[scores.cutoff==FINAL_CUTOFF_V48].copy()
    countries=sorted(cv.country.unique())
    for country in countries:
        g=cv[cv.country==country].copy()
        eligible=g[
            (g.n_pre2020_folds>=2)
            & np.isfinite(pd.to_numeric(g.pooled_pre2020_holdout_wape,errors="coerce"))
        ].copy()
        if eligible.empty:
            continue
        best=float(eligible.pooled_pre2020_holdout_wape.min())
        bestK=int(eligible.loc[eligible.pooled_pre2020_holdout_wape.idxmin(),"K"])
        within=eligible[
            eligible.pooled_pre2020_holdout_wape<=best+CV_PARSIMONY_TOL_V48+1e-12
        ].sort_values("K")
        parsK=int(within.K.min())

        stable_candidates=[]
        for _,r in within.iterrows():
            K=int(r.K)
            s=stability[(stability.country==country)&(stability.K==K)]
            if len(s) and bool(s.passes_stability_filter.iloc[0]):
                stable_candidates.append(K)
        stableK=min(stable_candidates) if stable_candidates else parsK
        fallback=not bool(stable_candidates)

        fo=final_scores[(final_scores.country==country)&(final_scores.K==stableK)]
        pars_fo=final_scores[(final_scores.country==country)&(final_scores.K==parsK)]
        rows.append({
            "country":country,
            "latest_observed_G_kt":latest_G.get(country,math.nan),
            "pre2020_CV_best_K":bestK,
            "pre2020_CV_best_pooled_wape":best,
            "CV_parsimonious_K_within_0p5pp":parsK,
            "stability_filtered_K":stableK,
            "stability_filter_fallback_to_CV_K":fallback,
            "final_2020_2024_wape_at_stability_filtered_K":(
                numeric(fo.holdout_wape.iloc[0]) if len(fo) else math.nan
            ),
            "final_2020_2024_wape_at_CV_parsimonious_K":(
                numeric(pars_fo.holdout_wape.iloc[0]) if len(pars_fo) else math.nan
            ),
        })
        for K in K_VALUES_V47:
            q=eligible[eligible.K==K]
            rows[-1][f"K{K}_pre2020_CV_wape"]=numeric(q.pooled_pre2020_holdout_wape.iloc[0]) if len(q) else math.nan
            f=final_scores[(final_scores.country==country)&(final_scores.K==K)]
            rows[-1][f"K{K}_final_OOS_wape"]=numeric(f.holdout_wape.iloc[0]) if len(f) else math.nan
    return pd.DataFrame(rows).sort_values(
        ["latest_observed_G_kt","country"],ascending=[False,True]
    )


def _global_K_summary_v48(cv:pd.DataFrame,scores:pd.DataFrame)->pd.DataFrame:
    rows=[]
    final=scores[scores.cutoff==FINAL_CUTOFF_V48]
    for K in K_VALUES_V47:
        c=cv[(cv.K==K)&np.isfinite(pd.to_numeric(cv.pooled_pre2020_holdout_wape,errors="coerce"))]
        f=final[(final.K==K)&np.isfinite(pd.to_numeric(final.holdout_wape,errors="coerce"))]
        ae=float(pd.to_numeric(f.holdout_abs_error,errors="coerce").sum())
        den=float(pd.to_numeric(f.holdout_abs_observed,errors="coerce").sum())
        rows.append({
            "K":K,
            "n_pre2020_CV_countries":len(c),
            "mean_country_pre2020_CV_wape":float(c.pooled_pre2020_holdout_wape.mean()) if len(c) else math.nan,
            "median_country_pre2020_CV_wape":_finite_median_v491(c.pooled_pre2020_holdout_wape),
            "n_final_OOS_countries":len(f),
            "mean_country_final_OOS_wape":float(f.holdout_wape.mean()) if len(f) else math.nan,
            "median_country_final_OOS_wape":float(f.holdout_wape.median()) if len(f) else math.nan,
            "pooled_final_OOS_wape":ae/den if den>1e-12 else math.nan,
        })
    return pd.DataFrame(rows)


def _nearopt_effective_curves_v48(
    endpoints:pd.DataFrame,
    annual_by_cutoff:dict[int,dict[str,dict[str,np.ndarray]]],
    country:str,K:int,cutoff:int,gap:float=0.002,
)->list[np.ndarray]:
    g=endpoints[
        (endpoints.country==country)&(endpoints.cutoff==cutoff)&(endpoints.K==K)
    ].sort_values("objective")
    if g.empty:return []
    best=numeric(g.objective.iloc[0])
    d=annual_by_cutoff.get(cutoff,{}).get(country)
    if d is None:return []
    out=[]
    for _,r in g[g.objective<=best+gap+1e-12].iterrows():
        try:
            pp=canonical_params(np.asarray(json.loads(r.params_json),float),K)
            kk=kernels_from_params(pp,K)
            R=np.asarray(d["T"],float)@kk.T
            m=np.asarray(d["train"],bool)&np.isfinite(R).all(axis=1)&np.isfinite(d["Q"])&np.isfinite(d["G"])&(d["W"]>0)
            sol=solve_country_l1(d["Q"][m],R[m],d["G"][m],d["W"][m])
            if sol is None:continue
            _,beta=sol
            h=np.asarray(beta,float)@kk
            s=float(h.sum())
            if s>1e-12:out.append(h/s)
        except Exception:
            continue
    return out


def _country_pages_v48(
    country:str,
    selection:pd.DataFrame,
    scores:pd.DataFrame,
    curves:pd.DataFrame,
    kernels:pd.DataFrame,
    overlap_summary:pd.DataFrame,
    stability:pd.DataFrame,
    cross:pd.DataFrame,
    restart_summary:pd.DataFrame,
    endpoints:pd.DataFrame,
    annual_by_cutoff:dict[int,dict[str,dict[str,np.ndarray]]],
)->list[plt.Figure]:
    sel=selection[selection.country==country]
    if sel.empty:return []
    ksel=int(sel.stability_filtered_K.iloc[0])
    kcv=int(sel.CV_parsimonious_K_within_0p5pp.iloc[0])

    # ---------------- Page 1: complexity / prediction / overlap ----------------
    fig1,axes=plt.subplots(2,2,figsize=(12.5,8.7))

    ax=axes[0,0]
    for K in K_VALUES_V47:
        g=scores[(scores.country==country)&(scores.K==K)&scores.cutoff.isin(PRE2020_CUTOFFS_V48)]
        if len(g):
            ax.plot(g.cutoff,100*g.holdout_wape,marker="o",label=f"K={K}")
    ax.set_title("Pre-2020 chronological holdout by information cutoff")
    ax.set_xlabel("Training cutoff")
    ax.set_ylabel("Holdout WAPE (%)")
    ax.grid(alpha=.15);ax.legend(ncol=3,fontsize=7)

    ax=axes[0,1]
    for K in K_VALUES_V47:
        g=curves[(curves.country==country)&(curves.cutoff==FINAL_CUTOFF_V48)&(curves.K==K)].sort_values("lag")
        if len(g):
            ax.plot(g.lag,g.effective_release_weight,linewidth=1.6,label=f"K={K}")
    ax.set_title("Final <=2019 effective release response, K=1..5")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)")
    ax.set_ylabel("h(lag)=ΣβH")
    ax.grid(alpha=.15);ax.legend(ncol=3,fontsize=7)

    ax=axes[1,0]
    # Full final trajectories for all K, observed once.
    pred_rows=[]
    for K in K_VALUES_V47:
        # reconstruct from stored selected model predictions in V47 output
        pass
    # Use scores only for WAPE panel here; trajectory plotted from final fit data below.
    d=annual_by_cutoff[FINAL_CUTOFF_V48].get(country)
    if d is not None:
        obs=np.asarray(d["G"],float)
        yrs=np.asarray(d["years"],int)
        m=np.isfinite(obs)&(yrs>=FIT_YEAR_MIN)&(yrs<=2024)
        ax.plot(yrs[m],obs[m]/1000.0,linewidth=2.3,label="Observed")
        for K in K_VALUES_V47:
            kg=kernels[(kernels.country==country)&(kernels.cutoff==FINAL_CUTOFF_V48)&(kernels.K==K)].sort_values("kernel")
            if len(kg)!=K:continue
            kk=kernels_from_params(kg[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K)
            beta=pd.to_numeric(kg.beta,errors="coerce").to_numpy(float)
            R=np.asarray(d["T"],float)@kk.T
            # alpha from final scores
            sg=scores[(scores.country==country)&(scores.cutoff==FINAL_CUTOFF_V48)&(scores.K==K)]
            if sg.empty:continue
            alpha=numeric(sg.alpha_production.iloc[0])
            pred=alpha*np.asarray(d["Q"],float)+R@beta
            mm=np.isfinite(pred)&(yrs>=FIT_YEAR_MIN)&(yrs<=2024)
            ax.plot(yrs[mm],pred[mm]/1000.0,linewidth=1.1,label=f"K={K}")
        ax.axvspan(2019.5,2024.5,alpha=.08)
    ax.set_title("Final <=2019 fit and untouched 2020-2024 OOS")
    ax.set_xlabel("Year");ax.set_ylabel("Domestic scrap generation (Mt)")
    ax.grid(alpha=.15);ax.legend(ncol=3,fontsize=7)

    ax=axes[1,1]
    kg=kernels[(kernels.country==country)&(kernels.cutoff==FINAL_CUTOFF_V48)&(kernels.K==ksel)].sort_values("kernel")
    if len(kg)==ksel:
        for _,r in kg.iterrows():
            h=lognormal_kernel(numeric(r.mean_parameter_years),numeric(r.std_parameter_years))
            ax.plot(LAGS,numeric(r.beta)*h,linewidth=1.8,
                    label=f"H{int(r.kernel)} β={numeric(r.beta):.2f}, μ={numeric(r.mean_parameter_years):.1f}")
    ov=overlap_summary[
        (overlap_summary.country==country)&(overlap_summary.cutoff==FINAL_CUTOFF_V48)&(overlap_summary.K==ksel)
    ]
    ovtxt=""
    if len(ov):
        ovtxt=(
            f"\nactive={int(ov.n_active_components.iloc[0])}, "
            f"distinct@0.75={int(ov.n_effectively_distinct_active_components_overlap075.iloc[0])}, "
            f"max active overlap={numeric(ov.max_overlap_active_pairs.iloc[0]):.2f}"
        )
    ax.set_title(f"Weighted components for selected K={ksel}{ovtxt}")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("β × H")
    ax.grid(alpha=.15);ax.legend(fontsize=7)

    latest=numeric(sel.latest_observed_G_kt.iloc[0])
    fig1.suptitle(
        f"{country} — rigorous country-specific K stability\n"
        f"latest G={latest/1000:.1f} Mt | CV-parsimonious K={kcv} | stability-filtered K={ksel}",
        fontsize=13
    )
    fig1.tight_layout(rect=(0,0,1,.94))

    # ---------------- Page 2: selected-K stability ----------------
    fig2,axes=plt.subplots(2,2,figsize=(12.5,8.7))

    ax=axes[0,0]
    for _,cut,_,_ in CUTOFF_SPECS_V48:
        g=curves[(curves.country==country)&(curves.cutoff==cut)&(curves.K==ksel)].sort_values("lag")
        if len(g):
            h=pd.to_numeric(g.effective_release_weight,errors="coerce").to_numpy(float)
            s=float(np.nansum(h))
            if s>1e-12:
                ax.plot(g.lag,h/s,linewidth=1.8,label=f"fit<={cut}")
    ax.set_title(f"K={ksel}: normalized effective response across cutoffs")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("Normalized h(lag)")
    ax.grid(alpha=.15);ax.legend(fontsize=8)

    ax=axes[0,1]
    for _,cut,_,_ in CUTOFF_SPECS_V48:
        g=kernels[(kernels.country==country)&(kernels.cutoff==cut)&(kernels.K==ksel)].sort_values("kernel")
        if len(g)!=ksel:continue
        for _,r in g.iterrows():
            ax.errorbar(
                numeric(r.mean_parameter_years),
                int(r.kernel)+(cut-2019)*0.015,
                xerr=numeric(r.std_parameter_years),
                fmt="o",
                label=f"<={cut}" if int(r.kernel)==1 else None
            )
    ax.set_title("Raw kernel mean ± std across cutoffs")
    ax.set_xlabel("Lifetime parameter (years)");ax.set_ylabel("Aligned/canonical kernel index")
    ax.grid(alpha=.15);ax.legend(fontsize=8)

    ax=axes[1,0]
    near=_nearopt_effective_curves_v48(
        endpoints,annual_by_cutoff,country,ksel,FINAL_CUTOFF_V48,0.002
    )
    for h in near:
        ax.plot(LAGS,h,linewidth=.9,alpha=.28)
    g=curves[(curves.country==country)&(curves.cutoff==FINAL_CUTOFF_V48)&(curves.K==ksel)].sort_values("lag")
    if len(g):
        h=pd.to_numeric(g.effective_release_weight,errors="coerce").to_numpy(float)
        s=float(np.nansum(h))
        if s>1e-12:
            ax.plot(g.lag,h/s,linewidth=2.5,label="Selected")
    ax.set_title("Final <=2019 near-optimal restart response envelope (+0.2 pp)")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("Normalized h(lag)")
    ax.grid(alpha=.15);ax.legend(fontsize=8)

    ax=axes[1,1]
    ax.axis("off")
    st=stability[(stability.country==country)&(stability.K==ksel)]
    rs=restart_summary[
        (restart_summary.country==country)&(restart_summary.cutoff==FINAL_CUTOFF_V48)
        &(restart_summary.K==ksel)&np.isclose(restart_summary.objective_gap_threshold,0.002)
    ]
    ov=overlap_summary[
        (overlap_summary.country==country)&(overlap_summary.cutoff==FINAL_CUTOFF_V48)&(overlap_summary.K==ksel)
    ]
    lines=[
        f"Selected K = {ksel}",
        f"CV-parsimonious K = {kcv}",
        "",
    ]
    if len(st):
        lines += [
            f"Median adjacent-cutoff effective TV: {numeric(st.median_adjacent_cutoff_effective_TV.iloc[0]):.3f}",
            f"Max adjacent-cutoff effective TV:    {numeric(st.max_adjacent_cutoff_effective_TV.iloc[0]):.3f}",
            f"Passes stability filter:             {bool(st.passes_stability_filter.iloc[0])}",
        ]
    if len(rs):
        lines += [
            f"Near-opt endpoints (+0.2 pp):        {int(rs.n_near_optimal_endpoints.iloc[0])}",
            f"Max restart effective TV:            {numeric(rs.max_effective_response_TV.iloc[0]):.3f}",
            f"Max restart raw-kernel TV:           {numeric(rs.max_raw_kernel_max_TV.iloc[0]):.3f}",
        ]
    if len(ov):
        lines += [
            f"Active components:                    {int(ov.n_active_components.iloc[0])}",
            f"Distinct active modes @ overlap .75:  {int(ov.n_effectively_distinct_active_components_overlap075.iloc[0])}",
            f"Max active kernel overlap:            {numeric(ov.max_overlap_active_pairs.iloc[0]):.3f}",
            f"Strong redundancy >=.75:              {bool(ov.any_active_strong_redundancy_ge075.iloc[0])}",
            f"Near duplicate >=.90:                 {bool(ov.any_active_near_duplicate_ge090.iloc[0])}",
        ]
    ax.text(.02,.98,"\n".join(lines),va="top",ha="left",family="monospace",fontsize=10)
    ax.set_title("Stability / redundancy diagnostics")

    fig2.suptitle(f"{country} — selected K={ksel} latent/effective stability",fontsize=13)
    fig2.tight_layout(rect=(0,0,1,.95))
    return [fig1,fig2]


def _write_country_pdf_v48(
    path:Path,countries:list[str],selection:pd.DataFrame,scores:pd.DataFrame,
    curves:pd.DataFrame,kernels:pd.DataFrame,overlap_summary:pd.DataFrame,
    stability:pd.DataFrame,cross:pd.DataFrame,restart_summary:pd.DataFrame,
    endpoints:pd.DataFrame,annual_by_cutoff:dict[int,dict[str,dict[str,np.ndarray]]],
    png_dir:Path|None=None,
)->None:
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        page_idx=0
        for country in countries:
            figs=_country_pages_v48(
                country,selection,scores,curves,kernels,overlap_summary,
                stability,cross,restart_summary,endpoints,annual_by_cutoff
            )
            for fig in figs:
                page_idx+=1
                pdf.savefig(fig,bbox_inches="tight")
                if png_dir is not None:
                    png_dir.mkdir(parents=True,exist_ok=True)
                    fig.savefig(
                        png_dir/f"{page_idx:03d}_{_safe_country_token_v47(country)}.png",
                        dpi=170,bbox_inches="tight"
                    )
                plt.close(fig)


def _plot_overlap_frequency_v48(overlap_summary:pd.DataFrame,path:Path)->None:
    final=overlap_summary[overlap_summary.cutoff==FINAL_CUTOFF_V48]
    rows=[]
    for K,g in final.groupby("K"):
        rows.append({
            "K":int(K),
            "moderate":float(g.any_active_moderate_overlap_ge050.mean()),
            "strong":float(g.any_active_strong_redundancy_ge075.mean()),
            "duplicate":float(g.any_active_near_duplicate_ge090.mean()),
        })
    d=pd.DataFrame(rows)
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    x=np.arange(len(d))
    w=.24
    ax.bar(x-w,100*d.moderate,width=w,label=">=0.50")
    ax.bar(x,100*d.strong,width=w,label=">=0.75")
    ax.bar(x+w,100*d.duplicate,width=w,label=">=0.90")
    ax.set_xticks(x,d.K.astype(int))
    ax.set_xlabel("K");ax.set_ylabel("Countries with active overlapping pair (%)")
    ax.set_title("Final <=2019 active-kernel redundancy frequency")
    ax.grid(axis="y",alpha=.15);ax.legend()
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _plot_stability_by_K_v48(stability:pd.DataFrame,path:Path)->None:
    rows=[]
    for K,g in stability.groupby("K"):
        rows.append({
            "K":int(K),
            "cutoff_TV":float(g.median_adjacent_cutoff_effective_TV.median()),
            "restart_TV":float(g.final_nearopt_0p2pp_max_effective_TV.median()),
            "pass_rate":float(g.passes_stability_filter.mean()),
        })
    d=pd.DataFrame(rows)
    fig,ax=plt.subplots(figsize=(8.5,4.8))
    ax.plot(d.K,d.cutoff_TV,marker="o",label="Median cutoff effective TV")
    ax.plot(d.K,d.restart_TV,marker="o",label="Median near-opt restart max TV")
    ax.set_xticks(list(K_VALUES_V47))
    ax.set_xlabel("K");ax.set_ylabel("TV distance")
    ax.set_title("Effective-response stability vs model complexity")
    ax.grid(alpha=.15);ax.legend()
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _self_test_v48()->None:
    k1=lognormal_kernel(6,3);k2=lognormal_kernel(6.2,3.1);k3=lognormal_kernel(30,4)
    kk=np.vstack([k1,k2,k3]); beta=np.array([.3,.25,.2])
    active=_active_component_mask_v48(beta)
    assert active.sum()==3
    distinct=_distinct_components_from_overlap_v48(kk,active,OVERLAP_STRONG_V48)
    assert 1<=distinct<=3
    assert float(np.minimum(k1,k2).sum())>float(np.minimum(k1,k3).sum())




# Compatibility aliases required by inherited V48 helper functions that were
# warning-hardened in V49.1. V50's own reporting uses the v50 reducers below.
def _finite_values_v491(values):
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)
    return x[np.isfinite(x)]

def _finite_median_v491(values):
    x = _finite_values_v491(values)
    return float(np.median(x)) if x.size else math.nan

def _finite_max_v491(values):
    x = _finite_values_v491(values)
    return float(np.max(x)) if x.size else math.nan


# =============================================================================
# V50 DIAGNOSTIC / REPORTING LAYER
# =============================================================================

PRIMARY_CV_CUTOFFS_V50 = (2009, 2014)
STRESS_CV_CUTOFF_V50 = 2004
FINAL_CUTOFF_V50 = 2019

PRIMARY_TEMPORAL_PAIRS_V50 = ((2009, 2014), (2014, 2019))
STRESS_TEMPORAL_PAIR_V50 = (2004, 2009)
TO_FINAL_PAIRS_V50 = ((2004, 2019), (2009, 2019))

RESTART_PRIMARY_GAP_V50 = 0.001  # +0.1 percentage point
RESTART_SENS_GAP_V50 = 0.002     # +0.2 percentage point

# Effective-response stability thresholds.
SHAPE_TV_MEDIAN_MAX_V50 = 0.25
SHAPE_TV_MAX_V50 = 0.45
MASS_SYM_MEDIAN_MAX_V50 = 0.25
MASS_SYM_MAX_V50 = 0.50
FULL_RESPONSE_BC_MEDIAN_MAX_V50 = 0.30
FULL_RESPONSE_BC_MAX_V50 = 0.55

RESTART_SHAPE_TV_MAX_V50 = 0.25
RESTART_MASS_SYM_MAX_V50 = 0.25
RESTART_FULL_RESPONSE_BC_MAX_V50 = 0.30

OVERLAP_DISTINCT_MAX_V50 = 0.50
OVERLAP_REDUNDANT_MIN_V50 = 0.75
OVERLAP_DUPLICATE_MIN_V50 = 0.90

KERNEL_NORMALIZATION_TOL_V50 = 1e-10
NESTEDNESS_WAPE_TOL_V50 = 0.0005  # 0.05 pp
CV_PARSIMONY_TOL_V50 = 0.005      # 0.5 pp

DELAYED_RESPONSE_INACTIVE_MASS_V50 = 0.05
RAW_MULTI_MODE_RESTART_TV_MAX_V50 = 0.60


def parse_args_v50() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V50 country-specific K1..K5 fit/stability/distinctness report"
    )
    p.add_argument("--input-pickle", help="scrap_stock_core.pkl; default canonical project core")
    p.add_argument("--output-dir", help="optional output directory override")
    p.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2)//2)))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-fit-cache", action="store_true")
    p.add_argument("--rebuild-fits", action="store_true")
    p.add_argument("--exclude-tsu-identity-fail", action="store_true")
    p.add_argument("--countries", help="optional comma-separated country subset")
    p.add_argument("--write-country-pngs", action="store_true")
    return p.parse_args()


def _finite_values_v50(values) -> np.ndarray:
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)
    return x[np.isfinite(x)]


def _finite_mean_v50(values) -> float:
    x = _finite_values_v50(values)
    return float(np.mean(x)) if x.size else math.nan


def _finite_median_v50(values) -> float:
    x = _finite_values_v50(values)
    return float(np.median(x)) if x.size else math.nan


def _finite_max_v50(values) -> float:
    x = _finite_values_v50(values)
    return float(np.max(x)) if x.size else math.nan


def _legend_if_any_v50(ax, **kwargs) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(**kwargs)


def _repair_kernel_indices_v50(kernels_df: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """
    V48/V49 cached kernel_rows accidentally carried kernel=1 for every component.
    Row order is deterministic and follows canonical component order, so repair
    with within-(country, cutoff, K) cumcount.  New V50 fits are already correct,
    and the same operation is idempotent.
    """
    if kernels_df.empty:
        return kernels_df.copy(), pd.DataFrame(columns=[
            "country","cutoff","K","rows","expected_rows","unique_indices",
            "repaired","passes_index_integrity"
        ])

    d = kernels_df.copy().reset_index(drop=True)
    old = pd.to_numeric(d.get("kernel"), errors="coerce")
    d["_old_kernel_index_v50"] = old
    d["kernel"] = (
        d.groupby(["country","cutoff","K"], sort=False).cumcount() + 1
    ).astype(int)

    audits=[]
    for (country,cutoff,K),g in d.groupby(["country","cutoff","K"],sort=True):
        K=int(K)
        old_idx=pd.to_numeric(g["_old_kernel_index_v50"],errors="coerce")
        expected=list(range(1,K+1))
        got=sorted(pd.to_numeric(g.kernel,errors="coerce").dropna().astype(int).tolist())
        repaired=not (
            len(old_idx)==K
            and sorted(old_idx.dropna().astype(int).tolist())==expected
        )
        audits.append({
            "country":country,"cutoff":int(cutoff),"K":K,
            "rows":len(g),"expected_rows":K,
            "unique_indices":int(g.kernel.nunique()),
            "repaired":bool(repaired),
            "passes_index_integrity":bool(len(g)==K and got==expected),
        })
    d=d.drop(columns=["_old_kernel_index_v50"])
    audit=pd.DataFrame(audits)
    if len(audit) and not audit.passes_index_integrity.all():
        bad=audit[~audit.passes_index_integrity]
        raise AssertionError(
            "Kernel-index integrity failed after repair: "
            + bad.head(10).to_dict("records").__repr__()
        )
    return d,audit


def _kernel_normalization_audit_v50(kernels_df: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for _,r in kernels_df.iterrows():
        H=lognormal_kernel(numeric(r.mean_parameter_years),numeric(r.std_parameter_years))
        mass=float(np.sum(H))
        rows.append({
            "country":str(r.country),"cutoff":int(r.cutoff),"K":int(r.K),
            "kernel":int(r.kernel),
            "lag_support_min":int(LAGS.min()),"lag_support_max":int(LAGS.max()),"lag_zero_enabled": bool(MIN_LAG == 0),
            "discrete_kernel_mass":mass,
            "normalization_abs_error":abs(mass-1.0),
            "passes_unit_mass_normalization":bool(
                abs(mass-1.0)<=KERNEL_NORMALIZATION_TOL_V50
            ),
        })
    return pd.DataFrame(rows)


def _raw_effective_curve_v50(
    curves: pd.DataFrame, country: str, K: int, cutoff: int
) -> np.ndarray | None:
    g=curves[
        (curves.country==country)&(curves.K==K)&(curves.cutoff==cutoff)
    ].sort_values("lag")
    if len(g)!=MAX_LAG:
        return None
    h=pd.to_numeric(g.effective_release_weight,errors="coerce").to_numpy(float)
    if not np.isfinite(h).all():
        return None
    return h


def _response_distances_v50(a: np.ndarray,b: np.ndarray) -> dict[str,float]:
    a=np.asarray(a,float); b=np.asarray(b,float)
    sa=float(np.sum(a)); sb=float(np.sum(b))
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {
            "shape_TV":math.nan,"mass_sym_difference":math.nan,
            "full_response_BrayCurtis":math.nan,"mass_a":sa,"mass_b":sb,
        }
    if sa>1e-12 and sb>1e-12:
        shape=0.5*float(np.sum(np.abs(a/sa-b/sb)))
    else:
        shape=math.nan
    den=sa+sb
    if den>1e-12:
        mass_sym=abs(sa-sb)/den
        bc=float(np.sum(np.abs(a-b)))/den
    else:
        mass_sym=math.nan
        bc=math.nan
    return {
        "shape_TV":shape,
        "mass_sym_difference":mass_sym,
        "full_response_BrayCurtis":bc,
        "mass_a":sa,"mass_b":sb,
    }


def _cross_cutoff_stability_v50(
    curves: pd.DataFrame,kernels: pd.DataFrame
) -> pd.DataFrame:
    pair_specs=[
        (2004,2009,"stress_early_data"),
        (2009,2014,"primary_adjacent"),
        (2014,2019,"primary_adjacent"),
        (2004,2019,"to_final2019"),
        (2009,2019,"to_final2019"),
    ]
    rows=[]
    for country in sorted(curves.country.unique()):
        for K in K_VALUES_V47:
            for a,b,group in pair_specs:
                ha=_raw_effective_curve_v50(curves,country,K,a)
                hb=_raw_effective_curve_v50(curves,country,K,b)
                if ha is None or hb is None:
                    continue
                dist=_response_distances_v50(ha,hb)

                ga=kernels[
                    (kernels.country==country)&(kernels.cutoff==a)&(kernels.K==K)
                ].sort_values("kernel")
                gb=kernels[
                    (kernels.country==country)&(kernels.cutoff==b)&(kernels.K==K)
                ].sort_values("kernel")
                raw_mean=raw_max=math.nan
                if len(ga)==K and len(gb)==K:
                    ka=kernels_from_params(
                        ga[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K
                    )
                    kb=kernels_from_params(
                        gb[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K
                    )
                    _,raw_mean,raw_max=align_kernel_sets(ka,kb)

                ma=(
                    float(np.sum(LAGS*ha/dist["mass_a"]))
                    if dist["mass_a"]>1e-12 else math.nan
                )
                mb=(
                    float(np.sum(LAGS*hb/dist["mass_b"]))
                    if dist["mass_b"]>1e-12 else math.nan
                )
                rows.append({
                    "country":country,"K":K,
                    "cutoff_a":a,"cutoff_b":b,
                    "comparison_group":group,
                    "effective_shape_TV":dist["shape_TV"],
                    "effective_response_mass_a":dist["mass_a"],
                    "effective_response_mass_b":dist["mass_b"],
                    "response_mass_symmetric_difference":dist["mass_sym_difference"],
                    "full_effective_response_BrayCurtis":dist["full_response_BrayCurtis"],
                    "effective_mean_age_a":ma,"effective_mean_age_b":mb,
                    "effective_mean_age_abs_change":(
                        abs(ma-mb) if math.isfinite(ma) and math.isfinite(mb) else math.nan
                    ),
                    "raw_kernel_mean_TV_aligned":raw_mean,
                    "raw_kernel_max_TV_aligned":raw_max,
                })
    out=pd.DataFrame(rows)
    if len(out) and out.duplicated(["country","K","cutoff_a","cutoff_b"]).any():
        raise AssertionError("Duplicate cutoff pair in V50")
    return out


def _pair_status_v50(overlap:float,both_active:bool)->str:
    if not both_active:
        return "inactive_pair"
    if overlap<OVERLAP_DISTINCT_MAX_V50:
        return "distinct"
    if overlap<OVERLAP_REDUNDANT_MIN_V50:
        return "partially_overlapping"
    if overlap<OVERLAP_DUPLICATE_MIN_V50:
        return "strongly_redundant"
    return "near_duplicate"


def _selected_overlap_diagnostics_v50(
    kernels_df:pd.DataFrame
)->tuple[pd.DataFrame,pd.DataFrame]:
    pair_rows=[]; summary_rows=[]
    for (country,cutoff,K),g in kernels_df.groupby(["country","cutoff","K"],sort=True):
        K=int(K); g=g.sort_values("kernel")
        kk=kernels_from_params(
            g[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K
        )
        beta=pd.to_numeric(g.beta,errors="coerce").fillna(0).to_numpy(float)
        active=_active_component_mask_v48(beta)
        beta_sum=float(beta.sum())
        max_raw=max_active=max_weighted=0.0
        counts={"distinct":0,"partially_overlapping":0,"strongly_redundant":0,"near_duplicate":0}

        for i in range(K):
            for j in range(i+1,K):
                ov=float(np.minimum(kk[i],kk[j]).sum())
                both=bool(active[i] and active[j])
                status=_pair_status_v50(ov,both)
                if both:
                    counts[status]+=1
                    max_active=max(max_active,ov)
                max_raw=max(max_raw,ov)
                wa=beta[i]*kk[i]; wb=beta[j]*kk[j]
                shared=float(np.minimum(wa,wb).sum())
                if both:
                    max_weighted=max(max_weighted,shared)
                smaller=min(float(beta[i]),float(beta[j]))
                pair_rows.append({
                    "country":country,"cutoff":int(cutoff),"K":K,
                    "kernel_a":i+1,"kernel_b":j+1,
                    "beta_a":float(beta[i]),"beta_b":float(beta[j]),
                    "active_a":bool(active[i]),"active_b":bool(active[j]),
                    "both_active":both,
                    "raw_kernel_overlap":ov,
                    "raw_kernel_TV_distance":kernel_tv(kk[i],kk[j]),
                    "centroid_separation_years":abs(
                        float(np.sum(LAGS*kk[i]))-float(np.sum(LAGS*kk[j]))
                    ),
                    "weighted_shared_response_mass":shared,
                    "weighted_overlap_fraction_of_smaller_component":(
                        shared/smaller if smaller>1e-12 else math.nan
                    ),
                    "pair_status":status,
                })

        summary_rows.append({
            "country":country,"cutoff":int(cutoff),"K":K,
            "beta_sum":beta_sum,
            "n_active_components":int(active.sum()),
            "n_distinct_active_modes_merge_overlap050":int(
                _distinct_components_from_overlap_v48(
                    kk,active,OVERLAP_DISTINCT_MAX_V50
                )
            ),
            "n_effective_active_modes_merge_overlap075":int(
                _distinct_components_from_overlap_v48(
                    kk,active,OVERLAP_REDUNDANT_MIN_V50
                )
            ),
            "max_overlap_all_pairs":max_raw if K>1 else 0.0,
            "max_overlap_active_pairs":max_active if active.sum()>1 else 0.0,
            "max_weighted_shared_response_mass_active_pairs":(
                max_weighted if active.sum()>1 else 0.0
            ),
            "n_active_distinct_pairs_lt050":counts["distinct"],
            "n_active_partial_pairs_050_075":counts["partially_overlapping"],
            "n_active_redundant_pairs_075_090":counts["strongly_redundant"],
            "n_active_duplicate_pairs_ge090":counts["near_duplicate"],
            "has_active_partial_overlap_ge050":bool(
                counts["partially_overlapping"]+
                counts["strongly_redundant"]+
                counts["near_duplicate"]>0
            ),
            "has_active_strong_redundancy_ge075":bool(
                counts["strongly_redundant"]+counts["near_duplicate"]>0
            ),
            "has_active_near_duplicate_ge090":bool(counts["near_duplicate"]>0),
        })
    return pd.DataFrame(pair_rows),pd.DataFrame(summary_rows)


def _endpoint_effective_stability_v50(
    endpoints:pd.DataFrame,
    annual_by_cutoff:dict[int,dict[str,dict[str,np.ndarray]]],
)->tuple[pd.DataFrame,pd.DataFrame]:
    detail=[]
    summaries=[]
    if endpoints.empty:
        return pd.DataFrame(),pd.DataFrame()

    for (country,cutoff,K),g in endpoints.groupby(["country","cutoff","K"],sort=True):
        K=int(K)
        d=annual_by_cutoff.get(int(cutoff),{}).get(country)
        if d is None:
            continue
        gg=g.sort_values(["objective","restart"]).copy()
        best=gg.iloc[0]
        try:
            pbest=canonical_params(np.asarray(json.loads(best.params_json),float),K)
            kbest=kernels_from_params(pbest,K)
        except Exception:
            continue
        Rbest=np.asarray(d["T"],float)@kbest.T
        mb=(
            np.asarray(d["train"],bool)&np.isfinite(Rbest).all(axis=1)
            &np.isfinite(d["Q"])&np.isfinite(d["G"])
            &np.isfinite(d["W"])&(d["W"]>0)
        )
        solbest=solve_country_l1(d["Q"][mb],Rbest[mb],d["G"][mb],d["W"][mb])
        if solbest is None:
            continue
        _,bbest=solbest
        hbest=np.asarray(bbest,float)@kbest

        group_details=[]
        for _,r in gg.iterrows():
            try:
                pp=canonical_params(np.asarray(json.loads(r.params_json),float),K)
                kk=kernels_from_params(pp,K)
            except Exception:
                continue
            R=np.asarray(d["T"],float)@kk.T
            m=(
                np.asarray(d["train"],bool)&np.isfinite(R).all(axis=1)
                &np.isfinite(d["Q"])&np.isfinite(d["G"])
                &np.isfinite(d["W"])&(d["W"]>0)
            )
            sol=solve_country_l1(d["Q"][m],R[m],d["G"][m],d["W"][m])
            if sol is None:
                continue
            alpha,beta=sol
            h=np.asarray(beta,float)@kk
            dist=_response_distances_v50(hbest,h)
            _,raw_mean,raw_max=align_kernel_sets(kbest,kk)
            active=_active_component_mask_v48(beta)
            max_active_overlap=0.0
            for i in range(K):
                for j in range(i+1,K):
                    if active[i] and active[j]:
                        max_active_overlap=max(
                            max_active_overlap,
                            float(np.minimum(kk[i],kk[j]).sum())
                        )
            rec={
                "country":country,"cutoff":int(cutoff),"K":K,
                "restart":int(r.restart),
                "objective":numeric(r.objective),
                "objective_gap":numeric(r.objective)-numeric(best.objective),
                "success":bool(r.get("success",True)),
                "raw_kernel_mean_TV_to_best":raw_mean,
                "raw_kernel_max_TV_to_best":raw_max,
                "effective_shape_TV_to_best":dist["shape_TV"],
                "effective_response_mass":dist["mass_b"],
                "response_mass_symmetric_difference_to_best":dist["mass_sym_difference"],
                "full_effective_response_BrayCurtis_to_best":dist["full_response_BrayCurtis"],
                "alpha_production":float(alpha),
                "beta_sum":float(np.sum(beta)),
                "n_active_components":int(active.sum()),
                "n_effective_active_modes_overlap075":int(
                    _distinct_components_from_overlap_v48(
                        kk,active,OVERLAP_REDUNDANT_MIN_V50
                    )
                ),
                "max_overlap_active_pairs":max_active_overlap,
            }
            detail.append(rec); group_details.append(rec)

        dd=pd.DataFrame(group_details)
        if dd.empty:
            continue
        for gap in NEAR_OPT_GAPS_V48:
            z=dd[dd.objective_gap<=gap+1e-12]
            if z.empty:
                continue
            summaries.append({
                "country":country,"cutoff":int(cutoff),"K":K,
                "objective_gap_threshold":gap,
                "objective_gap_threshold_pp":100*gap,
                "n_near_optimal_endpoints":len(z),
                "median_raw_kernel_max_TV":_finite_median_v50(z.raw_kernel_max_TV_to_best),
                "max_raw_kernel_max_TV":_finite_max_v50(z.raw_kernel_max_TV_to_best),
                "median_effective_shape_TV":_finite_median_v50(z.effective_shape_TV_to_best),
                "max_effective_shape_TV":_finite_max_v50(z.effective_shape_TV_to_best),
                "median_mass_symmetric_difference":_finite_median_v50(
                    z.response_mass_symmetric_difference_to_best
                ),
                "max_mass_symmetric_difference":_finite_max_v50(
                    z.response_mass_symmetric_difference_to_best
                ),
                "median_full_response_BrayCurtis":_finite_median_v50(
                    z.full_effective_response_BrayCurtis_to_best
                ),
                "max_full_response_BrayCurtis":_finite_max_v50(
                    z.full_effective_response_BrayCurtis_to_best
                ),
                "max_active_overlap_across_endpoints":_finite_max_v50(
                    z.max_overlap_active_pairs
                ),
            })
    return pd.DataFrame(detail),pd.DataFrame(summaries)


def _primary_cv_summary_v50(scores:pd.DataFrame)->pd.DataFrame:
    rows=[]
    d=scores[scores.cutoff.isin(PRIMARY_CV_CUTOFFS_V50)].copy()
    for (country,K),g in d.groupby(["country","K"],sort=True):
        valid=g[
            np.isfinite(pd.to_numeric(g.holdout_wape,errors="coerce"))
            &(pd.to_numeric(g.holdout_n,errors="coerce")>=COUNTRY_MIN_HOLDOUT_POINTS)
        ].copy()
        ae=float(pd.to_numeric(valid.holdout_abs_error,errors="coerce").sum())
        den=float(pd.to_numeric(valid.holdout_abs_observed,errors="coerce").sum())
        by={int(r.cutoff):numeric(r.holdout_wape) for _,r in valid.iterrows()}
        rows.append({
            "country":country,"K":int(K),
            "n_primary_CV_folds":int(valid.cutoff.nunique()),
            "pooled_primary_CV_wape":ae/den if den>1e-12 else math.nan,
            "mean_primary_fold_wape":_finite_mean_v50(valid.holdout_wape),
            "holdout_2010_2014_wape":by.get(2009,math.nan),
            "holdout_2015_2019_wape":by.get(2014,math.nan),
        })
    return pd.DataFrame(rows)


def _stress_cv_summary_v50(scores:pd.DataFrame)->pd.DataFrame:
    d=scores[scores.cutoff==STRESS_CV_CUTOFF_V50].copy()
    if d.empty:
        return pd.DataFrame(columns=[
            "country","K","stress_2005_2009_wape","stress_holdout_n"
        ])
    return d[["country","K","holdout_wape","holdout_n"]].rename(columns={
        "holdout_wape":"stress_2005_2009_wape",
        "holdout_n":"stress_holdout_n",
    })


def _optimizer_nestedness_audit_v50(scores:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for (country,cutoff),g in scores.groupby(["country","cutoff"],sort=True):
        for K in range(1,5):
            a=g[g.K==K]; b=g[g.K==K+1]
            if a.empty or b.empty:
                continue
            wa=numeric(a.train_wape.iloc[0]); wb=numeric(b.train_wape.iloc[0])
            delta=wb-wa
            rows.append({
                "country":country,"cutoff":int(cutoff),
                "K_from":K,"K_to":K+1,
                "train_wape_K":wa,"train_wape_Kplus1":wb,
                "delta_wape_Kplus1_minus_K":delta,
                "delta_pp":100*delta,
                "nestedness_violation_gt_0p05pp":bool(
                    math.isfinite(delta) and delta>NESTEDNESS_WAPE_TOL_V50
                ),
            })
    return pd.DataFrame(rows)


def _mode_count_stability_v50(
    overlap_summary:pd.DataFrame,country:str,K:int
)->dict[str,Any]:
    g=overlap_summary[
        (overlap_summary.country==country)&(overlap_summary.K==K)
        &overlap_summary.cutoff.isin([2009,2014,2019])
    ].sort_values("cutoff")
    vals=(
        pd.to_numeric(g.n_distinct_active_modes_merge_overlap050,errors="coerce")
        .dropna().astype(int).tolist()
    )
    return {
        "mode_counts_primary_json":json.dumps(vals),
        "n_mode_count_cutoffs":len(vals),
        "mode_count_stable_primary":bool(len(vals)>=3 and len(set(vals))==1),
        "mode_count_min_primary":min(vals) if vals else math.nan,
        "mode_count_max_primary":max(vals) if vals else math.nan,
    }


def _aggregate_stability_v50(
    cross:pd.DataFrame,
    restart_summary:pd.DataFrame,
    overlap_summary:pd.DataFrame,
    normalization:pd.DataFrame,
    nestedness:pd.DataFrame,
)->pd.DataFrame:
    rows=[]
    countries=sorted(overlap_summary.country.astype(str).unique())
    for country in countries:
        for K in K_VALUES_V47:
            p=cross[
                (cross.country==country)&(cross.K==K)
                &(cross.comparison_group=="primary_adjacent")
            ]
            stress=cross[
                (cross.country==country)&(cross.K==K)
                &(cross.comparison_group=="stress_early_data")
            ]
            r01=restart_summary[
                (restart_summary.country==country)
                &(restart_summary.cutoff==FINAL_CUTOFF_V50)
                &(restart_summary.K==K)
                &np.isclose(
                    pd.to_numeric(restart_summary.objective_gap_threshold,errors="coerce"),
                    RESTART_PRIMARY_GAP_V50
                )
            ]
            r02=restart_summary[
                (restart_summary.country==country)
                &(restart_summary.cutoff==FINAL_CUTOFF_V50)
                &(restart_summary.K==K)
                &np.isclose(
                    pd.to_numeric(restart_summary.objective_gap_threshold,errors="coerce"),
                    RESTART_SENS_GAP_V50
                )
            ]
            ov=overlap_summary[
                (overlap_summary.country==country)
                &(overlap_summary.cutoff==FINAL_CUTOFF_V50)
                &(overlap_summary.K==K)
            ]
            norm=normalization[
                (normalization.country==country)
                &(normalization.cutoff==FINAL_CUTOFF_V50)
                &(normalization.K==K)
            ]
            nest=nestedness[
                (nestedness.country==country)&(nestedness.cutoff==FINAL_CUTOFF_V50)
            ]

            shape_med=_finite_median_v50(p.effective_shape_TV)
            shape_max=_finite_max_v50(p.effective_shape_TV)
            mass_med=_finite_median_v50(p.response_mass_symmetric_difference)
            mass_max=_finite_max_v50(p.response_mass_symmetric_difference)
            bc_med=_finite_median_v50(p.full_effective_response_BrayCurtis)
            bc_max=_finite_max_v50(p.full_effective_response_BrayCurtis)

            restart_shape=_finite_max_v50(r01.max_effective_shape_TV)
            restart_mass=_finite_max_v50(r01.max_mass_symmetric_difference)
            restart_bc=_finite_max_v50(r01.max_full_response_BrayCurtis)
            restart_raw=_finite_max_v50(r01.max_raw_kernel_max_TV)
            restart_overlap=_finite_max_v50(r01.max_active_overlap_across_endpoints)
            restart_overlap02=_finite_max_v50(r02.max_active_overlap_across_endpoints)

            norm_ok=bool(
                len(norm) and norm.passes_unit_mass_normalization.astype(bool).all()
            )
            nested_bad=int(
                nest.nestedness_violation_gt_0p05pp.astype(bool).sum()
            ) if len(nest) else 0

            final_beta=numeric(ov.beta_sum.iloc[0]) if len(ov) else math.nan
            nactive=int(ov.n_active_components.iloc[0]) if len(ov) else 0
            ndist=int(
                ov.n_distinct_active_modes_merge_overlap050.iloc[0]
            ) if len(ov) else 0
            neff=int(
                ov.n_effective_active_modes_merge_overlap075.iloc[0]
            ) if len(ov) else 0
            final_overlap=numeric(ov.max_overlap_active_pairs.iloc[0]) if len(ov) else math.nan
            final_strong=bool(ov.has_active_strong_redundancy_ge075.iloc[0]) if len(ov) else False

            temporal_shape_pass=bool(
                len(p)>=2 and math.isfinite(shape_med) and math.isfinite(shape_max)
                and shape_med<=SHAPE_TV_MEDIAN_MAX_V50
                and shape_max<=SHAPE_TV_MAX_V50
            )
            temporal_mass_pass=bool(
                len(p)>=2 and math.isfinite(mass_med) and math.isfinite(mass_max)
                and mass_med<=MASS_SYM_MEDIAN_MAX_V50
                and mass_max<=MASS_SYM_MAX_V50
            )
            temporal_full_pass=bool(
                len(p)>=2 and math.isfinite(bc_med) and math.isfinite(bc_max)
                and bc_med<=FULL_RESPONSE_BC_MEDIAN_MAX_V50
                and bc_max<=FULL_RESPONSE_BC_MAX_V50
            )
            restart_pass=bool(
                math.isfinite(restart_shape) and restart_shape<=RESTART_SHAPE_TV_MAX_V50
                and math.isfinite(restart_mass) and restart_mass<=RESTART_MASS_SYM_MAX_V50
                and math.isfinite(restart_bc) and restart_bc<=RESTART_FULL_RESPONSE_BC_MAX_V50
            )
            nearopt_distinct_pass=bool(
                (not final_strong)
                and (not math.isfinite(restart_overlap) or restart_overlap<OVERLAP_REDUNDANT_MIN_V50)
            )

            mode=_mode_count_stability_v50(overlap_summary,country,K)
            strict=bool(
                temporal_shape_pass and temporal_mass_pass and temporal_full_pass
                and restart_pass and nearopt_distinct_pass and norm_ok
                and nested_bad==0
            )

            rows.append({
                "country":country,"K":K,
                "n_primary_temporal_comparisons":len(p),
                "primary_shape_TV_median":shape_med,
                "primary_shape_TV_max":shape_max,
                "primary_response_mass_symdiff_median":mass_med,
                "primary_response_mass_symdiff_max":mass_max,
                "primary_full_response_BrayCurtis_median":bc_med,
                "primary_full_response_BrayCurtis_max":bc_max,
                "stress_2004_to_2009_shape_TV":(
                    numeric(stress.effective_shape_TV.iloc[0]) if len(stress) else math.nan
                ),
                "stress_2004_to_2009_mass_symdiff":(
                    numeric(stress.response_mass_symmetric_difference.iloc[0]) if len(stress) else math.nan
                ),
                "stress_2004_to_2009_full_BrayCurtis":(
                    numeric(stress.full_effective_response_BrayCurtis.iloc[0]) if len(stress) else math.nan
                ),
                "final_nearopt_0p1pp_max_shape_TV":restart_shape,
                "final_nearopt_0p1pp_max_mass_symdiff":restart_mass,
                "final_nearopt_0p1pp_max_full_BrayCurtis":restart_bc,
                "final_nearopt_0p1pp_max_raw_kernel_TV":restart_raw,
                "final_nearopt_0p1pp_max_active_overlap":restart_overlap,
                "final_nearopt_0p2pp_max_active_overlap":restart_overlap02,
                "final_beta_sum":final_beta,
                "final_n_active_components":nactive,
                "final_n_distinct_active_modes_overlap050":ndist,
                "final_n_effective_active_modes_overlap075":neff,
                "final_max_active_overlap":final_overlap,
                "final_has_strong_redundancy_ge075":final_strong,
                "kernel_normalization_pass":norm_ok,
                "final_nestedness_warning_count":nested_bad,
                "temporal_shape_stability_pass":temporal_shape_pass,
                "temporal_response_mass_stability_pass":temporal_mass_pass,
                "temporal_full_response_stability_pass":temporal_full_pass,
                "restart_effective_response_stability_pass":restart_pass,
                "nearopt_distinctness_pass":nearopt_distinct_pass,
                "passes_strict_response_stability_filter":strict,
                **mode,
            })
    return pd.DataFrame(rows)


def _country_selection_v50(
    primary_cv:pd.DataFrame,
    stress_cv:pd.DataFrame,
    stability:pd.DataFrame,
    scores:pd.DataFrame,
    latest_G:dict[str,float],
)->pd.DataFrame:
    rows=[]
    final=scores[scores.cutoff==FINAL_CUTOFF_V50].copy()
    for country in sorted(primary_cv.country.unique()):
        g=primary_cv[primary_cv.country==country].copy()
        eligible=g[
            (g.n_primary_CV_folds>=2)
            &np.isfinite(pd.to_numeric(g.pooled_primary_CV_wape,errors="coerce"))
        ]
        if eligible.empty:
            continue
        best=float(eligible.pooled_primary_CV_wape.min())
        bestK=int(eligible.loc[eligible.pooled_primary_CV_wape.idxmin(),"K"])
        within=eligible[
            eligible.pooled_primary_CV_wape<=best+CV_PARSIMONY_TOL_V50+1e-12
        ].sort_values("K")
        cvK=int(within.K.min())

        stable=[]
        for K in within.K.astype(int):
            s=stability[(stability.country==country)&(stability.K==K)]
            if len(s) and bool(s.passes_strict_response_stability_filter.iloc[0]):
                stable.append(K)
        selected=min(stable) if stable else cvK
        fallback=not bool(stable)

        fs=final[(final.country==country)&(final.K==selected)]
        ss=stability[(stability.country==country)&(stability.K==selected)]
        stress=stress_cv[(stress_cv.country==country)&(stress_cv.K==selected)]

        row={
            "country":country,
            "latest_observed_G_kt":latest_G.get(country,math.nan),
            "primary_CV_best_K":bestK,
            "primary_CV_best_pooled_wape":best,
            "primary_CV_parsimonious_K_within_0p5pp":cvK,
            "selected_K_stability_aware":selected,
            "selection_fallback_to_primary_CV_K":fallback,
            "stress_2005_2009_wape_selected_K":(
                numeric(stress.stress_2005_2009_wape.iloc[0]) if len(stress) else math.nan
            ),
            "final_2020_2024_OOS_wape_selected_K":(
                numeric(fs.holdout_wape.iloc[0]) if len(fs) else math.nan
            ),
        }
        if len(ss):
            for col in ss.columns:
                if col not in ("country","K"):
                    row[col]=ss.iloc[0][col]
        for K in K_VALUES_V47:
            q=eligible[eligible.K==K]
            row[f"K{K}_primary_CV_wape"]=(
                numeric(q.pooled_primary_CV_wape.iloc[0]) if len(q) else math.nan
            )
            f=final[(final.country==country)&(final.K==K)]
            row[f"K{K}_final_OOS_wape"]=(
                numeric(f.holdout_wape.iloc[0]) if len(f) else math.nan
            )
        rows.append(row)
    out=pd.DataFrame(rows)
    if len(out):
        out=out.sort_values(["latest_observed_G_kt","country"],ascending=[False,True])
    return out


def _interpretation_class_v50(r:pd.Series)->str:
    beta=numeric(r.get("final_beta_sum",math.nan))
    if math.isfinite(beta) and beta<DELAYED_RESPONSE_INACTIVE_MASS_V50:
        return "delayed_response_inactive"

    if not bool(r.get("passes_strict_response_stability_filter",False)):
        if bool(r.get("final_has_strong_redundancy_ge075",False)) or (
            math.isfinite(numeric(r.get("final_nearopt_0p1pp_max_active_overlap",math.nan)))
            and numeric(r.get("final_nearopt_0p1pp_max_active_overlap",math.nan))
                >=OVERLAP_REDUNDANT_MIN_V50
        ):
            return "redundant_or_nonunique_latent_modes"
        return "unstable_effective_response"

    ndist=int(r.get("final_n_distinct_active_modes_overlap050",0))
    K=int(r.selected_K_stability_aware)
    if ndist<=1:
        if K==1:
            return "stable_single_mode"
        return "stable_single_effective_mode_despite_higher_K"

    mode_stable=bool(r.get("mode_count_stable_primary",False))
    raw_restart=numeric(r.get("final_nearopt_0p1pp_max_raw_kernel_TV",math.nan))
    if mode_stable and math.isfinite(raw_restart) and raw_restart<=RAW_MULTI_MODE_RESTART_TV_MAX_V50:
        return "stable_multi_mode"
    return "stable_effective_response_but_latent_modes_unstable"


def _fit_class_v50(wape:float)->str:
    if not math.isfinite(wape): return "unavailable"
    if wape<=0.05: return "excellent_le5pct"
    if wape<=0.10: return "good_5to10pct"
    if wape<=0.20: return "usable_10to20pct"
    return "weak_gt20pct"


def _country_scorecard_v50(selection:pd.DataFrame)->pd.DataFrame:
    if selection.empty:return selection.copy()
    d=selection.copy()
    d["interpretation_class"]=d.apply(_interpretation_class_v50,axis=1)
    d["final_OOS_fit_class"]=d.final_2020_2024_OOS_wape_selected_K.apply(_fit_class_v50)

    def grade(r):
        checks=[
            bool(r.get("temporal_shape_stability_pass",False)),
            bool(r.get("temporal_response_mass_stability_pass",False)),
            bool(r.get("restart_effective_response_stability_pass",False)),
            bool(r.get("nearopt_distinctness_pass",False)),
            bool(r.get("kernel_normalization_pass",False)),
            int(r.get("final_nestedness_warning_count",0))==0,
        ]
        n=sum(checks)
        return "A" if n==6 else ("B" if n>=5 else ("C" if n>=3 else "D"))
    d["stability_distinctness_grade"]=d.apply(grade,axis=1)
    return d


def _selected_component_table_v50(
    scorecard:pd.DataFrame,kernels:pd.DataFrame,pair_diag:pd.DataFrame
)->pd.DataFrame:
    rows=[]
    for _,s in scorecard.iterrows():
        country=s.country; K=int(s.selected_K_stability_aware)
        g=kernels[
            (kernels.country==country)&(kernels.cutoff==FINAL_CUTOFF_V50)&(kernels.K==K)
        ].sort_values("kernel")
        beta=pd.to_numeric(g.beta,errors="coerce").fillna(0).to_numpy(float)
        active=_active_component_mask_v48(beta) if len(g)==K else np.zeros(len(g),bool)
        for idx,(_,r) in enumerate(g.iterrows()):
            pairs=pair_diag[
                (pair_diag.country==country)&(pair_diag.cutoff==FINAL_CUTOFF_V50)
                &(pair_diag.K==K)
                &((pair_diag.kernel_a==int(r.kernel))|(pair_diag.kernel_b==int(r.kernel)))
                &pair_diag.both_active.astype(bool)
            ]
            rows.append({
                "country":country,
                "latest_observed_G_kt":numeric(s.latest_observed_G_kt),
                "selected_K":K,
                "interpretation_class":s.interpretation_class,
                "kernel":int(r.kernel),
                "beta":numeric(r.beta),
                "active_component":bool(active[idx]) if idx<len(active) else False,
                "mean_parameter_years":numeric(r.mean_parameter_years),
                "std_parameter_years":numeric(r.std_parameter_years),
                "discrete_centroid_years":numeric(r.discrete_centroid_years),
                "discrete_std_years":numeric(r.discrete_std_years),
                "mode_lag_years":numeric(r.mode_lag_years),
                "mass_lag_1_5":numeric(r.mass_lag_1_5),
                "mass_lag_1_10":numeric(r.mass_lag_1_10),
                "max_overlap_with_other_active_kernel":(
                    _finite_max_v50(pairs.raw_kernel_overlap) if len(pairs) else 0.0
                ),
            })
    return pd.DataFrame(rows)


def _global_summary_v50(
    primary_cv:pd.DataFrame,scores:pd.DataFrame,stability:pd.DataFrame,
    overlap_summary:pd.DataFrame,restart_summary:pd.DataFrame
)->pd.DataFrame:
    final=scores[scores.cutoff==FINAL_CUTOFF_V50]
    rows=[]
    for K in K_VALUES_V47:
        c=primary_cv[
            (primary_cv.K==K)&np.isfinite(
                pd.to_numeric(primary_cv.pooled_primary_CV_wape,errors="coerce")
            )
        ]
        f=final[(final.K==K)&np.isfinite(pd.to_numeric(final.holdout_wape,errors="coerce"))]
        st=stability[stability.K==K]
        ov=overlap_summary[
            (overlap_summary.K==K)&(overlap_summary.cutoff==FINAL_CUTOFF_V50)
        ]
        rr=restart_summary[
            (restart_summary.K==K)&(restart_summary.cutoff==FINAL_CUTOFF_V50)
            &np.isclose(
                pd.to_numeric(restart_summary.objective_gap_threshold,errors="coerce"),
                RESTART_PRIMARY_GAP_V50
            )
        ]
        ae=float(pd.to_numeric(f.holdout_abs_error,errors="coerce").sum())
        den=float(pd.to_numeric(f.holdout_abs_observed,errors="coerce").sum())
        rows.append({
            "K":K,
            "n_primary_CV_countries":len(c),
            "mean_country_primary_CV_wape":_finite_mean_v50(c.pooled_primary_CV_wape),
            "median_country_primary_CV_wape":_finite_median_v50(c.pooled_primary_CV_wape),
            "pooled_final_2020_2024_OOS_wape":ae/den if den>1e-12 else math.nan,
            "median_primary_shape_TV":_finite_median_v50(st.primary_shape_TV_median),
            "median_primary_mass_symdiff":_finite_median_v50(
                st.primary_response_mass_symdiff_median
            ),
            "median_primary_full_BrayCurtis":_finite_median_v50(
                st.primary_full_response_BrayCurtis_median
            ),
            "median_nearopt_raw_kernel_TV":_finite_median_v50(
                st.final_nearopt_0p1pp_max_raw_kernel_TV
            ),
            "median_nearopt_full_BrayCurtis":_finite_median_v50(
                st.final_nearopt_0p1pp_max_full_BrayCurtis
            ),
            "pct_final_any_raw_overlap_ge075":(
                100*float((ov.max_overlap_all_pairs>=OVERLAP_REDUNDANT_MIN_V50).mean())
                if len(ov) else math.nan
            ),
            "pct_final_active_strong_overlap_ge075":(
                100*float(ov.has_active_strong_redundancy_ge075.mean())
                if len(ov) else math.nan
            ),
            "pct_nearopt_0p1pp_any_active_strong_overlap_ge075":(
                100*float((rr.max_active_overlap_across_endpoints>=OVERLAP_REDUNDANT_MIN_V50).mean())
                if len(rr) else math.nan
            ),
            "pct_pass_strict_response_stability":(
                100*float(st.passes_strict_response_stability_filter.mean())
                if len(st) else math.nan
            ),
        })
    return pd.DataFrame(rows)


def _overlap_matrix_v50(kernels:pd.DataFrame,country:str,K:int)->tuple[np.ndarray|None,np.ndarray|None]:
    g=kernels[
        (kernels.country==country)&(kernels.cutoff==FINAL_CUTOFF_V50)&(kernels.K==K)
    ].sort_values("kernel")
    if len(g)!=K:return None,None
    kk=kernels_from_params(
        g[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K
    )
    beta=pd.to_numeric(g.beta,errors="coerce").fillna(0).to_numpy(float)
    mat=np.eye(K)
    for i in range(K):
        for j in range(i+1,K):
            mat[i,j]=mat[j,i]=float(np.minimum(kk[i],kk[j]).sum())
    return mat,beta


def _country_pages_v50(
    country:str,scorecard:pd.DataFrame,scores:pd.DataFrame,
    curves:pd.DataFrame,kernels:pd.DataFrame,predictions:pd.DataFrame,
    endpoints:pd.DataFrame,annual_by_cutoff:dict[int,dict[str,dict[str,np.ndarray]]],
)->list[plt.Figure]:
    ss=scorecard[scorecard.country==country]
    if ss.empty:return []
    s=ss.iloc[0]; Ksel=int(s.selected_K_stability_aware)

    # PAGE 1
    fig1,axes=plt.subplots(2,2,figsize=(12.7,8.8))
    ax=axes[0,0]
    p=predictions[
        (predictions.country==country)&(predictions.cutoff==FINAL_CUTOFF_V50)
        &(predictions.K==Ksel)
    ].sort_values("year")
    if len(p):
        obs=p.dropna(subset=["observed_G_kt"]).drop_duplicates("year")
        ax.plot(obs.year,obs.observed_G_kt/1000,linewidth=2.2,label="Observed")
        ax.plot(p.year,p.predicted_G_kt/1000,linewidth=1.8,label=f"Selected K={Ksel}")
        if "Q_component_kt" in p:
            ax.plot(p.year,p.Q_component_kt/1000,linewidth=1.0,alpha=.65,label="alpha Q")
        ax.axvspan(2019.5,2024.5,alpha=.08)
    ax.set_title("Historical fit and untouched 2020-2024 OOS")
    ax.set_xlabel("Year");ax.set_ylabel("Domestic scrap generation (Mt)")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    ax=axes[0,1]
    xs=np.array(K_VALUES_V47)
    cv=[100*numeric(s.get(f"K{k}_primary_CV_wape",math.nan)) for k in xs]
    oos=[100*numeric(s.get(f"K{k}_final_OOS_wape",math.nan)) for k in xs]
    ax.plot(xs,cv,marker="o",label="Primary CV: 2010-19")
    ax.plot(xs,oos,marker="o",label="Final OOS: 2020-24")
    ax.axvline(Ksel,linestyle="--",linewidth=1,label=f"Selected K={Ksel}")
    ax.set_xticks(xs);ax.set_xlabel("K");ax.set_ylabel("WAPE (%)")
    ax.set_title("Complexity vs prospective generalization")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    ax=axes[1,0]
    for K in K_VALUES_V47:
        g=curves[
            (curves.country==country)&(curves.cutoff==FINAL_CUTOFF_V50)&(curves.K==K)
        ].sort_values("lag")
        if len(g):
            ax.plot(
                g.lag,g.effective_release_weight,
                linewidth=2.2 if K==Ksel else 1.0,
                label=f"K={K}" + (" selected" if K==Ksel else "")
            )
    ax.set_title("Final effective release response h(lag)=sum beta H")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("Response weight")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,ncol=2,fontsize=8)

    ax=axes[1,1]
    g=kernels[
        (kernels.country==country)&(kernels.cutoff==FINAL_CUTOFF_V50)&(kernels.K==Ksel)
    ].sort_values("kernel")
    total=np.zeros(N_LAGS)
    if len(g)==Ksel:
        for _,r in g.iterrows():
            H=lognormal_kernel(numeric(r.mean_parameter_years),numeric(r.std_parameter_years))
            comp=numeric(r.beta)*H; total+=comp
            ax.plot(
                LAGS,comp,linewidth=1.5,
                label=f"H{int(r.kernel)}: beta={numeric(r.beta):.2f}, mean={numeric(r.mean_parameter_years):.1f}y"
            )
        ax.plot(LAGS,total,linewidth=2.6,label="Combined h(lag)")
    ax.set_title("Selected weighted components; every H has unit mass")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("beta x H")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=7)

    latest=numeric(s.latest_observed_G_kt)
    oos=numeric(s.final_2020_2024_OOS_wape_selected_K)
    fig1.suptitle(
        f"{country} - K={Ksel} | {s.interpretation_class} | grade {s.stability_distinctness_grade}\n"
        f"latest G={latest/1000:.1f} Mt | final OOS={100*oos:.1f}% | {s.final_OOS_fit_class}",
        fontsize=13
    )
    fig1.tight_layout(rect=(0,0,1,.94))

    # PAGE 2
    fig2,axes=plt.subplots(2,2,figsize=(12.7,8.8))

    # A: unnormalized response across cutoffs -> shape + amplitude.
    ax=axes[0,0]
    for cut in (2004,2009,2014,2019):
        g=curves[
            (curves.country==country)&(curves.cutoff==cut)&(curves.K==Ksel)
        ].sort_values("lag")
        if len(g):
            ax.plot(
                g.lag,g.effective_release_weight,
                linewidth=1.7,linestyle="--" if cut==2004 else "-",
                label=f"<= {cut}" + (" stress" if cut==2004 else "")
            )
    ax.set_title("Effective response across cutoffs: shape + response mass")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("h(lag)")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    # B: shape only.
    ax=axes[0,1]
    for cut in (2004,2009,2014,2019):
        g=curves[
            (curves.country==country)&(curves.cutoff==cut)&(curves.K==Ksel)
        ].sort_values("lag")
        if len(g):
            h=pd.to_numeric(g.effective_release_weight,errors="coerce").to_numpy(float)
            sm=float(np.nansum(h))
            if sm>1e-12:
                ax.plot(
                    g.lag,h/sm,linewidth=1.7,linestyle="--" if cut==2004 else "-",
                    label=f"<= {cut}" + (" stress" if cut==2004 else "")
                )
    ax.set_title("Normalized response across cutoffs: shape only")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("h(lag) / area[h]")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    # C: near-opt restart envelope.
    ax=axes[1,0]
    near=_nearopt_effective_curves_v48(
        endpoints,annual_by_cutoff,country,Ksel,FINAL_CUTOFF_V50,
        RESTART_PRIMARY_GAP_V50
    )
    for h in near:
        ax.plot(LAGS,h,linewidth=.9,alpha=.25)
    g=curves[
        (curves.country==country)&(curves.cutoff==FINAL_CUTOFF_V50)&(curves.K==Ksel)
    ].sort_values("lag")
    if len(g):
        h=pd.to_numeric(g.effective_release_weight,errors="coerce").to_numpy(float)
        sm=float(np.nansum(h))
        if sm>1e-12:
            ax.plot(g.lag,h/sm,linewidth=2.5,label="Selected")
    ax.set_title("Near-optimal restart shape envelope (+0.1 pp)")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("Normalized h(lag)")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    # D: overlap matrix.
    ax=axes[1,1]
    mat,beta=_overlap_matrix_v50(kernels,country,Ksel)
    if mat is not None and Ksel>1:
        im=ax.imshow(mat,vmin=0,vmax=1)
        for i in range(Ksel):
            for j in range(Ksel):
                ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=8)
        labels=[f"H{i+1}\nbeta={beta[i]:.2f}" for i in range(Ksel)]
        ax.set_xticks(range(Ksel),labels);ax.set_yticks(range(Ksel),labels)
        ax.set_title("Raw kernel overlap matrix")
        fig2.colorbar(im,ax=ax,fraction=.046,pad=.04)
    else:
        ax.axis("off")
        ax.text(.5,.55,"K=1\nNo pairwise overlap",ha="center",va="center",fontsize=14)
        ax.set_title("Kernel distinctness")

    footer=(
        f"Primary temporal shape TV med/max={numeric(s.get('primary_shape_TV_median',math.nan)):.3f}/"
        f"{numeric(s.get('primary_shape_TV_max',math.nan)):.3f} | "
        f"mass symdiff med/max={numeric(s.get('primary_response_mass_symdiff_median',math.nan)):.3f}/"
        f"{numeric(s.get('primary_response_mass_symdiff_max',math.nan)):.3f} | "
        f"full BC med/max={numeric(s.get('primary_full_response_BrayCurtis_median',math.nan)):.3f}/"
        f"{numeric(s.get('primary_full_response_BrayCurtis_max',math.nan)):.3f}\n"
        f"Restart +0.1pp: shape TV={numeric(s.get('final_nearopt_0p1pp_max_shape_TV',math.nan)):.3f}, "
        f"mass={numeric(s.get('final_nearopt_0p1pp_max_mass_symdiff',math.nan)):.3f}, "
        f"full BC={numeric(s.get('final_nearopt_0p1pp_max_full_BrayCurtis',math.nan)):.3f}, "
        f"raw-kernel TV={numeric(s.get('final_nearopt_0p1pp_max_raw_kernel_TV',math.nan)):.3f}, "
        f"near-opt active overlap={numeric(s.get('final_nearopt_0p1pp_max_active_overlap',math.nan)):.3f}\n"
        f"active={int(s.get('final_n_active_components',0))}, distinct modes@0.50={int(s.get('final_n_distinct_active_modes_overlap050',0))}, "
        f"mode-count stable={bool(s.get('mode_count_stable_primary',False))}, "
        f"normalization={bool(s.get('kernel_normalization_pass',False))}, "
        f"nestedness warnings={int(s.get('final_nestedness_warning_count',0))}"
    )
    fig2.suptitle(f"{country} - stability, amplitude, restart identifiability, distinctness",fontsize=13)
    fig2.text(.02,.015,footer,ha="left",va="bottom",fontsize=8.3,family="monospace")
    fig2.tight_layout(rect=(0,.09,1,.95))
    return [fig1,fig2]


def _write_country_pdf_v50(
    path:Path,countries:list[str],scorecard:pd.DataFrame,
    scores:pd.DataFrame,curves:pd.DataFrame,kernels:pd.DataFrame,
    predictions:pd.DataFrame,endpoints:pd.DataFrame,
    annual_by_cutoff:dict[int,dict[str,dict[str,np.ndarray]]],
    png_dir:Path|None=None
)->None:
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        page=0
        for country in countries:
            for fig in _country_pages_v50(
                country,scorecard,scores,curves,kernels,predictions,endpoints,annual_by_cutoff
            ):
                page+=1;pdf.savefig(fig,bbox_inches="tight")
                if png_dir is not None:
                    png_dir.mkdir(parents=True,exist_ok=True)
                    fig.savefig(
                        png_dir/f"{page:03d}_{_safe_country_token_v47(country)}.png",
                        dpi=170,bbox_inches="tight"
                    )
                plt.close(fig)


def _plot_global_complexity_v50(global_summary:pd.DataFrame,path:Path)->None:
    fig,ax=plt.subplots(figsize=(8.8,5))
    ax.plot(global_summary.K,100*global_summary.mean_country_primary_CV_wape,marker="o",label="Mean country primary CV")
    ax.plot(global_summary.K,100*global_summary.median_country_primary_CV_wape,marker="o",label="Median country primary CV")
    ax.plot(global_summary.K,100*global_summary.pooled_final_2020_2024_OOS_wape,marker="o",label="Pooled final OOS")
    ax.set_xticks(list(K_VALUES_V47));ax.set_xlabel("K");ax.set_ylabel("WAPE (%)")
    ax.set_title("Country-specific complexity vs prospective generalization")
    ax.grid(alpha=.15);ax.legend()
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _plot_overlap_v50(
    global_summary:pd.DataFrame,path:Path
)->None:
    d=global_summary
    fig,ax=plt.subplots(figsize=(9,5))
    x=np.arange(len(d));w=.25
    ax.bar(x-w, d.pct_final_any_raw_overlap_ge075,width=w,label="Final any raw pair >=.75")
    ax.bar(x, d.pct_final_active_strong_overlap_ge075,width=w,label="Final active pair >=.75")
    ax.bar(x+w, d.pct_nearopt_0p1pp_any_active_strong_overlap_ge075,width=w,label="Near-opt +0.1pp active >=.75")
    ax.set_xticks(x,d.K.astype(int));ax.set_xlabel("K");ax.set_ylabel("Countries (%)")
    ax.set_title("Kernel redundancy: selected optimum vs near-optimal solutions")
    ax.grid(axis="y",alpha=.15);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _plot_stability_v50(global_summary:pd.DataFrame,path:Path)->None:
    d=global_summary
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(d.K,d.median_primary_shape_TV,marker="o",label="Temporal shape TV")
    ax.plot(d.K,d.median_primary_mass_symdiff,marker="o",label="Temporal response-mass change")
    ax.plot(d.K,d.median_primary_full_BrayCurtis,marker="o",label="Temporal full-response BC")
    ax.plot(d.K,d.median_nearopt_full_BrayCurtis,marker="o",label="Restart +0.1pp full-response BC")
    ax.plot(d.K,d.median_nearopt_raw_kernel_TV,marker="o",label="Restart +0.1pp raw-kernel TV")
    ax.set_xticks(list(K_VALUES_V47));ax.set_xlabel("K");ax.set_ylabel("Distance")
    ax.set_title("Stability: shape, amplitude, full response, and latent kernels")
    ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _plot_class_counts_v50(scorecard:pd.DataFrame,path:Path)->None:
    vc=scorecard.interpretation_class.value_counts()
    fig,ax=plt.subplots(figsize=(9.5,max(5,.45*len(vc)+2)))
    ax.barh(vc.index.astype(str),vc.values)
    ax.set_xlabel("Countries");ax.set_title("Selected country-model interpretation")
    ax.grid(axis="x",alpha=.15)
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _plot_top_producers_v50(scorecard:pd.DataFrame,path:Path,n:int=15)->None:
    d=scorecard.head(n)
    fig,ax=plt.subplots(figsize=(9,max(5.5,.38*len(d)+1.5)))
    ax.barh(d.country,100*d.final_2020_2024_OOS_wape_selected_K)
    ax.invert_yaxis();ax.set_xlabel("2020-2024 final OOS WAPE (%)")
    ax.set_title("Largest scrap producers - selected country-specific model")
    ax.grid(axis="x",alpha=.15)
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _plot_selectedK_modes_v50(scorecard:pd.DataFrame,path:Path)->None:
    tab=pd.crosstab(
        scorecard.selected_K_stability_aware.astype(int),
        pd.to_numeric(scorecard.final_n_distinct_active_modes_overlap050,errors="coerce").fillna(0).astype(int)
    )
    fig,ax=plt.subplots(figsize=(8.8,5))
    bottom=np.zeros(len(tab));x=np.arange(len(tab))
    for mode in tab.columns:
        vals=tab[mode].to_numpy(float)
        ax.bar(x,vals,bottom=bottom,label=f"{mode} distinct mode(s)")
        bottom+=vals
    ax.set_xticks(x,[str(i) for i in tab.index]);ax.set_xlabel("Selected K")
    ax.set_ylabel("Countries");ax.set_title("Nominal K vs effectively distinct active modes")
    ax.grid(axis="y",alpha=.15);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches="tight");plt.close(fig)


def _self_test_v50()->None:
    for mean,std in ((2,1),(7,4),(20,8),(34,2)):
        H=lognormal_kernel(mean,std)
        assert abs(float(H.sum())-1.0)<1e-12
    a=np.array([.2,.3,.5]);b=np.array([.4,.6,1.0])
    d=_response_distances_v50(a,b)
    assert abs(d["shape_TV"])<1e-12
    assert 0<d["mass_sym_difference"]<1
    assert 0<d["full_response_BrayCurtis"]<1
    assert _pair_status_v50(.2,True)=="distinct"
    assert _pair_status_v50(.8,True)=="strongly_redundant"
    assert _pair_status_v50(.95,False)=="inactive_pair"



# =============================================================================
# V51 PRUNED EFFECTIVE-MODE LAYER
# =============================================================================

PRUNE_BETA_ABS_V51 = 0.05
PRUNE_BETA_SHARE_V51 = 0.10
CV_TOL_V51 = 0.005

ALPHA_BOUND_TOL_V51 = 1e-4
PARAM_BOUND_TOL_MEAN_V51 = 0.10
PARAM_BOUND_TOL_STD_V51 = 0.10
TRUNCATION_CENTROID_SHIFT_WARN_Y_V51 = 2.0
OOS_Q_SHOCK_REL_V51 = 0.40

REQUIRED_UPSTREAM_SCHEMA_V51 = "scrap-stock-core-v7.9-pig-zero-continuity-guard"


def parse_args_v51() -> argparse.Namespace:
    p=argparse.ArgumentParser(
        description="V51 pruned country-specific K1..K5 lifetime-response diagnostic"
    )
    p.add_argument("--input-pickle", help="scrap_stock_core.pkl")
    p.add_argument("--output-dir")
    p.add_argument("--workers",type=int,default=max(1,min(6,(os.cpu_count() or 2)//2)))
    p.add_argument("--quick",action="store_true")
    p.add_argument("--no-fit-cache",action="store_true")
    p.add_argument("--rebuild-fits",action="store_true")
    p.add_argument("--exclude-tsu-identity-fail",action="store_true")
    p.add_argument("--countries")
    p.add_argument("--write-country-pngs",action="store_true")
    p.add_argument(
        "--allow-upstream-red-flags",action="store_true",
        help="do not hard-fail on impossible pig-zero rows; for debugging only"
    )
    return p.parse_args()


def _prune_threshold_v51(beta: np.ndarray) -> float:
    beta=np.asarray(beta,float)
    return max(
        PRUNE_BETA_ABS_V51,
        PRUNE_BETA_SHARE_V51*float(np.nansum(np.maximum(beta,0.0))),
    )



def _upstream_qc_v51(
    panel: pd.DataFrame,
    upstream_meta: dict[str,Any],
) -> pd.DataFrame:
    """Model-side continuity guard.

    A structural-zero domestic pig series is NOT fatal merely because generic
    non-electric steel production exists.  V51.1 only flags a fatal continuity
    break when the zero run starts immediately after a stable positive domestic
    pig/non-electric history.

    This model-side check is intentionally narrower than the builder's physical
    repair rule because the model-ready panel no longer carries a clean BOF
    column.  The authoritative repair is performed upstream by builder V7.9,
    which uses actual bof_pro.
    """
    rows=[]

    # Continuity-based pig-zero sanity check.
    need={
        "country","year","pig_total_production_kt",
        "non_electric_steel_production_kt","pig_total_production_source",
    }
    if need.issubset(panel.columns):
        for country,g in panel.groupby("country",sort=True):
            z=g.sort_values("year").copy()
            pig=pd.to_numeric(z.pig_total_production_kt,errors="coerce").to_numpy(float)
            non=pd.to_numeric(z.non_electric_steel_production_kt,errors="coerce").to_numpy(float)
            years=pd.to_numeric(z.year,errors="coerce").to_numpy(float)
            src=z.pig_total_production_source.fillna("").astype(str).str.casefold().to_numpy()

            positive=[]
            candidate=[]
            for i in range(len(z)):
                if not math.isfinite(years[i]):
                    continue
                y=int(years[i])
                if (
                    math.isfinite(pig[i]) and pig[i]>1.0
                    and math.isfinite(non[i]) and non[i]>=100.0
                ):
                    ratio=pig[i]/non[i]
                    if 0.20<=ratio<=1.20:
                        positive.append((y,float(ratio)))
                if (
                    math.isfinite(pig[i]) and pig[i]<=1.0
                    and math.isfinite(non[i]) and non[i]>=100.0
                    and "structural_zero" in src[i]
                ):
                    candidate.append((y,float(non[i])))

            if candidate:
                cyears=[y for y,_ in candidate]
                runs=[]
                cur=[cyears[0]]
                for y in cyears[1:]:
                    if y==cur[-1]+1:
                        cur.append(y)
                    else:
                        runs.append(cur);cur=[y]
                runs.append(cur)

                for run in runs:
                    start_year=run[0]
                    hist=[
                        (y,r) for y,r in positive
                        if start_year-5<=y<start_year
                    ][-5:]
                    ratios=np.asarray([r for _,r in hist],float)
                    if len(ratios)<3:
                        continue
                    last_positive=hist[-1][0]
                    if start_year-last_positive>1:
                        continue
                    mean=float(np.mean(ratios))
                    sd=float(np.std(ratios,ddof=1)) if len(ratios)>=2 else 0.0
                    cv=sd/abs(mean) if abs(mean)>1e-12 else math.inf
                    med=float(np.median(ratios))
                    if not (math.isfinite(cv) and cv<=0.20 and 0.20<=med<=1.20):
                        continue

                    rows.append({
                        "country":str(country),
                        "year":int(start_year),
                        "flag":"pig_structural_zero_breaks_recent_positive_continuity",
                        "severity":"fatal",
                        "value":0.0,
                        "context":(
                            f"zero run {run[0]}-{run[-1]} begins after "
                            f"positive pig/non-electric history; "
                            f"median ratio={med:.3f}, CV={cv:.3f}, "
                            f"history={','.join(str(y) for y,_ in hist)}"
                        ),
                    })

    # Exogenous OOS production shocks are report-only stress flags.
    for country,g in panel.groupby("country",sort=True):
        z=g[g.year.between(2019,2024)].sort_values("year")
        q=pd.to_numeric(z.Q,errors="coerce").to_numpy(float)
        yy=z.year.to_numpy(int)
        for j in range(1,len(z)):
            if np.isfinite(q[j-1]) and q[j-1]>0 and np.isfinite(q[j]):
                rel=(q[j]-q[j-1])/q[j-1]
                if rel<=-OOS_Q_SHOCK_REL_V51:
                    rows.append({
                        "country":str(country),"year":int(yy[j]),
                        "flag":"large_OOS_crude_steel_drop",
                        "severity":"stress",
                        "value":float(rel),
                        "context":f"Q YoY={100*rel:.1f}%",
                    })

    return pd.DataFrame(
        rows,
        columns=["country","year","flag","severity","value","context"],
    )



def _solve_pruned_candidate_v51(
    d:dict[str,np.ndarray],
    kernels:np.ndarray,
    raw_beta:np.ndarray,
) -> dict[str,Any] | None:
    """Prune tiny modes, refit coefficients, iterate pruning to fixed point."""
    K=len(kernels)
    raw_beta=np.asarray(raw_beta,float)
    keep=np.where(raw_beta>=_prune_threshold_v51(raw_beta))[0].tolist()

    # At most K+1 iterations.
    alpha=math.nan
    beta=np.array([],float)
    for _ in range(K+1):
        kk=kernels[keep] if keep else np.empty((0,N_LAGS),float)
        R=np.asarray(d["T"],float)@kk.T if keep else np.empty((len(d["years"]),0),float)
        tr=(
            np.asarray(d["train"],bool)
            &np.isfinite(d["Q"])&np.isfinite(d["G"])
            &np.isfinite(d["W"])&(d["W"]>0)
            &np.isfinite(R).all(axis=1)
        )
        sol=solve_country_l1(
            np.asarray(d["Q"])[tr],R[tr],np.asarray(d["G"])[tr],np.asarray(d["W"])[tr]
        )
        if sol is None:
            return None
        alpha,beta=sol
        if not keep:
            break
        thr=_prune_threshold_v51(beta)
        local_keep=np.where(beta>=thr)[0].tolist()
        new_keep=[keep[j] for j in local_keep]
        if new_keep==keep:
            break
        keep=new_keep

    kk=kernels[keep] if keep else np.empty((0,N_LAGS),float)
    R=np.asarray(d["T"],float)@kk.T if keep else np.empty((len(d["years"]),0),float)
    pred=alpha*np.asarray(d["Q"],float)+(R@beta if len(beta) else 0.0)
    h=(np.asarray(beta,float)@kk) if len(beta) else np.zeros(N_LAGS,float)

    def score(mask):
        m=(
            np.asarray(mask,bool)&np.isfinite(d["G"])&np.isfinite(pred)
            &np.isfinite(d["W"])&(d["W"]>0)
        )
        n=int(m.sum())
        ae=float(np.sum(d["W"][m]*np.abs(d["G"][m]-pred[m]))) if n else 0.0
        den=float(np.sum(d["W"][m]*np.abs(d["G"][m]))) if n else 0.0
        return n,ae,den,(ae/den if den>1e-12 else math.nan)

    tn,tae,tden,tw=score(d["train"])
    hn,hae,hden,hw=score(d["test"])
    return {
        "alpha":float(alpha),
        "beta":np.asarray(beta,float),
        "keep_raw_indices":keep,
        "kernels":kk,
        "pred":np.asarray(pred,float),
        "h":np.asarray(h,float),
        "effective_K":len(keep),
        "train_n":tn,"train_abs_error":tae,"train_abs_observed":tden,"train_wape":tw,
        "holdout_n":hn,"holdout_abs_error":hae,"holdout_abs_observed":hden,"holdout_wape":hw,
    }


def _origin_diagnostic_v153(years, observed, fitted, origin):
    """Record the origin residual for QA only. Never adjust direct forecasts."""
    idx = np.flatnonzero(np.asarray(years, dtype=int) == int(origin))
    if len(idx) != 1:
        return 0.0, False, math.nan, math.nan
    k = int(idx[0])
    return 0.0, False, numeric(observed[k]), numeric(fitted[k])


def _candidate_origin_diagnostic_v153(predictions, country, origin, nominal):
    z = predictions[(predictions.country.astype(str)==str(country)) &
                    (predictions.cutoff==int(origin)) &
                    (predictions.nominal_search_K==int(nominal)) &
                    (predictions.year==int(origin))]
    return _origin_diagnostic_v153(z.year.to_numpy(), z.observed_G_kt.to_numpy(),
                                  z.unanchored_predicted_G_kt.to_numpy(), origin)


def _pruned_candidates_v51(
    scores:pd.DataFrame,kernels_df:pd.DataFrame,
    annual_by_cutoff:dict[int,dict[str,dict[str,np.ndarray]]],
)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    score_rows=[]; component_rows=[]; curve_rows=[]; pred_rows=[]
    for (country,cutoff,K),g in kernels_df.groupby(["country","cutoff","K"],sort=True):
        K=int(K); cutoff=int(cutoff)
        d=annual_by_cutoff.get(cutoff,{}).get(country)
        if d is None or len(g)!=K:
            continue
        g=g.sort_values("kernel")
        kk=kernels_from_params(
            g[["mean_parameter_years","std_parameter_years"]].to_numpy(float),K
        )
        raw_beta=pd.to_numeric(g.beta,errors="coerce").fillna(0).to_numpy(float)
        out=_solve_pruned_candidate_v51(d,kk,raw_beta)
        if out is None:
            continue
        raw_pred = np.asarray(out["pred"], float)
        adjustment, applied, anchor_obs, anchor_fit = _origin_diagnostic_v153(
            d["years"], d["G"], raw_pred, cutoff)
        operational_pred = raw_pred.copy()
        test = np.asarray(d["test"], bool)
        # Direct structural predictions also determine candidate holdout scores.
        mask = test & np.isfinite(d["G"]) & np.isfinite(operational_pred) & np.isfinite(d["W"]) & (d["W"]>0)
        ae = float(np.sum(d["W"][mask]*np.abs(d["G"][mask]-operational_pred[mask])))
        den = float(np.sum(d["W"][mask]*np.abs(d["G"][mask])))
        row={
            "country":country,"cutoff":cutoff,"nominal_search_K":K,
            "effective_K":out["effective_K"],
            "forecast_anchor_adjustment_kt":adjustment,"forecast_anchor_applied":applied,
            "forecast_anchor_observed_G_kt":anchor_obs,"forecast_anchor_model_G_kt":anchor_fit,
            "unanchored_holdout_wape":out["holdout_wape"],
            "prune_threshold_initial":_prune_threshold_v51(raw_beta),
            "raw_beta_sum":float(raw_beta.sum()),
            "pruned_beta_sum":float(out["beta"].sum()),
            "pruned_alpha_production":out["alpha"],
            "train_n":out["train_n"],"train_abs_error":out["train_abs_error"],
            "train_abs_observed":out["train_abs_observed"],"train_wape":out["train_wape"],
            "holdout_n":int(mask.sum()),"holdout_abs_error":ae,
            "holdout_abs_observed":den,"holdout_wape":ae/den if den>1e-12 else math.nan,
            "retained_raw_kernel_indices_json":json.dumps([i+1 for i in out["keep_raw_indices"]]),
        }
        score_rows.append(row)

        for j,(raw_idx,beta,H) in enumerate(zip(out["keep_raw_indices"],out["beta"],out["kernels"]),1):
            kd=kernel_diagnostics(
                H[None,:],
                g.iloc[[raw_idx]][["mean_parameter_years","std_parameter_years"]].to_numpy(float)
            ).iloc[0].to_dict()
            mean_par=numeric(g.iloc[raw_idx].mean_parameter_years)
            std_par=numeric(g.iloc[raw_idx].std_parameter_years)
            centroid=float(np.sum(LAGS*H))
            dstd=float(np.sqrt(np.sum((LAGS-centroid)**2*H)))
            bound_hit=bool(
                abs(mean_par-MEAN_BOUNDS[0])<=PARAM_BOUND_TOL_MEAN_V51
                or abs(mean_par-MEAN_BOUNDS[1])<=PARAM_BOUND_TOL_MEAN_V51
                or abs(std_par-STD_BOUNDS[0])<=PARAM_BOUND_TOL_STD_V51
                or abs(std_par-STD_BOUNDS[1])<=PARAM_BOUND_TOL_STD_V51
            )
            component_rows.append({
                "country":country,"cutoff":cutoff,"nominal_search_K":K,
                "effective_K":out["effective_K"],"effective_mode":j,
                "raw_kernel_index":raw_idx+1,"beta":float(beta),
                "continuous_mean_parameter_years":mean_par,
                "continuous_std_parameter_years":std_par,
                "discrete_centroid_years":centroid,
                "discrete_std_years":dstd,
                "mode_lag_years":int(LAGS[int(np.argmax(H))]),
                "continuous_to_discrete_centroid_shift_years":abs(mean_par-centroid),
                "parameter_boundary_hit":bound_hit,
                "truncation_sensitive":bool(
                    abs(mean_par-centroid)>=TRUNCATION_CENTROID_SHIFT_WARN_Y_V51
                ),
            })

        for li,lag in enumerate(LAGS.astype(int)):
            curve_rows.append({
                "country":country,"cutoff":cutoff,"nominal_search_K":K,
                "effective_K":out["effective_K"],"lag":lag,
                "pruned_effective_response_weight":float(out["h"][li]),
            })

        years=np.asarray(d["years"],int)
        for ii,y in enumerate(years):
            if y<FIT_YEAR_MIN or y>FIT_YEAR_MAX or not np.isfinite(out["pred"][ii]):
                continue
            pred_rows.append({
                "country":country,"cutoff":cutoff,"nominal_search_K":K,
                "effective_K":out["effective_K"],"year":int(y),
                "period":"train" if bool(d["train"][ii]) else (
                    "holdout" if bool(d["test"][ii]) else "other"
                ),
                "observed_G_kt":numeric(d["G"][ii]),
                "predicted_G_kt":numeric(operational_pred[ii]),
                "unanchored_predicted_G_kt":numeric(raw_pred[ii]),
                "forecast_anchor_adjustment_kt":adjustment,"forecast_anchor_applied":applied,
                "Q_component_kt":numeric(out["alpha"]*d["Q"][ii]),
            })
    return (
        pd.DataFrame(score_rows),pd.DataFrame(component_rows),
        pd.DataFrame(curve_rows),pd.DataFrame(pred_rows)
    )


def _pruned_primary_cv_v51(pruned_scores:pd.DataFrame)->pd.DataFrame:
    rows=[]
    d=pruned_scores[pruned_scores.cutoff.isin([2009,2014])]
    for (country,K),g in d.groupby(["country","nominal_search_K"],sort=True):
        valid=g[
            np.isfinite(pd.to_numeric(g.holdout_wape,errors="coerce"))
            &(pd.to_numeric(g.holdout_n,errors="coerce")>=COUNTRY_MIN_HOLDOUT_POINTS)
        ]
        ae=float(valid.holdout_abs_error.sum()); den=float(valid.holdout_abs_observed.sum())
        final=pruned_scores[
            (pruned_scores.country==country)&(pruned_scores.cutoff==2019)
            &(pruned_scores.nominal_search_K==K)
        ]
        rows.append({
            "country":country,"nominal_search_K":int(K),
            "n_primary_CV_folds":int(valid.cutoff.nunique()),
            "pooled_pruned_primary_CV_wape":ae/den if den>1e-12 else math.nan,
            "effective_K_final":(
                int(final.effective_K.iloc[0]) if len(final) else math.nan
            ),
            "effective_K_2009":(
                int(g.loc[g.cutoff==2009,"effective_K"].iloc[0])
                if len(g[g.cutoff==2009]) else math.nan
            ),
            "effective_K_2014":(
                int(g.loc[g.cutoff==2014,"effective_K"].iloc[0])
                if len(g[g.cutoff==2014]) else math.nan
            ),
        })
    return pd.DataFrame(rows)


def _select_pruned_models_v51(
    cv:pd.DataFrame,pruned_scores:pd.DataFrame,latest_G:dict[str,float]
)->pd.DataFrame:
    rows=[]
    for country,g in cv.groupby("country",sort=True):
        z=g[
            (g.n_primary_CV_folds>=2)
            &np.isfinite(pd.to_numeric(g.pooled_pruned_primary_CV_wape,errors="coerce"))
        ].copy()
        if z.empty:continue
        best=float(z.pooled_pruned_primary_CV_wape.min())
        near=z[z.pooled_pruned_primary_CV_wape<=best+CV_TOL_V51+1e-12].copy()
        near=near.sort_values(
            ["effective_K_final","nominal_search_K","pooled_pruned_primary_CV_wape"]
        )
        pick=near.iloc[0]
        nominal=int(pick.nominal_search_K)
        fin=pruned_scores[
            (pruned_scores.country==country)&(pruned_scores.cutoff==2019)
            &(pruned_scores.nominal_search_K==nominal)
        ]
        if fin.empty:continue
        f=fin.iloc[0]
        rows.append({
            "country":country,
            "latest_observed_G_kt":latest_G.get(country,math.nan),
            "selected_nominal_search_K":nominal,
            "selected_effective_K":int(f.effective_K),
            "best_pruned_primary_CV_wape":best,
            "selected_pruned_primary_CV_wape":numeric(pick.pooled_pruned_primary_CV_wape),
            "selected_final_OOS_wape":numeric(f.holdout_wape),
            "selected_alpha_production":numeric(f.pruned_alpha_production),
            "selected_beta_sum":numeric(f.pruned_beta_sum),
            "all_small_modes_removed":bool(int(f.effective_K)==0),
        })
    out=pd.DataFrame(rows)
    return out.sort_values(["latest_observed_G_kt","country"],ascending=[False,True])


def _selected_pruned_temporal_stability_v51(
    selection:pd.DataFrame,curves:pd.DataFrame
)->pd.DataFrame:
    rows=[]
    for _,s in selection.iterrows():
        c=s.country; K=int(s.selected_nominal_search_K)
        vals={}
        for cut in (2009,2014,2019):
            g=curves[
                (curves.country==c)&(curves.cutoff==cut)
                &(curves.nominal_search_K==K)
            ].sort_values("lag")
            if len(g)==MAX_LAG:
                vals[cut]=g.pruned_effective_response_weight.to_numpy(float)
        ds=[]
        for a,b in ((2009,2014),(2014,2019)):
            if a in vals and b in vals:
                d=_response_distances_v50(vals[a],vals[b])
                ds.append((a,b,d))
        rows.append({
            "country":c,
            "selected_nominal_search_K":K,
            "selected_effective_K":int(s.selected_effective_K),
            "primary_shape_TV_median":_finite_median_v50([d["shape_TV"] for _,_,d in ds]),
            "primary_shape_TV_max":_finite_max_v50([d["shape_TV"] for _,_,d in ds]),
            "primary_mass_symdiff_median":_finite_median_v50([d["mass_sym_difference"] for _,_,d in ds]),
            "primary_mass_symdiff_max":_finite_max_v50([d["mass_sym_difference"] for _,_,d in ds]),
            "primary_full_BrayCurtis_median":_finite_median_v50([d["full_response_BrayCurtis"] for _,_,d in ds]),
            "primary_full_BrayCurtis_max":_finite_max_v50([d["full_response_BrayCurtis"] for _,_,d in ds]),
        })
    return pd.DataFrame(rows)


def _selected_component_overlap_v51(
    selection:pd.DataFrame,components:pd.DataFrame
)->pd.DataFrame:
    rows=[]
    for _,s in selection.iterrows():
        c=s.country; nominal=int(s.selected_nominal_search_K)
        g=components[
            (components.country==c)&(components.cutoff==2019)
            &(components.nominal_search_K==nominal)
        ].sort_values("effective_mode")
        if g.empty:
            rows.append({
                "country":c,"selected_effective_K":0,
                "max_active_overlap":0.0,"has_strong_overlap_ge075":False,
            })
            continue
        # Reconstruct kernels from continuous parameters.
        kk=np.vstack([
            lognormal_kernel(
                numeric(r.continuous_mean_parameter_years),
                numeric(r.continuous_std_parameter_years)
            ) for _,r in g.iterrows()
        ])
        ovs=[]
        for i in range(len(kk)):
            for j in range(i+1,len(kk)):
                ovs.append(float(np.minimum(kk[i],kk[j]).sum()))
        mx=max(ovs) if ovs else 0.0
        rows.append({
            "country":c,"selected_effective_K":len(g),
            "max_active_overlap":mx,
            "has_strong_overlap_ge075":bool(mx>=0.75),
        })
    return pd.DataFrame(rows)


def _selected_parameter_audit_v51(
    selection:pd.DataFrame,components:pd.DataFrame
)->pd.DataFrame:
    rows=[]
    for _,s in selection.iterrows():
        c=s.country; nominal=int(s.selected_nominal_search_K)
        g=components[
            (components.country==c)&(components.cutoff==2019)
            &(components.nominal_search_K==nominal)
        ]
        for _,r in g.iterrows():
            rows.append({
                "country":c,
                "selected_nominal_search_K":nominal,
                "selected_effective_K":int(s.selected_effective_K),
                "effective_mode":int(r.effective_mode),
                "beta":numeric(r.beta),
                "discrete_centroid_years":numeric(r.discrete_centroid_years),
                "discrete_std_years":numeric(r.discrete_std_years),
                "mode_lag_years":int(r.mode_lag_years),
                "continuous_mean_parameter_years":numeric(r.continuous_mean_parameter_years),
                "continuous_std_parameter_years":numeric(r.continuous_std_parameter_years),
                "centroid_shift_years":numeric(r.continuous_to_discrete_centroid_shift_years),
                "parameter_boundary_hit":bool(r.parameter_boundary_hit),
                "truncation_sensitive":bool(r.truncation_sensitive),
            })
    return pd.DataFrame(rows)


def _interpret_pruned_v51(row:pd.Series)->str:
    k=int(row.selected_effective_K)
    if k==0:return "prompt_only_no_material_delayed_mode"
    if bool(row.get("upstream_fatal_flag",False)):
        return "invalid_upstream_data"
    if bool(row.get("large_OOS_Q_shock",False)):
        base="single_mode" if k==1 else "multi_mode"
        return f"{base}_with_external_regime_shock"
    if k==1:return "single_material_delayed_mode"
    if bool(row.get("has_strong_overlap_ge075",False)):
        return "multi_mode_but_redundant"
    return "multiple_distinct_material_modes"


def _country_scorecard_v51(
    selection:pd.DataFrame,temporal:pd.DataFrame,overlap:pd.DataFrame,
    qc:pd.DataFrame,param_audit:pd.DataFrame
)->pd.DataFrame:
    d=selection.merge(temporal,on=["country","selected_nominal_search_K","selected_effective_K"],how="left")
    d=d.merge(overlap,on=["country","selected_effective_K"],how="left")
    fatals=set(qc.loc[qc.severity.eq("fatal"),"country"].astype(str)) if len(qc) else set()
    shocks=set(qc.loc[qc.flag.eq("large_OOS_crude_steel_drop"),"country"].astype(str)) if len(qc) else set()
    d["upstream_fatal_flag"]=d.country.isin(fatals)
    d["large_OOS_Q_shock"]=d.country.isin(shocks)
    pa=param_audit.groupby("country").agg(
        n_selected_modes=("effective_mode","count"),
        n_parameter_boundary_hits=("parameter_boundary_hit","sum"),
        n_truncation_sensitive_modes=("truncation_sensitive","sum"),
    ).reset_index() if len(param_audit) else pd.DataFrame(columns=["country","n_selected_modes","n_parameter_boundary_hits","n_truncation_sensitive_modes"])
    d=d.merge(pa,on="country",how="left")

    # No retained delayed modes -> no parameter-audit rows.  After the left
    # merge this appears as NaN, but the semantic count is exactly zero.
    for _count_col in (
        "n_selected_modes",
        "n_parameter_boundary_hits",
        "n_truncation_sensitive_modes",
    ):
        if _count_col not in d.columns:
            d[_count_col] = 0
        d[_count_col] = (
            pd.to_numeric(d[_count_col], errors="coerce")
            .fillna(0)
            .astype(int)
        )

    d["alpha_at_upper_bound"]=np.isclose(
        pd.to_numeric(d.selected_alpha_production,errors="coerce"),
        HOME_SCRAP_BOUNDS[1],atol=ALPHA_BOUND_TOL_V51
    )
    d["interpretation_class"]=d.apply(_interpret_pruned_v51,axis=1)
    d["final_OOS_fit_class"]=d.selected_final_OOS_wape.apply(_fit_class_v50)
    return d


def _safe_int_v512(value, default: int = 0) -> int:
    """Convert integer-like diagnostics safely; NaN/None mean the supplied default."""
    try:
        v = float(value)
    except Exception:
        return int(default)
    return int(v) if math.isfinite(v) else int(default)


def _country_pages_v51(
    country:str,scorecard:pd.DataFrame,cv:pd.DataFrame,
    pruned_scores:pd.DataFrame,curves:pd.DataFrame,components:pd.DataFrame,
    predictions:pd.DataFrame,param_audit:pd.DataFrame,qc:pd.DataFrame,
)->list[plt.Figure]:
    ss=scorecard[scorecard.country==country]
    if ss.empty:return []
    s=ss.iloc[0]; nominal=int(s.selected_nominal_search_K); keff=int(s.selected_effective_K)

    fig1,axes=plt.subplots(2,2,figsize=(12.7,8.8))

    ax=axes[0,0]
    p=predictions[
        (predictions.country==country)&(predictions.cutoff==2019)
        &(predictions.nominal_search_K==nominal)
    ].sort_values("year")
    if len(p):
        obs=p.dropna(subset=["observed_G_kt"]).drop_duplicates("year")
        ax.plot(obs.year,obs.observed_G_kt/1000,linewidth=2.2,label="Observed")
        ax.plot(p.year,p.predicted_G_kt/1000,linewidth=1.8,label=f"Pruned effective K={keff}")
        ax.plot(p.year,p.Q_component_kt/1000,linewidth=1.0,alpha=.65,label="alpha Q")
        ax.axvspan(2019.5,2024.5,alpha=.08)
    ax.set_title("Selected pruned model: fit + untouched 2020-2024 OOS")
    ax.set_xlabel("Year");ax.set_ylabel("Domestic scrap generation (Mt)")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    ax=axes[0,1]
    g=cv[cv.country==country].sort_values("nominal_search_K")
    if len(g):
        ax.plot(g.nominal_search_K,100*g.pooled_pruned_primary_CV_wape,marker="o",label="Pruned primary CV")
        for _,r in g.iterrows():
            ax.annotate(
                f"eff {int(r.effective_K_final)}",
                (r.nominal_search_K,100*r.pooled_pruned_primary_CV_wape),
                xytext=(0,6),textcoords="offset points",ha="center",fontsize=7
            )
    fo=pruned_scores[(pruned_scores.country==country)&(pruned_scores.cutoff==2019)].sort_values("nominal_search_K")
    if len(fo):
        ax.plot(fo.nominal_search_K,100*fo.holdout_wape,marker="o",label="Final OOS")
    ax.axvline(nominal,linestyle="--",linewidth=1,label=f"search K={nominal} -> eff K={keff}")
    ax.set_xticks(list(K_VALUES_V47));ax.set_xlabel("Nominal search K")
    ax.set_ylabel("WAPE (%)");ax.set_title("Search family vs effective complexity")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    ax=axes[1,0]
    finalc=curves[(curves.country==country)&(curves.cutoff==2019)]
    for K,gk in finalc.groupby("nominal_search_K"):
        gk=gk.sort_values("lag")
        eff=int(pruned_scores[
            (pruned_scores.country==country)&(pruned_scores.cutoff==2019)
            &(pruned_scores.nominal_search_K==K)
        ].effective_K.iloc[0])
        ax.plot(
            gk.lag,gk.pruned_effective_response_weight,
            linewidth=2.2 if K==nominal else 1.0,
            label=f"search K={int(K)} -> eff {eff}"
        )
    ax.set_title("Pruned effective release responses")
    ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("h(lag)")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,ncol=2,fontsize=7)

    ax=axes[1,1]
    cg=components[
        (components.country==country)&(components.cutoff==2019)
        &(components.nominal_search_K==nominal)
    ].sort_values("effective_mode")
    if len(cg):
        total=np.zeros(N_LAGS)
        for _,r in cg.iterrows():
            H=lognormal_kernel(
                numeric(r.continuous_mean_parameter_years),
                numeric(r.continuous_std_parameter_years)
            )
            comp=numeric(r.beta)*H; total+=comp
            ax.plot(
                LAGS,comp,linewidth=1.7,
                label=(
                    f"M{int(r.effective_mode)} beta={numeric(r.beta):.2f}; "
                    f"centroid={numeric(r.discrete_centroid_years):.1f}±{numeric(r.discrete_std_years):.1f}y"
                )
            )
        ax.plot(LAGS,total,linewidth=2.6,label="Combined h(lag)")
        ax.set_title("Retained material modes only")
        ax.set_xlabel("Lag / age (years, including same-year lag 0)");ax.set_ylabel("beta x H")
        ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=7)
    else:
        ax.axis("off")
        ax.text(
            .5,.55,
            f"No delayed mode retained\n(beta < max({PRUNE_BETA_ABS_V51:.2f}, "
            f"{100*PRUNE_BETA_SHARE_V51:.0f}% of delayed mass))",
            ha="center",va="center",fontsize=13
        )
        ax.set_title("Delayed component pruned")

    fig1.suptitle(
        f"{country}: search K={nominal} -> effective K={keff} | {s.interpretation_class}\n"
        f"latest G={numeric(s.latest_observed_G_kt)/1000:.1f} Mt | final OOS={100*numeric(s.selected_final_OOS_wape):.1f}%",
        fontsize=13
    )
    fig1.tight_layout(rect=(0,0,1,.94))

    fig2,axes=plt.subplots(2,2,figsize=(12.7,8.8))
    ax=axes[0,0]
    for cut in (2004,2009,2014,2019):
        g=curves[
            (curves.country==country)&(curves.cutoff==cut)
            &(curves.nominal_search_K==nominal)
        ].sort_values("lag")
        if len(g):
            ax.plot(g.lag,g.pruned_effective_response_weight,
                    linestyle="--" if cut==2004 else "-",label=f"<= {cut}"+(" stress" if cut==2004 else ""))
    ax.set_title("Pruned response across cutoffs: shape + mass")
    ax.set_xlabel("Lag");ax.set_ylabel("h(lag)")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    ax=axes[0,1]
    for cut in (2004,2009,2014,2019):
        g=curves[
            (curves.country==country)&(curves.cutoff==cut)
            &(curves.nominal_search_K==nominal)
        ].sort_values("lag")
        if len(g):
            h=g.pruned_effective_response_weight.to_numpy(float); sm=h.sum()
            if sm>1e-12:
                ax.plot(g.lag,h/sm,linestyle="--" if cut==2004 else "-",label=f"<= {cut}"+(" stress" if cut==2004 else ""))
    ax.set_title("Pruned response across cutoffs: shape only")
    ax.set_xlabel("Lag");ax.set_ylabel("Normalized h")
    ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)

    ax=axes[1,0]
    # Discrete-vs-continuous parameter audit for selected retained modes.
    pa=param_audit[param_audit.country==country].sort_values("effective_mode")
    if len(pa):
        x=np.arange(len(pa))
        ax.errorbar(
            x,pa.discrete_centroid_years,
            yerr=pa.discrete_std_years,fmt="o",label="Actual discrete centroid ± std"
        )
        ax.scatter(x,pa.continuous_mean_parameter_years,marker="x",label="Continuous lognormal mean parameter")
        ax.set_xticks(x,[f"M{int(v)}" for v in pa.effective_mode])
        ax.set_ylabel("Years");ax.set_title("Actual discrete lifetime vs underlying parameter")
        ax.grid(alpha=.15);_legend_if_any_v50(ax,fontsize=8)
    else:
        ax.axis("off");ax.text(.5,.5,"No retained delayed mode",ha="center",va="center")

    ax=axes[1,1]
    ax.axis("off")
    flags=qc[qc.country==country]
    lines=[
        f"Search K -> effective K: {nominal} -> {keff}",
        f"Pruning: beta >= max({PRUNE_BETA_ABS_V51:.2f}, {100*PRUNE_BETA_SHARE_V51:.0f}% delayed mass)",
        f"Primary CV WAPE: {100*numeric(s.selected_pruned_primary_CV_wape):.2f}%",
        f"Final OOS WAPE: {100*numeric(s.selected_final_OOS_wape):.2f}%",
        f"alpha: {numeric(s.selected_alpha_production):.3f}",
        f"beta sum: {numeric(s.selected_beta_sum):.3f}",
        f"alpha upper-bound hit: {bool(s.alpha_at_upper_bound)}",
        "",
        f"Temporal shape TV med/max: {numeric(s.primary_shape_TV_median):.3f}/{numeric(s.primary_shape_TV_max):.3f}",
        f"Temporal mass change med/max: {numeric(s.primary_mass_symdiff_median):.3f}/{numeric(s.primary_mass_symdiff_max):.3f}",
        f"Temporal full BC med/max: {numeric(s.primary_full_BrayCurtis_median):.3f}/{numeric(s.primary_full_BrayCurtis_max):.3f}",
        f"Max retained-mode overlap: {numeric(s.max_active_overlap):.3f}",
        f"Boundary-hit retained modes: {_safe_int_v512(s.get('n_parameter_boundary_hits',0))}",
        f"Truncation-sensitive modes: {_safe_int_v512(s.get('n_truncation_sensitive_modes',0))}",
    ]
    if len(flags):
        lines+=["","DATA / REGIME FLAGS"]+[f"  {r.flag} ({r.year}): {r.context}" for r in flags.itertuples(index=False)]
    ax.text(.01,.99,"\n".join(lines),va="top",ha="left",family="monospace",fontsize=9)
    ax.set_title("Interpretation / diagnostics")

    fig2.suptitle(f"{country}: pruned-mode stability and data-quality diagnostics",fontsize=13)
    fig2.tight_layout(rect=(0,0,1,.95))
    return [fig1,fig2]


def _write_pdf_v51(path:Path,countries:list[str],scorecard:pd.DataFrame,cv:pd.DataFrame,
                   ps:pd.DataFrame,curves:pd.DataFrame,components:pd.DataFrame,
                   preds:pd.DataFrame,param_audit:pd.DataFrame,qc:pd.DataFrame,
                   png_dir:Path|None=None)->None:
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        page=0
        for c in countries:
            for fig in _country_pages_v51(c,scorecard,cv,ps,curves,components,preds,param_audit,qc):
                page+=1;pdf.savefig(fig,bbox_inches="tight")
                if png_dir is not None:
                    png_dir.mkdir(parents=True,exist_ok=True)
                    fig.savefig(png_dir/f"{page:03d}_{_safe_country_token_v47(c)}.png",dpi=170,bbox_inches="tight")
                plt.close(fig)


def _self_test_v51()->None:
    assert _prune_threshold_v51(np.array([.4,0]))==PRUNE_BETA_ABS_V51
    assert _prune_threshold_v51(np.array([.8,.2]))==0.10
    H1=lognormal_kernel(6,2);H2=lognormal_kernel(20,2)
    years=np.arange(1990,2025)
    d={
        "years":years,"Q":np.linspace(100,130,len(years)),
        "G":np.linspace(70,100,len(years)),"W":np.ones(len(years)),
        "T":np.tile(np.linspace(80,120,N_LAGS),(len(years),1)),
        "train":years<=2019,"test":years>=2020,
    }
    out=_solve_pruned_candidate_v51(d,np.vstack([H1,H2]),np.array([.4,.001]))
    assert out is not None and out["effective_K"]<=1


def _self_test_v512_runtimefix() -> None:
    # Exact regression for the reported crash:
    # a prompt-only country has no retained modes, hence param_audit has no row.
    selection = pd.DataFrame([{
        "country":"ToyPromptOnly",
        "latest_observed_G_kt":1000.0,
        "selected_nominal_search_K":1,
        "selected_effective_K":0,
        "best_pruned_primary_CV_wape":0.1,
        "selected_pruned_primary_CV_wape":0.1,
        "selected_final_OOS_wape":0.1,
        "selected_alpha_production":0.4,
        "selected_beta_sum":0.0,
        "all_small_modes_removed":True,
    }])
    temporal = pd.DataFrame([{
        "country":"ToyPromptOnly",
        "selected_nominal_search_K":1,
        "selected_effective_K":0,
        "primary_shape_TV_median":math.nan,
        "primary_shape_TV_max":math.nan,
        "primary_mass_symdiff_median":math.nan,
        "primary_mass_symdiff_max":math.nan,
        "primary_full_BrayCurtis_median":math.nan,
        "primary_full_BrayCurtis_max":math.nan,
    }])
    overlap = pd.DataFrame([{
        "country":"ToyPromptOnly",
        "selected_effective_K":0,
        "max_active_overlap":0.0,
        "has_strong_overlap_ge075":False,
    }])
    qc = pd.DataFrame(columns=["country","year","flag","severity","value","context"])
    param_audit = pd.DataFrame(columns=[
        "country","selected_nominal_search_K","selected_effective_K",
        "effective_mode","beta","parameter_boundary_hit","truncation_sensitive",
    ])
    sc = _country_scorecard_v51(selection,temporal,overlap,qc,param_audit)
    assert int(sc.iloc[0].n_selected_modes) == 0
    assert int(sc.iloc[0].n_parameter_boundary_hits) == 0
    assert int(sc.iloc[0].n_truncation_sensitive_modes) == 0
    assert _safe_int_v512(float("nan")) == 0




# =============================================================================
# V60 INTEGRATED FORWARD PIPELINE
# =============================================================================
from scipy.optimize import nnls
from matplotlib.backends.backend_pdf import PdfPages

PIPELINE_CODE_VERSION = "steel-scrap-forward-pipeline-v60-2026-08-25"
PIPELINE_RESULT_ZIP = "steel_scrap_forward_pipeline_v60_bundle.zip"
PIPELINE_OUTPUT_DIR = (
    SCRIPT_DIR.parent / "save2" / "steel" / "steel_scrap_forward_pipeline_v60_results"
).resolve()

VALIDATION_FINAL_ORIGIN = 2019
VALIDATION_FINAL_START = 2020
VALIDATION_FINAL_END = 2024
LATEST_YEARBOOK_YEAR_ALLOWED = 2025
DEFAULT_RECENT_WINDOW = 5
TSU_METHOD_TIE_TOL = 0.005
TSU_SENSITIVITY_DEFAULT = 0.10
MAX_UTILIZATION = 1.25

UPSTREAM_FOLDS_V60 = [
    ("primary_2010_2014", 2009, 2010, 2014, "primary"),
    ("primary_2015_2019", 2014, 2015, 2019, "primary"),
    ("final_2020_2024", 2019, 2020, 2024, "final"),
]

CAPACITY_PANEL_CANDIDATES_V60 = (
    "01_country_panel_used.csv",
    "tables/01_country_panel_used.csv",
    "results_shared3_centered5_absolute/tables/01_country_panel_used.csv",
    "save2/steel/processed_data/01_country_panel_used.csv",
    "save2/steel/01_country_panel_used.csv",
)

CAPACITY_ALIASES_V60 = {
    "country": ("country", "economy", "reporter", "area", "name"),
    "year": ("year", "yr", "time", "t"),
    "eaf_capacity": ("eaf_capacity", "capacity_eaf", "eaf_cap"),
    "bof_capacity": ("bof_capacity", "capacity_bof", "bof_cap"),
    "eaf_production": ("eaf_production", "production_eaf", "eaf_prod"),
    "bof_production": ("bof_production", "production_bof", "bof_prod"),
}

CORE_SCRAP_USE_CANDIDATES_V60 = (
    "scrap_consumption_kt",
    "scrap_consumption_integrated_mb_kt",
    "scrap_consumption_reported_kt",
)
CORE_EAF_PROD_CANDIDATES_V60 = (
    "electric_furnace_production_kt",
    "eaf_production_kt",
)
CORE_NON_EAF_PROD_CANDIDATES_V60 = (
    "non_electric_steel_production_kt",
    "bof_production_kt",
)
CORE_CASTING_CANDIDATES_V60 = (
    "iron_casting_production_kt",
    "foundry_iron_casting_kt",
)

CORE_SCRAP_IMPORT_CANDIDATES_V70 = (
    "scrap_import_kt",
    "scrap_imports_kt",
    "scrap_imp_kt",
)
CORE_SCRAP_EXPORT_CANDIDATES_V70 = (
    "scrap_export_kt",
    "scrap_exports_kt",
    "scrap_exp_kt",
)
CORE_SCRAP_IMPORT_SOURCE_CANDIDATES_V70 = (
    "scrap_import_source",
    "scrap_imports_source",
    "scrap_imp_source",
)
CORE_SCRAP_EXPORT_SOURCE_CANDIDATES_V70 = (
    "scrap_export_source",
    "scrap_exports_source",
    "scrap_exp_source",
)


def _clean_col_v60(x: object) -> str:
    return (
        str(x).strip().lower().replace("-", "_").replace("/", "_")
        .replace(" ", "_").replace("(", "").replace(")", "")
    )


def _resolve_aliases_v60(df: pd.DataFrame, aliases: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    out = df.copy()
    norm = {_clean_col_v60(c): c for c in out.columns}
    rename = {}
    for target, candidates in aliases.items():
        if target in out.columns:
            continue
        for cand in candidates:
            src = norm.get(_clean_col_v60(cand))
            if src is not None:
                rename[src] = target
                break
    return out.rename(columns=rename)


def _canonical_country_v60(s: pd.Series) -> pd.Series:
    repl = {
        "turkey": "Türkiye",
        "turkiye": "Türkiye",
        "russian federation": "Russia",
        "republic of korea": "South Korea",
        "korea, republic of": "South Korea",
        "korea rep.": "South Korea",
        "rep. of korea": "South Korea",
        "korea, rep.": "South Korea",
        "korea republic": "South Korea",
        "united states of america": "United States",
        "usa": "United States",
        "viet nam": "Vietnam",
        "czechia": "Czech Republic",
        "iran, islamic republic of": "Iran",
        "china, mainland": "China",
        "taiwan, china": "Taiwan",
        "hong kong sar, china": "Hong Kong",
    }
    raw = s.astype("string").str.strip()
    mapped = raw.str.lower().map(repl)
    return mapped.fillna(raw)


def _read_capacity_panel_v60(path: Path) -> pd.DataFrame:
    df = _resolve_aliases_v60(pd.read_csv(path), CAPACITY_ALIASES_V60)
    need = {"country", "year", "eaf_capacity", "bof_capacity"}
    missing = sorted(need - set(df.columns))
    if missing:
        raise ValueError(
            f"Capacity panel is missing {missing}. "
            f"Expected at least country/year/EAF capacity/BOF capacity. "
            f"Columns={list(df.columns)}"
        )
    df["country"] = _canonical_country_v60(df["country"])
    for c in ("year", "eaf_capacity", "bof_capacity", "eaf_production", "bof_production"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["country"].notna() & df["year"].notna()].copy()
    df["year"] = df["year"].astype(int)
    for c in ("eaf_capacity", "bof_capacity", "eaf_production", "bof_production"):
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan

    numeric = [c for c in df.columns if c not in {"country", "year"}]
    agg = {c: (lambda s: s.sum(min_count=1)) for c in numeric}
    df = df.groupby(["country", "year"], as_index=False).agg(agg)
    return df.sort_values(["country", "year"]).reset_index(drop=True)


def _resolve_capacity_panel_v60(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Capacity panel not found: {p}")
        return p

    roots = [
        Path.cwd().resolve(),
        SCRIPT_DIR.resolve(),
        SCRIPT_DIR.parent.resolve(),
    ]
    for root in roots:
        for rel in CAPACITY_PANEL_CANDIDATES_V60:
            p = (root / rel).resolve()
            if p.is_file():
                return p

    search_roots = [
        (SCRIPT_DIR.parent / "save2" / "steel").resolve(),
        SCRIPT_DIR.parent.resolve(),
    ]
    seen = set()
    for root in search_roots:
        if not root.exists() or root in seen:
            continue
        seen.add(root)
        matches = sorted(root.glob("**/01_country_panel_used.csv"))
        if matches:
            return matches[0].resolve()

    raise FileNotFoundError(
        "Could not find 01_country_panel_used.csv. "
        "Pass it explicitly with --capacity-panel PATH."
    )


def _first_optional_v60(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _infer_history_end_v60(panel: pd.DataFrame) -> int:
    p = panel.copy()
    good = p["Q"].notna() & p["TSU"].notna() & p["G"].notna()
    coverage = p.assign(_good=good).groupby("year")["_good"].sum()
    eligible = coverage[(coverage >= 5) & (coverage.index <= LATEST_YEARBOOK_YEAR_ALLOWED)]
    if eligible.empty:
        raise RuntimeError("No common Q/TSU/G historical year with >=5 countries.")
    return int(eligible.index.max())


def _build_master_panel_v60(core: pd.DataFrame, cap: pd.DataFrame) -> pd.DataFrame:
    p = core.copy()
    use_col = _first_optional_v60(p, CORE_SCRAP_USE_CANDIDATES_V60)
    eaf_col = _first_optional_v60(p, CORE_EAF_PROD_CANDIDATES_V60)
    non_col = _first_optional_v60(p, CORE_NON_EAF_PROD_CANDIDATES_V60)
    casting_col = _first_optional_v60(p, CORE_CASTING_CANDIDATES_V60)
    scrap_import_col = _first_optional_v60(p, CORE_SCRAP_IMPORT_CANDIDATES_V70)
    scrap_export_col = _first_optional_v60(p, CORE_SCRAP_EXPORT_CANDIDATES_V70)
    scrap_import_source_col = _first_optional_v60(p, CORE_SCRAP_IMPORT_SOURCE_CANDIDATES_V70)
    scrap_export_source_col = _first_optional_v60(p, CORE_SCRAP_EXPORT_SOURCE_CANDIDATES_V70)

    # Keep the model drivers plus the national scrap-trade values and provenance
    # already constructed by the Yearbook data builder.  That upstream builder
    # is Worldsteel-first and uses BACI only to fill unresolved/missing direct
    # trade; dropping these fields here would destroy that source hierarchy.
    keep = ["country", "year", "Q", "TSU", "G", "ASU", "fit_weight"]
    for c in (
        use_col, eaf_col, non_col, casting_col,
        scrap_import_col, scrap_export_col,
        scrap_import_source_col, scrap_export_source_col,
    ):
        if c is not None and c not in keep:
            keep.append(c)
    for c in (
        "tsu_source", "true_steel_use_source", "tsu_model_source",
        "scrap_consumption_source", "scrap_quality_class",
        "domestic_scrap_generation_status", "continent",
    ):
        if c in p.columns and c not in keep:
            keep.append(c)

    p = p[keep].copy()
    rename = {}
    if use_col is not None:
        rename[use_col] = "scrap_use_actual"
    if eaf_col is not None:
        rename[eaf_col] = "eaf_production_core"
    if non_col is not None:
        rename[non_col] = "bof_or_non_eaf_production_core"
    if casting_col is not None:
        rename[casting_col] = "casting_production_actual"
    if scrap_import_col is not None:
        rename[scrap_import_col] = "scrap_import_kt"
    if scrap_export_col is not None:
        rename[scrap_export_col] = "scrap_export_kt"
    if scrap_import_source_col is not None:
        rename[scrap_import_source_col] = "scrap_import_source"
    if scrap_export_source_col is not None:
        rename[scrap_export_source_col] = "scrap_export_source"
    # Avoid pandas creating duplicate names when the source already used the
    # canonical name.
    rename = {k: v for k, v in rename.items() if k != v}
    p = p.rename(columns=rename)

    c = cap.rename(columns={
        "eaf_production": "eaf_production_capacity_panel",
        "bof_production": "bof_production_capacity_panel",
    })
    out = p.merge(c, on=["country", "year"], how="outer")
    out["country"] = _canonical_country_v60(out["country"])
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out = out.dropna(subset=["country", "year"]).copy()
    out["year"] = out["year"].astype(int)

    for col in out.columns:
        if col == "country" or col == "year" or col.endswith("_source") or col in {"scrap_quality_class", "domestic_scrap_generation_status", "continent"}:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "eaf_production_core" in out.columns:
        out["eaf_production_actual"] = out["eaf_production_core"]
    else:
        out["eaf_production_actual"] = np.nan
    if "eaf_production_capacity_panel" in out.columns:
        out["eaf_production_actual"] = out["eaf_production_actual"].combine_first(
            out["eaf_production_capacity_panel"]
        )

    if "bof_production_capacity_panel" in out.columns:
        out["bof_production_actual"] = out["bof_production_capacity_panel"]
    else:
        out["bof_production_actual"] = np.nan
    if "bof_or_non_eaf_production_core" in out.columns:
        out["bof_production_actual"] = out["bof_production_actual"].combine_first(
            out["bof_or_non_eaf_production_core"]
        )

    out["route_other_production_actual"] = (
        pd.to_numeric(out["Q"], errors="coerce")
        - pd.to_numeric(out["eaf_production_actual"], errors="coerce").fillna(0.0)
        - pd.to_numeric(out["bof_production_actual"], errors="coerce").fillna(0.0)
    )
    out.loc[out["route_other_production_actual"] < 0, "route_other_production_actual"] = 0.0

    # Accounting identity used only as an audit; selected national trade below
    # remains the original Yearbook-first import/export pair.
    if "scrap_use_actual" in out.columns:
        out["accounting_net_import_from_G_use_kt"] = (
            pd.to_numeric(out["scrap_use_actual"], errors="coerce")
            - pd.to_numeric(out["G"], errors="coerce")
        )
    return out.sort_values(["country", "year"]).reset_index(drop=True)


def _recent_values_v60(g: pd.DataFrame, origin: int, col: str, window: int) -> pd.Series:
    if col not in g.columns:
        return pd.Series(dtype=float)
    x = pd.to_numeric(
        g.loc[g["year"].between(origin-window+1, origin), col],
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan).dropna()
    return x


def _recent_median_v60(g: pd.DataFrame, origin: int, col: str, window: int) -> float:
    x = _recent_values_v60(g, origin, col, window)
    return float(x.median()) if len(x) else math.nan


def _capacity_series_value_v60(g: pd.DataFrame, year: int, col: str) -> float:
    if col not in g.columns:
        return math.nan
    z = g.loc[g["year"] <= int(year), ["year", col]].dropna(subset=[col]).sort_values("year")
    if z.empty:
        return math.nan
    return numeric(z.iloc[-1][col])


def _global_recent_utilization_v60(master: pd.DataFrame, origin: int, route: str, window: int) -> float:
    prod = f"{route}_production_actual"
    cap = f"{route}_capacity"
    if prod not in master.columns or cap not in master.columns:
        return math.nan
    z = master[master["year"].between(origin-window+1, origin)].copy()
    return ratio_of_sums(
        z[prod], z[cap], lower=0.0, upper=MAX_UTILIZATION
    )


def _forecast_production_path_v60(
    master: pd.DataFrame,
    country: str,
    origin: int,
    target_years: list[int],
    window: int,
    method: str = "capacity_recent_utilization",
) -> pd.DataFrame:
    g = master[master["country"].astype(str) == str(country)].sort_values("year")
    if g.empty:
        return pd.DataFrame()

    q_hist = _recent_values_v60(g, origin, "Q", min(3, window))
    q_persistence = float(q_hist.median()) if len(q_hist) else math.nan

    route_params = {}
    for route in ("eaf", "bof"):
        cap_col = f"{route}_capacity"
        prod_col = f"{route}_production_actual"
        z = g[g["year"].between(origin-window+1, origin)].copy()
        u = ratio_of_sums(
            z[prod_col], z[cap_col], lower=0.0, upper=MAX_UTILIZATION
        )
        if not math.isfinite(u):
            u = _global_recent_utilization_v60(master, origin, route, window)
        if not math.isfinite(u):
            u = 0.0
        route_params[route] = float(np.clip(u, 0.0, MAX_UTILIZATION))

    other = _recent_values_v60(g, origin, "route_other_production_actual", window)
    other_level = float(other.median()) if len(other) else 0.0

    rows = []
    for year in target_years:
        if method == "production_persistence":
            rows.append({
                "country": country,
                "origin": origin,
                "year": int(year),
                "production_method": method,
                "Q_forecast_kt": q_persistence,
                "eaf_production_forecast_kt": math.nan,
                "bof_production_forecast_kt": math.nan,
                "other_production_forecast_kt": math.nan,
                "eaf_capacity_kt": _capacity_series_value_v60(g, year, "eaf_capacity"),
                "bof_capacity_kt": _capacity_series_value_v60(g, year, "bof_capacity"),
                "eaf_utilization_assumption": route_params["eaf"],
                "bof_utilization_assumption": route_params["bof"],
            })
            continue

        ecap = _capacity_series_value_v60(g, year, "eaf_capacity")
        bcap = _capacity_series_value_v60(g, year, "bof_capacity")
        qe = ecap * route_params["eaf"] if math.isfinite(ecap) else math.nan
        qb = bcap * route_params["bof"] if math.isfinite(bcap) else math.nan

        if math.isfinite(qe) or math.isfinite(qb):
            total = (qe if math.isfinite(qe) else 0.0) + (qb if math.isfinite(qb) else 0.0) + max(other_level, 0.0)
            source = method
        else:
            total = q_persistence
            source = "capacity_unavailable_fallback_persistence"

        rows.append({
            "country": country,
            "origin": origin,
            "year": int(year),
            "production_method": source,
            "Q_forecast_kt": total,
            "eaf_production_forecast_kt": qe,
            "bof_production_forecast_kt": qb,
            "other_production_forecast_kt": other_level,
            "eaf_capacity_kt": ecap,
            "bof_capacity_kt": bcap,
            "eaf_utilization_assumption": route_params["eaf"],
            "bof_utilization_assumption": route_params["bof"],
        })
    return pd.DataFrame(rows)


def _forecast_tsu_path_v60(
    master: pd.DataFrame,
    country: str,
    origin: int,
    q_forecast: pd.DataFrame,
    window: int,
    method: str,
) -> pd.DataFrame:
    g = master[master["country"].astype(str) == str(country)].sort_values("year")
    hist = g[g["year"] <= origin].copy()

    q = pd.to_numeric(hist["Q"], errors="coerce")
    tsu = pd.to_numeric(hist["TSU"], errors="coerce")
    ratio = (tsu / q.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    recent_mask = hist["year"].between(origin-window+1, origin)
    rr = ratio[recent_mask].dropna()
    rr = rr[(rr >= 0.25) & (rr <= 3.0)]
    recent = hist.loc[recent_mask]
    ratio_recent = ratio_of_sums(
        recent["TSU"], recent["Q"], lower=0.25, upper=3.0
    )
    ratio_cv = (
        float(rr.std(ddof=1) / abs(rr.mean()))
        if len(rr) >= 2 and abs(float(rr.mean())) > 1e-12
        else math.nan
    )

    tsu_recent = _recent_values_v60(hist, origin, "TSU", window)
    tsu_level = float(tsu_recent.median()) if len(tsu_recent) else math.nan

    rows = []
    for r in q_forecast.itertuples(index=False):
        if method == "tsu_q_ratio" and math.isfinite(ratio_recent) and math.isfinite(numeric(r.Q_forecast_kt)):
            val = ratio_recent * numeric(r.Q_forecast_kt)
            used = "tsu_q_ratio"
        else:
            val = tsu_level
            used = "tsu_persistence" if method == "tsu_persistence" else "ratio_unavailable_fallback_persistence"
        rows.append({
            "country": country,
            "origin": origin,
            "year": int(r.year),
            "tsu_method": used,
            "TSU_forecast_kt": val,
            "recent_TSU_Q_ratio": ratio_recent,
            "recent_TSU_Q_ratio_cv": ratio_cv,
        })
    return pd.DataFrame(rows)


def _score_rows_v60(df: pd.DataFrame, actual_col: str, pred_col: str, group_cols: list[str]) -> pd.DataFrame:
    d = df.copy()
    a = pd.to_numeric(d[actual_col], errors="coerce")
    p = pd.to_numeric(d[pred_col], errors="coerce")
    d = d[np.isfinite(a) & np.isfinite(p)].copy()
    d["_ae"] = (pd.to_numeric(d[pred_col], errors="coerce") - pd.to_numeric(d[actual_col], errors="coerce")).abs()
    d["_den"] = pd.to_numeric(d[actual_col], errors="coerce").abs()
    rows = []
    for keys, g in d.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        den = float(g["_den"].sum())
        row = {c: v for c, v in zip(group_cols, keys)}
        row.update({
            "n": int(len(g)),
            "abs_error_sum": float(g["_ae"].sum()),
            "abs_observed_sum": den,
            "wape": float(g["_ae"].sum()/den) if den > 1e-12 else math.nan,
            "mae": float(g["_ae"].mean()) if len(g) else math.nan,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def _build_upstream_backtests_v60(
    master: pd.DataFrame,
    countries: list[str],
    window: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prod_rows = []
    tsu_rows = []

    for fold_label, origin, start, end, fold_role in UPSTREAM_FOLDS_V60:
        years = list(range(start, end+1))
        for country in countries:
            for method in ("capacity_recent_utilization", "production_persistence"):
                qf = _forecast_production_path_v60(master, country, origin, years, window, method)
                if qf.empty:
                    continue
                actual = master[
                    (master["country"].astype(str)==str(country))
                    & (master["year"].between(start,end))
                ][["year","Q","TSU"]]
                qf = qf.merge(actual, on="year", how="left")
                for rr in qf.itertuples(index=False):
                    prod_rows.append({
                        "fold": fold_label, "fold_role": fold_role,
                        "origin": origin, "country": country, "year": int(rr.year),
                        "model": method,
                        "actual_Q_kt": numeric(rr.Q),
                        "predicted_Q_kt": numeric(rr.Q_forecast_kt),
                    })

            # Deployable TSU models use the capacity-driven Q forecast.
            qcap = _forecast_production_path_v60(
                master, country, origin, years, window, "capacity_recent_utilization"
            )
            if qcap.empty:
                continue
            actual = master[
                (master["country"].astype(str)==str(country))
                & (master["year"].between(start,end))
            ][["year","TSU"]]
            for method in ("tsu_q_ratio","tsu_persistence"):
                tf = _forecast_tsu_path_v60(master, country, origin, qcap, window, method)
                tf = tf.merge(actual, on="year", how="left")
                for rr in tf.itertuples(index=False):
                    tsu_rows.append({
                        "fold": fold_label, "fold_role": fold_role,
                        "origin": origin, "country": country, "year": int(rr.year),
                        "model": method,
                        "actual_TSU_kt": numeric(rr.TSU),
                        "predicted_TSU_kt": numeric(rr.TSU_forecast_kt),
                        "recent_TSU_Q_ratio": numeric(rr.recent_TSU_Q_ratio),
                        "recent_TSU_Q_ratio_cv": numeric(rr.recent_TSU_Q_ratio_cv),
                    })

    prod = pd.DataFrame(prod_rows)
    tsu = pd.DataFrame(tsu_rows)

    prod_scores = _score_rows_v60(
        prod, "actual_Q_kt", "predicted_Q_kt", ["fold_role","fold","model"]
    ) if len(prod) else pd.DataFrame()
    tsu_scores = _score_rows_v60(
        tsu, "actual_TSU_kt", "predicted_TSU_kt", ["fold_role","fold","model"]
    ) if len(tsu) else pd.DataFrame()
    return prod, prod_scores, tsu, tsu_scores


def _select_tsu_methods_v60(tsu_bt: pd.DataFrame, countries: list[str]) -> pd.DataFrame:
    rows = []
    for country in countries:
        z = tsu_bt[
            (tsu_bt["country"].astype(str)==str(country))
            & (tsu_bt["fold_role"]=="primary")
        ].copy()
        scores = _score_rows_v60(
            z, "actual_TSU_kt", "predicted_TSU_kt", ["model"]
        ) if len(z) else pd.DataFrame()
        if scores.empty:
            pick = "tsu_q_ratio"
            reason = "default_no_primary_backtest"
            best = math.nan
            ratio_wape = persistence_wape = math.nan
        else:
            smap = dict(zip(scores["model"], scores["wape"]))
            ratio_wape = numeric(smap.get("tsu_q_ratio", math.nan))
            persistence_wape = numeric(smap.get("tsu_persistence", math.nan))
            valid = scores[np.isfinite(pd.to_numeric(scores["wape"], errors="coerce"))].sort_values("wape")
            if valid.empty:
                pick = "tsu_q_ratio"
                reason = "default_no_finite_score"
                best = math.nan
            else:
                best = float(valid.iloc[0]["wape"])
                near = valid[valid["wape"] <= best + TSU_METHOD_TIE_TOL + 1e-12]
                if "tsu_q_ratio" in set(near["model"]):
                    pick = "tsu_q_ratio"
                    reason = "ratio_within_0.5pp_of_best"
                else:
                    pick = str(valid.iloc[0]["model"])
                    reason = "lower_primary_cv_wape"
        rows.append({
            "country": country,
            "selected_tsu_method": pick,
            "selection_reason": reason,
            "primary_ratio_wape": ratio_wape,
            "primary_persistence_wape": persistence_wape,
            "best_primary_tsu_wape": best,
        })
    return pd.DataFrame(rows)


def _fit_scrap_validation_v60(
    panel: pd.DataFrame,
    input_sha: str,
    workers: int,
    quick: bool,
    use_cache: bool,
    rebuild: bool,
    exclude_identity_fail: bool,
) -> dict[str, Any]:
    series = prepare_country_series(panel)
    annual_by_cutoff = {}
    fold_objects = {}
    payloads = []

    specs = [
        ("primary_2010_2014",2009,2010,2014),
        ("primary_2015_2019",2014,2015,2019),
        ("final_2020_2024",2019,2020,2024),
    ]

    for label, cutoff, hs, he in specs:
        fold = prepare_fold(series, cutoff, he, exclude_identity_fail)
        names = sorted(set(series) & set(fold["histories"]))
        annual = build_annual_cache(series, fold["histories"], set(names), cutoff, he)
        annual_by_cutoff[cutoff] = annual
        fold_objects[cutoff] = fold
        for c,d in annual.items():
            tr = (
                np.asarray(d["train"],bool)
                & np.isfinite(d["Q"]) & np.isfinite(d["G"])
                & np.isfinite(d["W"]) & (d["W"]>0)
                & np.isfinite(d["T"]).all(axis=1)
            )
            if int(tr.sum()) < COUNTRY_MIN_TRAIN_POINTS:
                continue
            payloads.append({
                "country":c, "annual":d, "input_sha":input_sha,
                "train_end":cutoff, "holdout_end":he,
                "quick":quick, "use_cache":use_cache, "rebuild":rebuild,
                "_cutoff_label":label, "_cutoff":cutoff,
                "_holdout_start":hs, "_holdout_end":he,
            })

    results = []
    workers = max(1,int(workers))
    if workers == 1:
        for i,p in enumerate(payloads,1):
            z = _fit_country_all_K_worker_v47(p)
            z = _annotate_result_cutoff_v48(
                z,p["_cutoff_label"],p["_cutoff"],p["_holdout_start"],p["_holdout_end"]
            )
            results.append(z)
            print(f"[SCRAP FIT {i:03d}/{len(payloads):03d}] {p['country']} <= {p['_cutoff']}: {'CACHE' if z.get('cache_hit') else 'FIT'}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_fit_country_all_K_worker_v47,p):p for p in payloads}
            done = 0
            for fut in as_completed(futs):
                p = futs[fut]
                z = fut.result()
                z = _annotate_result_cutoff_v48(
                    z,p["_cutoff_label"],p["_cutoff"],p["_holdout_start"],p["_holdout_end"]
                )
                results.append(z); done += 1
                print(f"[SCRAP FIT {done:03d}/{len(payloads):03d}] {p['country']} <= {p['_cutoff']}: {'CACHE' if z.get('cache_hit') else 'FIT'}")

    raw_scores = _flatten_results_v48(results,"summaries")
    raw_kernels = _flatten_results_v48(results,"kernels")
    raw_errors = _flatten_results_v48(results,"errors")
    raw_kernels, index_audit = _repair_kernel_indices_v50(raw_kernels)
    if raw_scores.empty:
        raise RuntimeError("No successful country scrap fits.")

    latest_g = _latest_G_map_v47(series, VALIDATION_FINAL_END)
    pruned_scores, components, curves, predictions = _pruned_candidates_v51(
        raw_scores, raw_kernels, annual_by_cutoff
    )
    cv = _pruned_primary_cv_v51(pruned_scores)
    selection = _select_pruned_models_v51(cv, pruned_scores, latest_g)

    return {
        "series":series,
        "annual_by_cutoff":annual_by_cutoff,
        "fold_objects":fold_objects,
        "raw_scores":raw_scores,
        "raw_kernels":raw_kernels,
        "raw_errors":raw_errors,
        "index_audit":index_audit,
        "pruned_scores":pruned_scores,
        "components":components,
        "curves":curves,
        "predictions":predictions,
        "cv":cv,
        "selection":selection,
    }


def _selected_validation_model_v60(
    country: str,
    selection: pd.DataFrame,
    pruned_scores: pd.DataFrame,
    components: pd.DataFrame,
) -> dict[str, Any] | None:
    s = selection[selection["country"].astype(str)==str(country)]
    if s.empty:
        return None
    nominal = int(s.iloc[0]["selected_nominal_search_K"])
    ps = pruned_scores[
        (pruned_scores["country"].astype(str)==str(country))
        & (pruned_scores["cutoff"]==VALIDATION_FINAL_ORIGIN)
        & (pruned_scores["nominal_search_K"]==nominal)
    ]
    if ps.empty:
        return None
    alpha = numeric(ps.iloc[0]["pruned_alpha_production"])
    cg = components[
        (components["country"].astype(str)==str(country))
        & (components["cutoff"]==VALIDATION_FINAL_ORIGIN)
        & (components["nominal_search_K"]==nominal)
    ].sort_values("effective_mode")
    h = np.zeros(N_LAGS,float)
    component_rows = []
    for _,r in cg.iterrows():
        H = lognormal_kernel(
            numeric(r["continuous_mean_parameter_years"]),
            numeric(r["continuous_std_parameter_years"]),
        )
        beta = numeric(r["beta"])
        h += beta*H
        component_rows.append({
            "mode":int(r["effective_mode"]),
            "beta":beta,
            "mean":numeric(r["continuous_mean_parameter_years"]),
            "std":numeric(r["continuous_std_parameter_years"]),
            "centroid":numeric(r["discrete_centroid_years"]),
            "dstd":numeric(r["discrete_std_years"]),
        })
    return {
        "alpha":alpha, "h":h, "components":component_rows,
        "nominal_search_K":nominal, "effective_K":len(component_rows),
    }


def _selected_upstream_final_paths_v60(
    master: pd.DataFrame,
    countries: list[str],
    tsu_methods: pd.DataFrame,
    window: int,
) -> tuple[pd.DataFrame,pd.DataFrame]:
    q_rows=[]; t_rows=[]
    method_map = dict(zip(tsu_methods["country"].astype(str),tsu_methods["selected_tsu_method"]))
    years = list(range(VALIDATION_FINAL_START,VALIDATION_FINAL_END+1))
    for country in countries:
        qf = _forecast_production_path_v60(
            master,country,VALIDATION_FINAL_ORIGIN,years,window,"capacity_recent_utilization"
        )
        if qf.empty:
            continue
        tf = _forecast_tsu_path_v60(
            master,country,VALIDATION_FINAL_ORIGIN,qf,window,
            method_map.get(country,"tsu_q_ratio"),
        )
        q_rows.append(qf); t_rows.append(tf)
    return (
        pd.concat(q_rows,ignore_index=True) if q_rows else pd.DataFrame(),
        pd.concat(t_rows,ignore_index=True) if t_rows else pd.DataFrame(),
    )


def _build_end_to_end_scrap_oos_v60(
    master: pd.DataFrame,
    validation: dict[str,Any],
    q_oos: pd.DataFrame,
    tsu_oos: pd.DataFrame,
) -> pd.DataFrame:
    selection = validation["selection"]
    pscore = validation["pruned_scores"]
    comps = validation["components"]
    hist2019 = validation["fold_objects"][2019]["histories"]

    rows=[]
    for country in selection["country"].astype(str):
        model = _selected_validation_model_v60(country,selection,pscore,comps)
        if model is None or country not in hist2019:
            continue
        hhist = hist2019[country].set_index("year")
        historical_tsu = pd.to_numeric(hhist["tsu_model_input_kt"],errors="coerce").to_dict()

        qg = q_oos[q_oos["country"].astype(str)==country].set_index("year")
        tg = tsu_oos[tsu_oos["country"].astype(str)==country].set_index("year")
        actual = master[master["country"].astype(str)==country].set_index("year")

        adjustment, applied, anchor_obs, anchor_fit = _candidate_origin_diagnostic_v153(
            validation["predictions"], country, VALIDATION_FINAL_ORIGIN, model["nominal_search_K"])
        forecast_tsu = {}
        for y in range(VALIDATION_FINAL_START,VALIDATION_FINAL_END+1):
            if y in tg.index:
                forecast_tsu[y] = numeric(tg.loc[y,"TSU_forecast_kt"])

        for y in range(VALIDATION_FINAL_START,VALIDATION_FINAL_END+1):
            qhat = numeric(qg.loc[y,"Q_forecast_kt"]) if y in qg.index else math.nan
            if not math.isfinite(qhat):
                continue
            delayed = 0.0
            ok = True
            for lag,weight in zip(LAGS.astype(int), np.asarray(model["h"], float)):
                yy = y-lag
                if yy <= VALIDATION_FINAL_ORIGIN:
                    tv = numeric(historical_tsu.get(yy,math.nan))
                else:
                    tv = numeric(forecast_tsu.get(yy,math.nan))
                if not math.isfinite(tv):
                    ok=False; break
                delayed += weight*tv
            if not ok:
                continue
            pred = model["alpha"]*qhat + delayed
            obs = numeric(actual.loc[y,"G"]) if y in actual.index else math.nan
            rows.append({
                "country":country,"year":y,
                "actual_G_kt":obs,
                "end_to_end_G_forecast_kt":float(pred),
                "unanchored_end_to_end_G_forecast_kt":pred,
                "forecast_anchor_adjustment_kt":adjustment,"forecast_anchor_applied":applied,
                "forecast_anchor_observed_G_kt":anchor_obs,"forecast_anchor_model_G_kt":anchor_fit,
                "alphaQ_forecast_kt":model["alpha"]*qhat,
                "delayed_forecast_kt":delayed,
                "Q_forecast_kt":qhat,
                "TSU_forecast_kt":numeric(forecast_tsu.get(y,math.nan)),
                "selected_effective_K":model["effective_K"],
                "selected_nominal_search_K":model["nominal_search_K"],
            })
    return pd.DataFrame(rows)


def _selected_conditional_oos_v60(validation:dict[str,Any]) -> pd.DataFrame:
    rows=[]
    selection=validation["selection"]
    preds=validation["predictions"]
    for _,s in selection.iterrows():
        c=str(s["country"]); nominal=int(s["selected_nominal_search_K"])
        g=preds[
            (preds["country"].astype(str)==c)
            & (preds["cutoff"]==VALIDATION_FINAL_ORIGIN)
            & (preds["nominal_search_K"]==nominal)
            & (preds["year"].between(VALIDATION_FINAL_START,VALIDATION_FINAL_END))
        ].copy()
        if g.empty:
            continue
        for _,r in g.iterrows():
            rows.append({
                "country":c,"year":int(r["year"]),
                "actual_G_kt":numeric(r["observed_G_kt"]),
                "conditional_G_forecast_kt":numeric(r["predicted_G_kt"]),
                "unanchored_conditional_G_forecast_kt":numeric(r["unanchored_predicted_G_kt"]),
                "forecast_anchor_adjustment_kt":numeric(r["forecast_anchor_adjustment_kt"]),
                "forecast_anchor_applied":bool(r["forecast_anchor_applied"]),
                "conditional_alphaQ_kt":numeric(r["Q_component_kt"]),
                "selected_effective_K":int(s["selected_effective_K"]),
                "selected_nominal_search_K":nominal,
            })
    return pd.DataFrame(rows)


def _fit_prompt_only_v60(d:dict[str,np.ndarray])->dict[str,Any]:
    train=np.asarray(d["train"],bool)
    R=np.empty((len(d["years"]),0),float)
    sol=solve_country_l1(
        np.asarray(d["Q"])[train],R[train],
        np.asarray(d["G"])[train],np.asarray(d["W"])[train],
    )
    if sol is None:
        return {"alpha":math.nan,"beta":np.array([]),"kernels":np.empty((0,MAX_LAG)),"h":np.zeros(N_LAGS)}
    alpha,beta=sol
    return {"alpha":float(alpha),"beta":np.array([]),"kernels":np.empty((0,MAX_LAG)),"h":np.zeros(N_LAGS)}


def _fit_full_history_selected_models_v60(
    validation:dict[str,Any],
    hist_end:int,
    quick:bool,
    exclude_identity_fail:bool,
) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,dict[str,Any]]:
    series=validation["series"]
    fold=prepare_fold(series,hist_end,hist_end,exclude_identity_fail)
    annual=build_annual_cache(series,fold["histories"],set(fold["histories"]),hist_end,hist_end)

    validation["final_tsu_fold"] = {"tsu_diag":fold["tsu_diag"],"history_df":fold["history_df"]}
    fit_rows=[]; comp_rows=[]; curve_rows=[]; model_map={}
    selection=validation["selection"]

    for i,s in enumerate(selection.itertuples(index=False),1):
        country=str(s.country)
        if country not in annual:
            continue
        d=annual[country]
        chosen_eff=int(s.selected_effective_K)

        # Forecast model complexity is the validated effective complexity.
        if chosen_eff <= 0:
            out=_fit_prompt_only_v60(d)
            alpha=out["alpha"]; beta=np.array([]); kernels=np.empty((0,MAX_LAG)); h=np.zeros(N_LAGS)
        else:
            raw=_fit_country_one_K_v47(
                country=country,d=d,K=chosen_eff,prev_best=None,quick=quick,
                seed=SOBOL_SEED+2025+sum(ord(ch) for ch in country),
            )
            p=np.asarray(raw["best_params"],float).reshape(chosen_eff,2)
            kernels=kernels_from_params(p,chosen_eff)
            raw_beta=np.array([numeric(r["beta"]) for r in raw["kernel_rows"]],float)
            pruned=_solve_pruned_candidate_v51(d,kernels,raw_beta)
            if pruned is None:
                continue
            alpha=pruned["alpha"];beta=pruned["beta"];kernels=pruned["kernels"];h=pruned["h"]

        pred=alpha*np.asarray(d["Q"],float)
        if len(beta):
            pred=pred+(np.asarray(d["T"],float)@kernels.T)@beta

        train=np.asarray(d["train"],bool)&np.isfinite(d["G"])&np.isfinite(pred)&(np.asarray(d["W"])>0)
        den=float(np.sum(np.abs(np.asarray(d["G"])[train])))
        fit_wape=float(np.sum(np.abs(np.asarray(d["G"])[train]-pred[train]))/den) if den>1e-12 else math.nan

        beta_sum=float(beta.sum()) if len(beta) else 0.0
        if beta_sum > OLD_SCRAP_BETA_SUM_UPPER + 1e-8:
            raise AssertionError(
                f"{country}: effective recovery rate {beta_sum:.8f} exceeds hard upper bound "
                f"{OLD_SCRAP_BETA_SUM_UPPER:.3f}"
            )
        beta_sum=float(np.clip(beta_sum,0.0,OLD_SCRAP_BETA_SUM_UPPER))
        fit_rows.append({
            "country":country,
            "validated_effective_K":chosen_eff,
            "final_refit_effective_K":int(len(beta)),
            "alpha_production":float(alpha),
            "beta_sum":beta_sum,
            "effective_recovery_rate":beta_sum,
            "recovery_rate_upper_bound":float(OLD_SCRAP_BETA_SUM_UPPER),
            "recovery_rate_at_upper_bound":bool(np.isclose(beta_sum,OLD_SCRAP_BETA_SUM_UPPER,rtol=0,atol=1e-8)),
            "full_history_fit_wape":fit_wape,
            "fit_through_year":hist_end,
        })

        for j in range(len(beta)):
            H=kernels[j]
            centroid=float(np.sum(LAGS*H))
            dstd=float(np.sqrt(np.sum((LAGS-centroid)**2*H)))
            comp_rows.append({
                "country":country,"effective_mode":j+1,
                "beta":float(beta[j]),
                "discrete_centroid_years":centroid,
                "discrete_std_years":dstd,
                "mode_lag_years":int(LAGS[int(np.argmax(H))]),
            })

        for li,lag in enumerate(LAGS.astype(int)):
            curve_rows.append({
                "country":country,"lag":lag,
                "effective_release_weight":float(h[li]),
                "normalized_release_weight":float(h[li]/h.sum()) if h.sum()>1e-12 else math.nan,
            })

        pred_map={}
        obs_map={}
        years_arr=np.asarray(d["years"],int)
        g_arr=np.asarray(d["G"],float)
        for idx,y in enumerate(years_arr):
            if y<=hist_end and math.isfinite(numeric(pred[idx])):
                pred_map[int(y)]=float(pred[idx])
            if y<=hist_end and math.isfinite(numeric(g_arr[idx])):
                obs_map[int(y)]=float(g_arr[idx])

        model_map[country]={
            "alpha":float(alpha),"beta":np.asarray(beta,float),
            "kernels":np.asarray(kernels,float),"h":np.asarray(h,float),
            "historical_fit":pred_map,
            "historical_observed":obs_map,
            "effective_recovery_rate":beta_sum,
            "tsu_history":fold["histories"][country].set_index("year")["tsu_model_input_kt"].to_dict(),
        }
        print(f"[FULL REFIT {i:02d}/{len(selection):02d}] {country}: validated K={chosen_eff} -> final K={len(beta)}")

    return pd.DataFrame(fit_rows),pd.DataFrame(comp_rows),pd.DataFrame(curve_rows),model_map


def _export_historical_fit_series_v68(
    master: pd.DataFrame,
    model_map: dict[str, Any],
    hist_end: int,
    start_year: int = 1990,
) -> pd.DataFrame:
    """Export the *exact* annual fitted series already produced by the final refit.

    IMPORTANT: this function does not reconstruct a fit from raw Q/TSU.  It
    serializes ``model_map[country]["historical_fit"]``, which is the same
    fitted series used by the integrated report.  The model-side TSU history is
    exported separately so downstream figure code never has to recreate the
    hidden/backcast history used by the fit.
    """
    rows: list[dict[str, Any]] = []
    if not model_map:
        return pd.DataFrame()

    master2 = master.copy()
    master2["country"] = master2["country"].astype(str)
    master2["year"] = pd.to_numeric(master2["year"], errors="coerce")

    for country, mm in model_map.items():
        country = str(country)
        fitmap = {int(y): float(v) for y, v in mm.get("historical_fit", {}).items() if np.isfinite(numeric(v))}
        if not fitmap:
            continue

        tsu_model_map = {
            int(y): float(v) for y, v in mm.get("tsu_history", {}).items()
            if np.isfinite(numeric(v))
        }
        alpha = float(mm.get("alpha", math.nan))

        sub = master2[(master2["country"] == country) &
                      (master2["year"] >= int(start_year)) &
                      (master2["year"] <= int(hist_end))].copy()
        sub = sub.sort_values("year")
        q_map = dict(zip(sub["year"].astype(int), pd.to_numeric(sub["Q"], errors="coerce")))
        g_map = dict(zip(sub["year"].astype(int), pd.to_numeric(sub["G"], errors="coerce")))
        raw_tsu_map = dict(zip(sub["year"].astype(int), pd.to_numeric(sub["TSU"], errors="coerce")))

        years = [y for y in sorted(fitmap) if int(start_year) <= y <= int(hist_end)]
        obs_series = pd.Series({y: numeric(g_map.get(y, math.nan)) for y in years}, dtype=float)
        fit_series = pd.Series({y: numeric(fitmap.get(y, math.nan)) for y in years}, dtype=float)
        obs_ma5 = calendar_ma(obs_series, 5)
        fit_ma5 = calendar_ma(fit_series, 5)

        for y in years:
            fitted = numeric(fitmap.get(y, math.nan))
            q = numeric(q_map.get(y, math.nan))
            prompt = alpha * q if np.isfinite(alpha) and np.isfinite(q) else math.nan
            delayed = fitted - prompt if np.isfinite(fitted) and np.isfinite(prompt) else math.nan
            rows.append({
                "country": country,
                "year": int(y),
                "observed_G_kt": numeric(g_map.get(y, math.nan)),
                "fitted_G_kt": fitted,
                "prompt_component_kt": prompt,
                "delayed_component_kt": delayed,
                "Q_kt": q,
                "raw_TSU_kt": numeric(raw_tsu_map.get(y, math.nan)),
                "model_TSU_input_kt": numeric(tsu_model_map.get(y, math.nan)),
                "observed_MA5_kt": numeric(obs_ma5.get(y, math.nan)),
                "fitted_MA5_kt": numeric(fit_ma5.get(y, math.nan)),
                "fit_through_year": int(hist_end),
                "fit_source": "exact_model_map_historical_fit",
            })

    return pd.DataFrame(rows)


def _forecast_future_upstream_v60(
    master:pd.DataFrame,
    countries:list[str],
    hist_end:int,
    forecast_end:int,
    tsu_methods:pd.DataFrame,
    window:int,
)->pd.DataFrame:
    method_map=dict(zip(tsu_methods["country"].astype(str),tsu_methods["selected_tsu_method"]))
    years=list(range(hist_end+1,forecast_end+1))
    rows=[]
    for country in countries:
        qf=_forecast_production_path_v60(
            master,country,hist_end,years,window,"capacity_recent_utilization"
        )
        if qf.empty:
            continue
        tf=_forecast_tsu_path_v60(
            master,country,hist_end,qf,window,method_map.get(country,"tsu_q_ratio")
        )
        z=qf.merge(tf[["country","year","tsu_method","TSU_forecast_kt","recent_TSU_Q_ratio","recent_TSU_Q_ratio_cv"]],
                   on=["country","year"],how="left")
        rows.append(z)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()


def _future_origin_anchor_v154(origin, observed, fitted):
    """Use the final reconstructed level only for the operational scenario."""
    obs, fit = numeric(observed), numeric(fitted)
    ok = math.isfinite(obs) and math.isfinite(fit)
    return (obs-fit if ok else 0.0), bool(ok), obs, fit


def _apply_future_anchor_v154(raw, adjustment):
    return np.maximum(0.0, np.asarray(raw, dtype=float) + float(adjustment))


def _forecast_scrap_from_models_v60(
    model_map:dict[str,Any],
    upstream:pd.DataFrame,
    hist_end:int,
    tsu_sensitivity:float,
)->pd.DataFrame:
    """Operational projection only: condition structural changes on the latest reconstruction.

    The structural model supplies future changes.  The forecast level is
    anchored to the last observed scrap-generation value:
        Ghat_t = G_obs_hist_end + (M_t - M_hist_end)
    where M is the fully refitted structural model.  This removes the
    observed-to-model splice residual without changing modeled future dynamics.

    Effective recovery (sum of delayed-response coefficients) is hard-bounded
    in [0, 1] during fitting.  Lag support uses the actual LAGS array, including
    lag 0 when MIN_LAG == 0.
    """
    rows=[]
    lag_ints=LAGS.astype(int)
    for country,model in model_map.items():
        u=upstream[upstream["country"].astype(str)==country].sort_values("year")
        if u.empty:
            continue
        tsu_hist={int(k):numeric(v) for k,v in model["tsu_history"].items()}
        tsu_future={int(r.year):numeric(r.TSU_forecast_kt) for r in u.itertuples(index=False)}

        anchor_obs=numeric(model.get("historical_observed",{}).get(hist_end,math.nan))
        anchor_fit=numeric(model.get("historical_fit",{}).get(hist_end,math.nan))
        anchor_adjustment, anchor_applied, _, _ = _future_origin_anchor_v154(hist_end, anchor_obs, anchor_fit)

        recovery_rate=float(np.sum(np.asarray(model.get("beta",[]),float))) if len(model.get("beta",[])) else 0.0
        if recovery_rate > OLD_SCRAP_BETA_SUM_UPPER + 1e-8:
            raise AssertionError(
                f"{country}: recovery rate {recovery_rate:.8f} exceeds bound {OLD_SCRAP_BETA_SUM_UPPER:.3f}"
            )
        recovery_rate=float(np.clip(recovery_rate,0.0,OLD_SCRAP_BETA_SUM_UPPER))

        for r in u.itertuples(index=False):
            y=int(r.year); q=numeric(r.Q_forecast_kt)
            if not math.isfinite(q):
                continue

            def delayed_for(scale_future:float)->float:
                val=0.0
                for lag,w in zip(lag_ints,np.asarray(model["h"],float)):
                    yy=y-int(lag)
                    if yy<=hist_end:
                        tv=numeric(tsu_hist.get(yy,math.nan))
                    else:
                        tv=numeric(tsu_future.get(yy,math.nan))
                        if math.isfinite(tv):
                            tv*=scale_future
                    if not math.isfinite(tv):
                        return math.nan
                    val+=float(w)*tv
                return val

            d0=delayed_for(1.0)
            dlo=delayed_for(1.0-tsu_sensitivity)
            dhi=delayed_for(1.0+tsu_sensitivity)
            if not math.isfinite(d0):
                continue
            base=model["alpha"]*q
            raw_total=base+d0
            raw_low=base+dlo if math.isfinite(dlo) else math.nan
            raw_high=base+dhi if math.isfinite(dhi) else math.nan
            anchored_total=float(_apply_future_anchor_v154(raw_total, anchor_adjustment))
            anchored_low=float(_apply_future_anchor_v154(raw_low, anchor_adjustment))
            anchored_high=float(_apply_future_anchor_v154(raw_high, anchor_adjustment))

            h=np.asarray(model["h"],float)
            hsum=float(np.sum(h))
            if hsum>1e-12:
                threshold=int(y-hist_end)
                hist_mask=lag_ints>=threshold
                historical_mass=float(np.sum(h[hist_mask]))/hsum
                historical_mass=float(np.clip(historical_mass,0,1))
            else:
                historical_mass=math.nan

            rows.append({
                "country":country,"year":y,
                "Q_forecast_kt":q,
                "TSU_forecast_kt":numeric(r.TSU_forecast_kt),
                "scrap_generation_forecast_kt":anchored_total,
                "scrap_generation_low_TSU_kt":anchored_low,
                "scrap_generation_high_TSU_kt":anchored_high,
                "unanchored_scrap_generation_forecast_kt":raw_total,
                "forecast_anchor_adjustment_kt":float(anchor_adjustment),
                "forecast_anchor_observed_G_kt":anchor_obs,
                "forecast_anchor_model_G_kt":anchor_fit,
                "forecast_anchor_year":int(hist_end),
                "forecast_anchor_applied":bool(anchor_applied),
                "forecast_anchor_mode":"exact_last_observation_level",
                "prompt_component_kt":base,
                "delayed_component_kt":d0,
                "effective_recovery_rate":recovery_rate,
                "recovery_rate_upper_bound":float(OLD_SCRAP_BETA_SUM_UPPER),
                "historical_TSU_coverage_of_delayed_response":historical_mass,
                "future_TSU_share_of_delayed_response":(
                    1.0-historical_mass if math.isfinite(historical_mass) else 0.0
                ),
                "tsu_method":r.tsu_method,
                "eaf_production_forecast_kt":numeric(r.eaf_production_forecast_kt),
                "bof_production_forecast_kt":numeric(r.bof_production_forecast_kt),
                "eaf_capacity_kt":numeric(r.eaf_capacity_kt),
                "bof_capacity_kt":numeric(r.bof_capacity_kt),
            })
    return pd.DataFrame(rows)


def _fit_scrap_demand_intensity_v60(master:pd.DataFrame,hist_end:int,window:int)->dict[str,Any]:
    need={"scrap_use_actual","eaf_production_actual","bof_production_actual"}
    if not need.issubset(master.columns):
        return {"available":False}

    z=master[master["year"]<=hist_end].copy()
    casting_available="casting_production_actual" in z.columns
    cols=["eaf_production_actual","bof_production_actual"]
    if casting_available:
        cols.append("casting_production_actual")

    w=z[["scrap_use_actual",*cols]].apply(pd.to_numeric,errors="coerce").dropna()
    if len(w)<30:
        return {"available":False}
    X=w[cols].to_numpy(float)
    y=w["scrap_use_actual"].to_numpy(float)
    coef,_=nnls(X,y)
    coeff=dict(zip(cols,[float(x) for x in coef]))

    scales={}
    casting_ratio={}
    for country,g in z.groupby("country",sort=True):
        recent=g[g["year"].between(hist_end-window+1,hist_end)].copy()
        base=np.zeros(len(recent),float)
        valid=np.ones(len(recent),bool)
        for c,b in coeff.items():
            x=pd.to_numeric(recent[c],errors="coerce").to_numpy(float)
            valid &= np.isfinite(x)
            base += b*np.nan_to_num(x,nan=0.0)
        actual=pd.to_numeric(recent["scrap_use_actual"],errors="coerce").to_numpy(float)
        scale=ratio_of_sums(actual, base)
        scales[str(country)]=float(np.clip(scale,0.0,3.0)) if math.isfinite(scale) else 1.0

        if casting_available:
            casting_share=ratio_of_sums(
                recent["casting_production_actual"], recent["Q"], lower=0.0, upper=1.0
            )
            casting_ratio[str(country)]=float(np.clip(casting_share,0,1)) if math.isfinite(casting_share) else 0.0
        else:
            casting_ratio[str(country)]=0.0

    return {
        "available":True,"coefficients":coeff,
        "country_scale":scales,"casting_ratio":casting_ratio,
    }


def _add_future_scrap_gap_v60(
    future_scrap:pd.DataFrame,
    demand_model:dict[str,Any],
)->pd.DataFrame:
    out=future_scrap.copy()
    if not demand_model.get("available",False):
        out["scrap_use_requirement_forecast_kt"]=np.nan
        out["domestic_scrap_gap_forecast_kt"]=np.nan
        return out

    coeff=demand_model["coefficients"]
    scales=demand_model["country_scale"]
    cratio=demand_model["casting_ratio"]
    demand=[]
    casting=[]
    for r in out.itertuples(index=False):
        c=str(r.country)
        qe=numeric(r.eaf_production_forecast_kt)
        qb=numeric(r.bof_production_forecast_kt)
        q=numeric(r.Q_forecast_kt)
        qc=(cratio.get(c,0.0)*q) if math.isfinite(q) else 0.0
        base=0.0
        if math.isfinite(qe):
            base+=coeff.get("eaf_production_actual",0.0)*qe
        if math.isfinite(qb):
            base+=coeff.get("bof_production_actual",0.0)*qb
        base+=coeff.get("casting_production_actual",0.0)*qc
        use=scales.get(c,1.0)*base
        demand.append(use);casting.append(qc)
    out["casting_production_forecast_kt"]=casting
    out["scrap_use_requirement_forecast_kt"]=demand
    out["domestic_scrap_gap_forecast_kt"]=(
        out["scrap_use_requirement_forecast_kt"]-out["scrap_generation_forecast_kt"]
    )
    return out


def _country_validation_summary_v60(
    master:pd.DataFrame,
    validation:dict[str,Any],
    conditional:pd.DataFrame,
    e2e:pd.DataFrame,
    tsu_methods:pd.DataFrame,
    prod_bt:pd.DataFrame,
    tsu_bt:pd.DataFrame,
)->pd.DataFrame:
    cond_score=_score_rows_v60(
        conditional,"actual_G_kt","conditional_G_forecast_kt",["country"]
    ) if len(conditional) else pd.DataFrame()
    e2e_score=_score_rows_v60(
        e2e,"actual_G_kt","end_to_end_G_forecast_kt",["country"]
    ) if len(e2e) else pd.DataFrame()

    pfinal=prod_bt[prod_bt["fold_role"]=="final"]
    pscore=_score_rows_v60(
        pfinal[pfinal["model"]=="capacity_recent_utilization"],
        "actual_Q_kt","predicted_Q_kt",["country"]
    ) if len(pfinal) else pd.DataFrame()

    tfinal=tsu_bt[tsu_bt["fold_role"]=="final"]
    tsel=tfinal.merge(
        tsu_methods[["country","selected_tsu_method"]],
        on="country",how="inner"
    )
    tsel=tsel[tsel["model"]==tsel["selected_tsu_method"]]
    tscore=_score_rows_v60(
        tsel,"actual_TSU_kt","predicted_TSU_kt",["country"]
    ) if len(tsel) else pd.DataFrame()

    latest=master[master["year"]<=VALIDATION_FINAL_END].sort_values("year").groupby("country").tail(1)
    latest=latest[["country","G"]].rename(columns={"G":"latest_validation_G_kt"})

    s=validation["selection"].copy()
    out=s.merge(latest,on="country",how="left")
    for df,col in [
        (cond_score,"conditional_scrap_OOS_wape"),
        (e2e_score,"end_to_end_scrap_OOS_wape"),
        (pscore,"capacity_production_OOS_wape"),
        (tscore,"selected_TSU_OOS_wape"),
    ]:
        if len(df):
            out=out.merge(df[["country","wape"]].rename(columns={"wape":col}),on="country",how="left")
        else:
            out[col]=np.nan
    out=out.merge(tsu_methods,on="country",how="left")
    return out.sort_values(["latest_validation_G_kt","country"],ascending=[False,True])


def _pooled_metric_v60(df:pd.DataFrame,actual_col:str,pred_col:str)->float:
    a=pd.to_numeric(df[actual_col],errors="coerce")
    p=pd.to_numeric(df[pred_col],errors="coerce")
    m=np.isfinite(a)&np.isfinite(p)
    den=float(np.abs(a[m]).sum())
    return float(np.abs(a[m]-p[m]).sum()/den) if den>1e-12 else math.nan


def _plot_global_validation_v60(
    build:Path,
    prod_bt:pd.DataFrame,
    tsu_bt:pd.DataFrame,
    tsu_methods:pd.DataFrame,
    conditional:pd.DataFrame,
    e2e:pd.DataFrame,
)->None:
    final_prod=prod_bt[(prod_bt["fold_role"]=="final")&(prod_bt["model"]=="capacity_recent_utilization")]
    final_tsu=tsu_bt[tsu_bt["fold_role"]=="final"].merge(
        tsu_methods[["country","selected_tsu_method"]],on="country",how="inner"
    )
    final_tsu=final_tsu[final_tsu["model"]==final_tsu["selected_tsu_method"]]

    vals=[
        _pooled_metric_v60(final_prod,"actual_Q_kt","predicted_Q_kt"),
        _pooled_metric_v60(final_tsu,"actual_TSU_kt","predicted_TSU_kt"),
        _pooled_metric_v60(conditional,"actual_G_kt","conditional_G_forecast_kt"),
        _pooled_metric_v60(e2e,"actual_G_kt","end_to_end_G_forecast_kt"),
    ]
    labels=[
        "Steel production\ncapacity-driven",
        "TSU\nselected model",
        "Scrap\nconditional",
        "Scrap\nend-to-end",
    ]
    fig,ax=plt.subplots(figsize=(8.8,5.2))
    x=np.arange(len(labels))
    ax.bar(x,100*np.asarray(vals,float))
    for i,v in enumerate(vals):
        if math.isfinite(v):
            ax.text(i,100*v+0.4,f"{100*v:.1f}%",ha="center",va="bottom",fontsize=9)
    ax.set_xticks(x,labels)
    ax.set_ylabel("Pooled WAPE (%)")
    ax.set_title("Validation ladder: upstream forecasts and scrap generation")
    ax.grid(axis="y",alpha=.18)
    fig.tight_layout()
    fig.savefig(build/"31_validation_ladder.png",dpi=240,bbox_inches="tight")
    plt.close(fig)


def _plot_country_oos_rank_v60(build:Path,summary:pd.DataFrame)->None:
    g=summary.head(20).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9.6,7.2))
    y=np.arange(len(g))
    h=.36
    ax.barh(y-h/2,100*g["conditional_scrap_OOS_wape"],height=h,label="Conditional Q+TSU")
    ax.barh(y+h/2,100*g["end_to_end_scrap_OOS_wape"],height=h,label="Capacity + forecast TSU")
    ax.set_yticks(y,g["country"])
    ax.set_xlabel("2020-2024 WAPE (%)")
    ax.set_title("Scrap-generation validation by latest scrap-production rank")
    ax.grid(axis="x",alpha=.18)
    ax.legend()
    fig.tight_layout()
    fig.savefig(build/"32_top_scrap_producers_validation.png",dpi=240,bbox_inches="tight")
    plt.close(fig)


def _plot_historical_tsu_coverage_v60(build:Path,future:pd.DataFrame,summary:pd.DataFrame)->None:
    if future.empty:
        return
    countries=summary.head(15)["country"].astype(str).tolist()
    years=sorted(future["year"].unique())
    mat=np.full((len(countries),len(years)),np.nan)
    for i,c in enumerate(countries):
        g=future[future["country"].astype(str)==c].set_index("year")
        for j,y in enumerate(years):
            if y in g.index:
                mat[i,j]=numeric(g.loc[y,"historical_TSU_coverage_of_delayed_response"])
    fig,ax=plt.subplots(figsize=(10.5,6.5))
    im=ax.imshow(mat,aspect="auto",vmin=0,vmax=1)
    ax.set_xticks(np.arange(len(years)),[str(y) for y in years])
    ax.set_yticks(np.arange(len(countries)),countries)
    ax.set_xlabel("Forecast year")
    ax.set_title("Share of delayed scrap response already determined by historical TSU")
    cbar=fig.colorbar(im,ax=ax)
    cbar.set_label("Historical TSU coverage")
    fig.tight_layout()
    fig.savefig(build/"33_historical_TSU_coverage.png",dpi=240,bbox_inches="tight")
    plt.close(fig)


def _plot_global_future_balance_v60(build:Path,future:pd.DataFrame)->None:
    if future.empty:
        return
    g=future.groupby("year",as_index=False).agg(
        scrap_generation_forecast_kt=("scrap_generation_forecast_kt","sum"),
        scrap_use_requirement_forecast_kt=("scrap_use_requirement_forecast_kt","sum"),
        domestic_scrap_gap_forecast_kt=("domestic_scrap_gap_forecast_kt","sum"),
    )
    fig,ax=plt.subplots(figsize=(9,5.4))
    ax.plot(g["year"],g["scrap_generation_forecast_kt"]/1000,marker="o",label="Domestic scrap generation")
    if g["scrap_use_requirement_forecast_kt"].notna().any():
        ax.plot(g["year"],g["scrap_use_requirement_forecast_kt"]/1000,marker="o",label="Scrap use requirement")
    ax.set_xlabel("Year");ax.set_ylabel("Mt")
    ax.set_title("Projected scrap generation and use requirement")
    ax.grid(alpha=.18);ax.legend()
    fig.tight_layout()
    fig.savefig(build/"34_global_future_scrap_balance.png",dpi=240,bbox_inches="tight")
    plt.close(fig)

    if g["domestic_scrap_gap_forecast_kt"].notna().any():
        fig,ax=plt.subplots(figsize=(9,4.8))
        ax.bar(g["year"],g["domestic_scrap_gap_forecast_kt"]/1000)
        ax.axhline(0,linewidth=1)
        ax.set_xlabel("Year");ax.set_ylabel("Net requirement gap (Mt)")
        ax.set_title("Projected aggregate domestic scrap gap")
        ax.grid(axis="y",alpha=.18)
        fig.tight_layout()
        fig.savefig(build/"35_global_future_scrap_gap.png",dpi=240,bbox_inches="tight")
        plt.close(fig)


def _country_report_pages_v60(
    country:str,
    master:pd.DataFrame,
    summary:pd.DataFrame,
    validation:dict[str,Any],
    conditional:pd.DataFrame,
    e2e:pd.DataFrame,
    full_fit:pd.DataFrame,
    full_components:pd.DataFrame,
    full_curves:pd.DataFrame,
    model_map:dict[str,Any],
    future:pd.DataFrame,
)->list[plt.Figure]:
    s=summary[summary["country"].astype(str)==country]
    if s.empty or country not in model_map:
        return []
    s=s.iloc[0]
    m=master[master["country"].astype(str)==country].sort_values("year")
    f=future[future["country"].astype(str)==country].sort_values("year")
    cond=conditional[conditional["country"].astype(str)==country].sort_values("year")
    ee=e2e[e2e["country"].astype(str)==country].sort_values("year")
    fitmap=model_map[country]["historical_fit"]

    # Page 1: exactly aligned annual raw drivers + scrap prediction.
    fig=plt.figure(figsize=(12.2,9.2))
    gs=fig.add_gridspec(4,1,height_ratios=[1.0,1.0,1.35,.85],hspace=.12)
    ax1=fig.add_subplot(gs[0,0])
    ax2=fig.add_subplot(gs[1,0],sharex=ax1)
    ax3=fig.add_subplot(gs[2,0],sharex=ax1)
    ax4=fig.add_subplot(gs[3,0],sharex=ax1)

    hist=m[m["year"]<=LATEST_YEARBOOK_YEAR_ALLOWED]
    if "eaf_capacity" in m:
        ax1.plot(m["year"],pd.to_numeric(m["eaf_capacity"],errors="coerce")/1000,linewidth=1.1,label="EAF capacity")
    if "bof_capacity" in m:
        ax1.plot(m["year"],pd.to_numeric(m["bof_capacity"],errors="coerce")/1000,linewidth=1.1,label="BOF capacity")
    ax1.plot(hist["year"],pd.to_numeric(hist["Q"],errors="coerce")/1000,linewidth=2.0,label="Observed steel production")
    if len(f):
        ax1.plot(f["year"],f["Q_forecast_kt"]/1000,linewidth=2.0,linestyle="--",label="Forecast steel production")
    ax1.set_ylabel("Mt")
    ax1.set_title("Capacity and crude-steel production")
    ax1.grid(alpha=.15);_legend_if_any_v50(ax1,ncol=4,fontsize=7)
    plt.setp(ax1.get_xticklabels(),visible=False)

    ax2.plot(hist["year"],pd.to_numeric(hist["Q"],errors="coerce")/1000,linewidth=1.8,label="Steel production Q")
    ax2.plot(hist["year"],pd.to_numeric(hist["TSU"],errors="coerce")/1000,linewidth=1.8,label="TSU")
    if len(f):
        ax2.plot(f["year"],f["Q_forecast_kt"]/1000,linestyle="--",linewidth=1.7,label="Forecast Q")
        ax2.plot(f["year"],f["TSU_forecast_kt"]/1000,linestyle="--",linewidth=1.7,label="Forecast TSU")
    ax2.set_ylabel("Mt")
    ax2.set_title("Raw model drivers")
    ax2.grid(alpha=.15);_legend_if_any_v50(ax2,ncol=4,fontsize=7)
    plt.setp(ax2.get_xticklabels(),visible=False)

    ax3.plot(hist["year"],pd.to_numeric(hist["G"],errors="coerce")/1000,linewidth=2.2,label="Observed scrap generation")
    fy=sorted(fitmap)
    if fy:
        ax3.plot(fy,[fitmap[y]/1000 for y in fy],linewidth=1.25,label="Full-history fitted model")
    if len(cond):
        ax3.plot(cond["year"],cond["conditional_G_forecast_kt"]/1000,marker="o",linewidth=1.3,label="2020-24 conditional OOS")
    if len(ee):
        ax3.plot(ee["year"],ee["end_to_end_G_forecast_kt"]/1000,marker="o",linewidth=1.3,label="2020-24 end-to-end OOS")
    if len(f):
        ax3.plot(f["year"],f["scrap_generation_forecast_kt"]/1000,linewidth=2.2,linestyle="--",label="Future scrap forecast")
        if f["scrap_generation_low_TSU_kt"].notna().any():
            ax3.fill_between(
                f["year"],
                f["scrap_generation_low_TSU_kt"]/1000,
                f["scrap_generation_high_TSU_kt"]/1000,
                alpha=.12,label="TSU sensitivity band"
            )
    ax3.axvspan(2019.5,2024.5,alpha=.05)
    ax3.set_ylabel("Mt")
    ax3.set_title("Domestic scrap generation: fit, validation, and forecast")
    ax3.grid(alpha=.15);_legend_if_any_v50(ax3,ncol=3,fontsize=7)
    plt.setp(ax3.get_xticklabels(),visible=False)

    if "scrap_use_actual" in hist.columns:
        ax4.plot(hist["year"],pd.to_numeric(hist["scrap_use_actual"],errors="coerce")/1000,linewidth=1.5,label="Observed scrap use")
    if len(f) and f["scrap_use_requirement_forecast_kt"].notna().any():
        ax4.plot(f["year"],f["scrap_use_requirement_forecast_kt"]/1000,linestyle="--",linewidth=1.7,label="Forecast scrap use requirement")
        ax4.plot(f["year"],f["domestic_scrap_gap_forecast_kt"]/1000,linewidth=1.5,label="Forecast gap")
        ax4.axhline(0,linewidth=.8)
    ax4.set_ylabel("Mt");ax4.set_xlabel("Year")
    ax4.set_title("Scrap use requirement and national gap")
    ax4.grid(alpha=.15);_legend_if_any_v50(ax4,ncol=3,fontsize=7)

    fig.suptitle(
        f"{country} | conditional OOS={100*numeric(s.conditional_scrap_OOS_wape):.1f}% | "
        f"end-to-end OOS={100*numeric(s.end_to_end_scrap_OOS_wape):.1f}% | "
        f"effective K={int(s.selected_effective_K)}",
        fontsize=13
    )
    fig.subplots_adjust(left=.08,right=.98,bottom=.08,top=.93)

    # Page 2: kernel + forecastability + concise diagnostics.
    fig2=plt.figure(figsize=(12.2,8.7))
    gs2=fig2.add_gridspec(2,2,hspace=.28,wspace=.22)
    kax=fig2.add_subplot(gs2[0,0])
    cax=fig2.add_subplot(gs2[0,1])
    gax=fig2.add_subplot(gs2[1,0])
    tax=fig2.add_subplot(gs2[1,1])

    cg=full_components[full_components["country"].astype(str)==country].sort_values("effective_mode")
    total=np.zeros(N_LAGS,float)
    for _,r in cg.iterrows():
        # The final report uses actual discrete components from the final model map.
        j=int(r["effective_mode"])-1
        if j < len(model_map[country]["beta"]):
            comp=model_map[country]["beta"][j]*model_map[country]["kernels"][j]
            total+=comp
            kax.plot(
                LAGS,comp,linewidth=1.5,
                label=f"M{j+1}: beta={numeric(r['beta']):.2f}, centroid={numeric(r['discrete_centroid_years']):.1f} y"
            )
    if total.sum()>0:
        kax.plot(LAGS,total,linewidth=2.4,label="Combined h(lag)")
    else:
        kax.text(.5,.5,"No material delayed mode",transform=kax.transAxes,ha="center",va="center")
    kax.set_xlabel("Lag / age (years, including same-year lag 0)");kax.set_ylabel("Response weight")
    kax.set_title("Final effective release-age response")
    kax.grid(alpha=.15);_legend_if_any_v50(kax,fontsize=7)

    if len(f):
        cax.plot(f["year"],100*f["historical_TSU_coverage_of_delayed_response"],marker="o")
        cax.set_ylim(0,105)
    cax.set_xlabel("Forecast year");cax.set_ylabel("Historical TSU coverage (%)")
    cax.set_title("How much delayed scrap is already determined?")
    cax.grid(alpha=.15)

    if len(f) and f["domestic_scrap_gap_forecast_kt"].notna().any():
        gax.bar(f["year"],f["domestic_scrap_gap_forecast_kt"]/1000)
        gax.axhline(0,linewidth=.8)
        gax.set_ylabel("Gap (Mt)")
    else:
        gax.text(.5,.5,"Future gap unavailable",transform=gax.transAxes,ha="center",va="center")
    gax.set_xlabel("Year");gax.set_title("Projected national scrap gap");gax.grid(axis="y",alpha=.15)

    tax.axis("off")
    lines=[
        f"Validated effective K: {int(s.selected_effective_K)}",
        f"Primary scrap CV WAPE: {100*numeric(s.selected_pruned_primary_CV_wape):.2f}%",
        f"Conditional 2020-24 scrap WAPE: {100*numeric(s.conditional_scrap_OOS_wape):.2f}%",
        f"End-to-end 2020-24 scrap WAPE: {100*numeric(s.end_to_end_scrap_OOS_wape):.2f}%",
        f"Capacity-driven Q WAPE: {100*numeric(s.capacity_production_OOS_wape):.2f}%",
        f"Selected TSU model: {s.selected_tsu_method}",
        f"Selected TSU WAPE: {100*numeric(s.selected_TSU_OOS_wape):.2f}%",
        "",
        "Validation meaning:",
        "Conditional = realized Q + realized/reconstructed TSU.",
        "End-to-end = capacity-driven Q + forecast TSU.",
        "",
        "Future production:",
        "target-year EAF/BOF capacity x recent utilization.",
        "Future TSU:",
        "country-selected ratio or persistence rule.",
    ]
    tax.text(.01,.99,"\n".join(lines),va="top",ha="left",family="monospace",fontsize=9)
    tax.set_title("Model and validation summary")
    fig2.suptitle(f"{country}: kernel interpretation and forecastability",fontsize=13)
    fig2.tight_layout(rect=(0,0,1,.96))
    return [fig,fig2]


def _write_country_pdf_v60(
    path:Path,
    countries:list[str],
    master:pd.DataFrame,
    summary:pd.DataFrame,
    validation:dict[str,Any],
    conditional:pd.DataFrame,
    e2e:pd.DataFrame,
    full_fit:pd.DataFrame,
    full_components:pd.DataFrame,
    full_curves:pd.DataFrame,
    model_map:dict[str,Any],
    future:pd.DataFrame,
)->None:
    with PdfPages(path) as pdf:
        for country in countries:
            figs=_country_report_pages_v60(
                country,master,summary,validation,conditional,e2e,
                full_fit,full_components,full_curves,model_map,future
            )
            for fig in figs:
                pdf.savefig(fig,bbox_inches="tight")
                plt.close(fig)


def _self_test_v60()->None:
    # Production forecast basic identity.
    toy=pd.DataFrame({
        "country":["A"]*8,
        "year":list(range(2015,2023)),
        "Q":[100,105,110,115,120,125,130,135],
        "TSU":[95,100,105,110,115,120,125,130],
        "G":[40]*8,
        "eaf_capacity":[80,80,85,85,90,90,100,110],
        "bof_capacity":[60]*8,
        "eaf_production_actual":[60,62,64,66,68,70,75,80],
        "bof_production_actual":[45]*8,
        "route_other_production_actual":[0]*8,
    })
    qf=_forecast_production_path_v60(toy,"A",2020,[2021,2022],5,"capacity_recent_utilization")
    assert len(qf)==2 and np.isfinite(qf["Q_forecast_kt"]).all()
    tf=_forecast_tsu_path_v60(toy,"A",2020,qf,5,"tsu_q_ratio")
    assert len(tf)==2 and np.isfinite(tf["TSU_forecast_kt"]).all()

    # Historical coverage: a response entirely at lag 10 must be fully known
    # for a 5-year-ahead forecast.
    h=np.zeros(N_LAGS);h[9]=0.4
    threshold=5
    cov=float(np.sum(h[max(0,threshold-1):])/h.sum())
    assert abs(cov-1.0)<1e-12


def parse_args_v60()->argparse.Namespace:
    p=argparse.ArgumentParser(
        description="Integrated capacity -> production -> TSU -> scrap -> gap pipeline"
    )
    p.add_argument("--input-pickle",help="scrap_stock_core.pkl; defaults to stable core")
    p.add_argument("--capacity-panel",help="01_country_panel_used.csv with historical/future EAF/BOF capacity")
    p.add_argument("--output-dir")
    p.add_argument("--workers",type=int,default=max(1,min(6,(os.cpu_count() or 2)//2)))
    p.add_argument("--recent-window",type=int,default=DEFAULT_RECENT_WINDOW)
    p.add_argument("--forecast-end",type=int)
    p.add_argument("--tsu-sensitivity",type=float,default=TSU_SENSITIVITY_DEFAULT)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--no-fit-cache",action="store_true")
    p.add_argument("--rebuild-fits",action="store_true")
    p.add_argument("--exclude-tsu-identity-fail",action="store_true")
    return p.parse_args()


def main()->int:
    global FIT_YEAR_MAX, FINAL_TEST_END, OUTPUT_DIR

    args=parse_args_v60()
    _self_test_v40();_self_test_v47();_self_test_v48();_self_test_v50();_self_test_v51();_self_test_v512_runtimefix();_self_test_v60()

    input_pickle=Path(args.input_pickle).expanduser().resolve() if args.input_pickle else resolve_input_pickle()
    if not input_pickle.is_file():
        raise FileNotFoundError(input_pickle)
    capacity_path=_resolve_capacity_panel_v60(args.capacity_panel)

    core,upstream_meta,qcol,gcol,tsucol,asucol=load_panel(input_pickle)
    cap=_read_capacity_panel_v60(capacity_path)
    hist_end=_infer_history_end_v60(core)
    FIT_YEAR_MAX=max(hist_end,VALIDATION_FINAL_END)
    FINAL_TEST_END=VALIDATION_FINAL_END

    if hist_end < LATEST_YEARBOOK_YEAR_ALLOWED:
        print(
            f"[NOTE] Latest common Q/TSU/G year is {hist_end}; "
            f"the code supports 2025 automatically when the core contains it."
        )

    max_capacity_year=int(cap["year"].max())
    if max_capacity_year<=hist_end:
        raise RuntimeError(
            f"Capacity panel has no future year after {hist_end}. "
            "A future EAF/BOF capacity path is required."
        )
    forecast_end=int(args.forecast_end) if args.forecast_end else min(max_capacity_year,2035)
    if forecast_end<=hist_end:
        raise RuntimeError(f"forecast_end={forecast_end} must be after hist_end={hist_end}")

    if args.output_dir:
        OUTPUT_DIR=Path(args.output_dir).expanduser().resolve()
    else:
        OUTPUT_DIR=PIPELINE_OUTPUT_DIR

    use_cache=not args.no_fit_cache
    if use_cache:
        FIT_CACHE_DIR.mkdir(parents=True,exist_ok=True)

    master=_build_master_panel_v60(core,cap)
    input_sha=sha256_file(input_pickle)

    print(f"[PATH] core       = {input_pickle}")
    print(f"[PATH] capacity   = {capacity_path}")
    print(f"[PATH] output     = {OUTPUT_DIR}")
    print(f"[YEARBOOK] final historical refit through {hist_end}")
    print(f"[VALIDATION] conditional + end-to-end final OOS = 2020-2024")
    print(f"[FORECAST] {hist_end+1}-{forecast_end}")
    print(f"[PRODUCTION] future route capacity x recent utilization")
    print(f"[TSU] ratio vs persistence selected only on pre-2020 primary folds")
    print(f"[SCRAP] K selected on 2010-19 CV; 2020-24 never used for K selection")

    build=create_local_build_dir("steel_scrap_forward_v60_")
    try:
        # 1. Scrap structure validation.
        validation=_fit_scrap_validation_v60(
            core,input_sha,args.workers,bool(args.quick),use_cache,bool(args.rebuild_fits),
            bool(args.exclude_tsu_identity_fail),
        )
        countries=validation["selection"]["country"].astype(str).tolist()

        # 2. Upstream forecast validation.
        prod_bt,prod_scores,tsu_bt,tsu_scores=_build_upstream_backtests_v60(
            master,countries,max(3,int(args.recent_window))
        )
        tsu_methods=_select_tsu_methods_v60(tsu_bt,countries)

        # 3. Conditional vs capacity-driven end-to-end OOS.
        q_oos,t_oos=_selected_upstream_final_paths_v60(
            master,countries,tsu_methods,max(3,int(args.recent_window))
        )
        conditional=_selected_conditional_oos_v60(validation)
        e2e=_build_end_to_end_scrap_oos_v60(master,validation,q_oos,t_oos)

        # 4. Final full-history refit after all validation is frozen.
        full_fit,full_components,full_curves,model_map=_fit_full_history_selected_models_v60(
            validation,hist_end,bool(args.quick),bool(args.exclude_tsu_identity_fail)
        )

        # 5. Operational future forecast.
        future_upstream=_forecast_future_upstream_v60(
            master,list(model_map),hist_end,forecast_end,tsu_methods,
            max(3,int(args.recent_window))
        )
        future_scrap=_forecast_scrap_from_models_v60(
            model_map,future_upstream,hist_end,float(args.tsu_sensitivity)
        )
        demand_model=_fit_scrap_demand_intensity_v60(
            master,hist_end,max(3,int(args.recent_window))
        )
        future=_add_future_scrap_gap_v60(future_scrap,demand_model)

        # 6. Compact paper-facing summary.
        summary=_country_validation_summary_v60(
            master,validation,conditional,e2e,tsu_methods,prod_bt,tsu_bt
        )
        summary=summary.merge(
            full_fit[["country","final_refit_effective_K","alpha_production","beta_sum","full_history_fit_wape"]],
            on="country",how="left"
        )

        # Raw panel kept because the report intentionally shows raw annual drivers.
        master.to_csv(build/"01_country_year_raw_drivers.csv",index=False)
        validation["selection"].to_csv(build/"02_scrap_model_selection.csv",index=False)
        validation["cv"].to_csv(build/"03_scrap_primary_CV_by_K.csv",index=False)
        prod_bt.to_csv(build/"04_production_backtest_predictions.csv",index=False)
        prod_scores.to_csv(build/"05_production_backtest_scores.csv",index=False)
        tsu_bt.to_csv(build/"06_TSU_backtest_predictions.csv",index=False)
        tsu_scores.to_csv(build/"07_TSU_backtest_scores.csv",index=False)
        tsu_methods.to_csv(build/"08_TSU_method_selection.csv",index=False)
        conditional.to_csv(build/"09_conditional_scrap_OOS_2020_2024.csv",index=False)
        e2e.to_csv(build/"10_end_to_end_scrap_OOS_2020_2024.csv",index=False)
        full_fit.to_csv(build/"11_final_full_history_scrap_refit.csv",index=False)
        full_components.to_csv(build/"12_final_kernel_components.csv",index=False)
        full_curves.to_csv(build/"13_final_effective_release_curves.csv",index=False)
        future_upstream.to_csv(build/"14_future_production_and_TSU.csv",index=False)
        future.to_csv(build/"15_future_scrap_generation_and_gap.csv",index=False)
        summary.to_csv(build/"16_country_paper_summary.csv",index=False)

        demand_meta={
            "available":bool(demand_model.get("available",False)),
            "coefficients":demand_model.get("coefficients",{}),
            "definition":"scrap use requirement approximated from EAF/BOF route production, plus casting when available; country recent-level scale",
        }
        (build/"17_scrap_demand_model.json").write_text(
            json.dumps(demand_meta,indent=2,ensure_ascii=False),encoding="utf-8"
        )

        # Global publication figures.
        _plot_global_validation_v60(build,prod_bt,tsu_bt,tsu_methods,conditional,e2e)
        _plot_country_oos_rank_v60(build,summary)
        _plot_historical_tsu_coverage_v60(build,future,summary)
        _plot_global_future_balance_v60(build,future)

        # Country PDF ordered by latest scrap-production scale.
        order=summary["country"].astype(str).tolist()
        _write_country_pdf_v60(
            build/"30_all_country_integrated_forecast_report.pdf",
            order,master,summary,validation,conditional,e2e,
            full_fit,full_components,full_curves,model_map,future
        )

        metadata={
            "code_version":PIPELINE_CODE_VERSION,
            "input_pickle":str(input_pickle),
            "input_sha256":input_sha,
            "capacity_panel":str(capacity_path),
            "upstream_schema_version":upstream_meta.get("schema_version",""),
            "historical_refit_end":hist_end,
            "validation_final_OOS":[VALIDATION_FINAL_START,VALIDATION_FINAL_END],
            "future_forecast":[hist_end+1,forecast_end],
            "max_lag":MAX_LAG,
            "tsu_sensitivity_fraction":float(args.tsu_sensitivity),
            "production_forecast":"future EAF/BOF capacity x recent country utilization; persistence benchmark only",
            "tsu_forecast":"country chooses TSU/Q ratio or TSU persistence using 2010-19 primary backtests",
            "conditional_scrap_validation":"realized Q + realized/reconstructed TSU",
            "end_to_end_scrap_validation":"capacity-driven Q + selected TSU forecast",
            "capacity_backtest_note":"target-year historical capacity is treated as an exogenous capacity path; this validates production conditional on capacity, not historical announcement-vintage accuracy",
        }
        (build/"00_run_metadata.json").write_text(
            json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8"
        )

        pooled={
            "production_capacity_final_OOS_wape":_pooled_metric_v60(
                prod_bt[(prod_bt["fold_role"]=="final")&(prod_bt["model"]=="capacity_recent_utilization")],
                "actual_Q_kt","predicted_Q_kt"
            ),
            "conditional_scrap_final_OOS_wape":_pooled_metric_v60(
                conditional,"actual_G_kt","conditional_G_forecast_kt"
            ),
            "end_to_end_scrap_final_OOS_wape":_pooled_metric_v60(
                e2e,"actual_G_kt","end_to_end_G_forecast_kt"
            ),
        }
        tfin=tsu_bt[tsu_bt["fold_role"]=="final"].merge(
            tsu_methods[["country","selected_tsu_method"]],on="country",how="inner"
        )
        tfin=tfin[tfin["model"]==tfin["selected_tsu_method"]]
        pooled["selected_TSU_final_OOS_wape"]=_pooled_metric_v60(
            tfin,"actual_TSU_kt","predicted_TSU_kt"
        )
        (build/"18_pooled_validation_metrics.json").write_text(
            json.dumps(pooled,indent=2),encoding="utf-8"
        )

        readme=f"""# Integrated steel-scrap forward pipeline V60

## What this code does

1. Fits and selects the country-specific scrap release model with chronological
   2010-14 and 2015-19 cross-validation.
2. Preserves 2020-24 as the final scrap-generation OOS test.
3. Separately backtests future steel production from EAF/BOF capacity and recent
   utilization.
4. Backtests two deliberately simple TSU rules:
   recent TSU/Q ratio and recent TSU persistence.
5. Compares:
   - conditional scrap prediction using realized Q and TSU;
   - end-to-end scrap prediction using capacity-driven Q and forecast TSU.
6. Only after validation, re-fits the validated effective scrap complexity using
   all available historical data through {hist_end}.
7. Forecasts {hist_end+1}-{forecast_end} production, TSU, scrap generation,
   historical-TSU coverage, and national scrap gap.

## Important validation distinction

The production backtest is conditional on the target-year capacity path. It asks
whether capacity plus past utilization predicts production. It does not pretend
that historical target-year capacity was known from an announcement vintage.

The 2020-24 conditional scrap test isolates the scrap-release equation.
The end-to-end test adds production and TSU forecast error.

## Main paper-facing outputs

- `16_country_paper_summary.csv`
- `18_pooled_validation_metrics.json`
- `30_all_country_integrated_forecast_report.pdf`
- `31_validation_ladder.png`
- `32_top_scrap_producers_validation.png`
- `33_historical_TSU_coverage.png`
- `34_global_future_scrap_balance.png`
- `35_global_future_scrap_gap.png`

Each country PDF page places annual capacity/production, Q+TSU raw drivers,
scrap fit/validation/forecast, and the scrap-gap trajectory on the same year axis.

## Scope

This file intentionally stops at national scrap gaps. Bilateral BACI trade
reallocation and copper-quality propagation are the next network layer and are
not mixed into this upstream validation code.
"""
        (build/"README.md").write_text(readme,encoding="utf-8")

        create_result_zip(build,PIPELINE_RESULT_ZIP)
        published=publish_all_files(
            build,OUTPUT_DIR,
            {"schema_version":PIPELINE_CODE_VERSION,"country_count":len(summary)}
        )

        print("\n========== POOLED VALIDATION ==========")
        for k,v in pooled.items():
            print(f"{k}: {100*v:.2f}%" if math.isfinite(v) else f"{k}: NA")
        print("\n========== TOP COUNTRIES ==========")
        cols=[
            "country","selected_effective_K",
            "capacity_production_OOS_wape","selected_TSU_OOS_wape",
            "conditional_scrap_OOS_wape","end_to_end_scrap_OOS_wape",
            "selected_tsu_method",
        ]
        print(summary.head(15)[cols].to_string(index=False))
        print(f"\n[DONE] {published}")
        print(f"[ZIP] {published/PIPELINE_RESULT_ZIP}")
        return 0

    except Exception:
        print(f"[FAIL] build retained: {build}")
        raise



# =============================================================================
# V62 GENERALIZED UPSTREAM SELECTION + 2025-2035 FORECAST
# =============================================================================
# This block intentionally overrides only the forward-pipeline layer.  The
# validated country-specific scrap-release fitting engine above is unchanged.

PIPELINE_CODE_VERSION = "steel-scrap-forward-pipeline-v157-tsu-B-unbounded-route-consistent-direct-validation-anchored-projection-GEM2026-full-capacity"
PIPELINE_RESULT_ZIP = "steel_scrap_forward_pipeline_v157_tsu_B_unbounded_route_consistent_results.zip"
PIPELINE_OUTPUT_DIR = (
    SCRIPT_DIR.parent / "save2" / "steel" / "steel_scrap_forward_pipeline_v157_tsu_B_unbounded_route_consistent_results"
).resolve()

DEFAULT_FORECAST_END_V62 = 2035
PROD_METHOD_TIE_TOL_V62 = 0.005          # 0.5 percentage point WAPE
PROD_RECENT_GUARD_TOL_V62 = 0.005        # dynamic model cannot lose badly on 2015-19
TSU_METHOD_TIE_TOL_V62 = 0.005
TSU_RECENT_GUARD_TOL_V62 = 0.005
PRIMARY_OLD_WEIGHT_V62 = 0.35
PRIMARY_RECENT_WEIGHT_V62 = 0.65
TSU_RATIO_CV_MAX_V62 = 0.22
TSU_RATIO_DRIFT_MAX_V62 = 0.25
TSU_Q_CORR_MIN_V62 = 0.20
TSU_TREND_DAMP_V62 = 0.80
CAPACITY_AUDIT_YEARS_V62 = 20

PRODUCTION_METHODS_V62 = (
    "production_persistence",
    "capacity_delta_anchored",
    "capacity_level_utilization",
    "route_quality_hybrid",
)
TSU_METHODS_V62 = (
    "tsu_last",
    "tsu_anchored_q_response",
    "tsu_q_ratio",
)

# V63 operational policy: one common upstream model for every country.
# Alternative methods are retained only as diagnostic benchmarks.
FIXED_PRODUCTION_METHOD_V63 = "capacity_delta_anchored"
FIXED_TSU_METHOD_V63 = "tsu_anchored_q_response"


PROD_SIMPLICITY_V62 = {
    "production_persistence": 0,
    "capacity_delta_anchored": 1,
    "capacity_level_utilization": 2,
    "route_quality_hybrid": 3,
}
TSU_SIMPLICITY_V62 = {
    "tsu_last": 0,
    "tsu_anchored_q_response": 1,
    "tsu_damped_trend": 2,
    "tsu_q_ratio": 3,
}


def _safe_latest_value_v62(g: pd.DataFrame, origin: int, col: str) -> tuple[float, int | None]:
    if col not in g.columns:
        return math.nan, None
    z = g.loc[g["year"] <= int(origin), ["year", col]].copy()
    z[col] = pd.to_numeric(z[col], errors="coerce")
    z = z[np.isfinite(z[col])].sort_values("year")
    if z.empty:
        return math.nan, None
    r = z.iloc[-1]
    return float(r[col]), int(r["year"])


def _capacity_value_source_v62(g: pd.DataFrame, year: int, col: str) -> tuple[float, int | None, bool]:
    if col not in g.columns:
        return math.nan, None, False
    z = g.loc[g["year"] <= int(year), ["year", col]].copy()
    z[col] = pd.to_numeric(z[col], errors="coerce")
    z = z[np.isfinite(z[col])].sort_values("year")
    if z.empty:
        return math.nan, None, False
    r = z.iloc[-1]
    sy = int(r["year"])
    return float(r[col]), sy, bool(sy < int(year))


def _route_capacity_quality_v62(
    master: pd.DataFrame,
    country: str,
    origin: int,
    route: str,
    audit_years: int = CAPACITY_AUDIT_YEARS_V62,
) -> dict[str, Any]:
    g = master[
        (master["country"].astype(str) == str(country))
        & (master["year"] <= int(origin))
        & (master["year"] >= int(origin) - int(audit_years) + 1)
    ].copy()
    pcol = f"{route}_production_actual"
    ccol = f"{route}_capacity"
    if pcol not in g.columns or ccol not in g.columns:
        return {
            "quality": "missing", "n_positive_production": 0,
            "n_capacity_missing_with_production": 0,
            "n_production_above_1p05_capacity": 0,
            "issue_share": 1.0, "median_utilization": math.nan,
            "level_allowed": False,
        }
    p = pd.to_numeric(g[pcol], errors="coerce")
    c = pd.to_numeric(g[ccol], errors="coerce")
    pos = np.isfinite(p) & (p > 1e-9)
    npos = int(pos.sum())
    missing = pos & (~np.isfinite(c) | (c <= 1e-9))
    above = pos & np.isfinite(c) & (c > 1e-9) & (p > 1.05 * c)
    issue = int((missing | above).sum())
    share = issue / npos if npos else 1.0
    util = (p / c.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    util = util[pos & np.isfinite(util)]
    medu = float(util.median()) if len(util) else math.nan
    if npos >= 8 and share <= 0.10:
        quality = "good"
    elif npos >= 5 and share <= 0.35:
        quality = "partial"
    elif npos == 0:
        quality = "inactive_or_missing"
    else:
        quality = "poor"
    return {
        "quality": quality,
        "n_positive_production": npos,
        "n_capacity_missing_with_production": int(missing.sum()),
        "n_production_above_1p05_capacity": int(above.sum()),
        "issue_share": float(share),
        "median_utilization": medu,
        "level_allowed": quality in {"good", "partial", "inactive_or_missing"},
    }


def _capacity_quality_audit_v62(
    master: pd.DataFrame,
    countries: list[str],
    origin: int,
) -> pd.DataFrame:
    rows = []
    for c in countries:
        e = _route_capacity_quality_v62(master, c, origin, "eaf")
        b = _route_capacity_quality_v62(master, c, origin, "bof")
        if e["quality"] == "poor" or b["quality"] == "poor":
            overall = "poor_absolute_level"
        elif e["quality"] == "good" and b["quality"] == "good":
            overall = "good_absolute_level"
        else:
            overall = "partial_absolute_level"
        rows.append({
            "country": c,
            "audit_start_year": int(origin) - CAPACITY_AUDIT_YEARS_V62 + 1,
            "audit_end_year": int(origin),
            "eaf_positive_production_years": e["n_positive_production"],
            "eaf_capacity_zero_or_missing_years_with_production": e["n_capacity_missing_with_production"],
            "eaf_production_above_1p05_capacity_years": e["n_production_above_1p05_capacity"],
            "eaf_absolute_capacity_issue_share": e["issue_share"],
            "eaf_quality": e["quality"],
            "bof_positive_production_years": b["n_positive_production"],
            "bof_capacity_zero_or_missing_years_with_production": b["n_capacity_missing_with_production"],
            "bof_production_above_1p05_capacity_years": b["n_production_above_1p05_capacity"],
            "bof_absolute_capacity_issue_share": b["issue_share"],
            "bof_quality": b["quality"],
            "absolute_capacity_quality": overall,
            "level_candidate_allowed": bool(e["level_allowed"] and b["level_allowed"]),
            "hybrid_treatment": f"EAF:{'level' if e['quality']=='good' else 'anchored'}|BOF:{'level' if b['quality']=='good' else 'anchored'}",
        })
    return pd.DataFrame(rows)


def _resolve_capacity_panel_v62(explicit: str | None) -> Path:
    """Prefer the usable capacity panel with the furthest future horizon.

    V60/V61 returned the first matching file, which can silently select an old
    2030 panel when a newer 2035 panel exists elsewhere.  V62 inspects all
    candidates and chooses the one with the largest max year, then the largest
    number of country-years in 2025-2035.
    """
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Capacity panel not found: {p}")
        return p

    roots = [Path.cwd().resolve(), SCRIPT_DIR.resolve(), SCRIPT_DIR.parent.resolve()]
    candidates: list[Path] = []
    for root in roots:
        for rel in CAPACITY_PANEL_CANDIDATES_V60:
            p = (root / rel).resolve()
            if p.is_file():
                candidates.append(p)
    for root in [(SCRIPT_DIR.parent / "save2" / "steel").resolve(), SCRIPT_DIR.parent.resolve()]:
        if root.exists():
            candidates.extend([p.resolve() for p in root.glob("**/01_country_panel_used.csv") if p.is_file()])
    uniq = []
    seen = set()
    for p in candidates:
        s = str(p)
        if s not in seen:
            seen.add(s); uniq.append(p)
    if not uniq:
        raise FileNotFoundError("Could not find 01_country_panel_used.csv. Pass --capacity-panel PATH.")

    scored = []
    for p in uniq:
        try:
            d = _read_capacity_panel_v60(p)
            maxy = int(d["year"].max())
            future = d[d["year"].between(2025, DEFAULT_FORECAST_END_V62)]
            coverage = int(future[["country", "year"]].drop_duplicates().shape[0])
            n35 = int((d["year"] >= DEFAULT_FORECAST_END_V62).sum())
            scored.append((maxy, n35, coverage, p.stat().st_mtime, p))
        except Exception as exc:
            print(f"[CAPACITY CANDIDATE SKIP] {p}: {exc}")
    if not scored:
        raise RuntimeError("Capacity panel candidates were found but none could be read.")
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    print("[CAPACITY CANDIDATES]")
    for maxy, n35, cov, _, p in scored[:8]:
        print(f"  max_year={maxy}, rows_2025_2035={cov:5d}, rows_ge2035={n35:4d} :: {p}")
    return scored[0][-1]


def _recent_route_utilization_v62(
    master: pd.DataFrame,
    country: str,
    origin: int,
    route: str,
    window: int,
) -> tuple[float, str]:
    g = master[master["country"].astype(str) == str(country)].copy()
    prod = f"{route}_production_actual"; cap = f"{route}_capacity"
    z = g[g["year"].between(origin-window+1, origin)]
    u = ratio_of_sums(
        z.get(prod), z.get(cap), lower=0.0, upper=MAX_UTILIZATION
    )
    if math.isfinite(u):
        return float(u), "country_recent_ratio_of_sums"
    gu = _global_recent_utilization_v60(master, origin, route, window)
    if math.isfinite(gu):
        return float(np.clip(gu, 0, MAX_UTILIZATION)), "global_recent_fallback"
    return 0.0, "zero_fallback"


def _forecast_production_path_v62(
    master: pd.DataFrame,
    country: str,
    origin: int,
    target_years: list[int],
    window: int,
    method: str,
) -> pd.DataFrame:
    g = master[master["country"].astype(str) == str(country)].sort_values("year")
    if g.empty:
        return pd.DataFrame()
    q0, q0_year = _safe_latest_value_v62(g, origin, "Q")
    if not math.isfinite(q0):
        return pd.DataFrame()

    route = {}
    for r in ("eaf", "bof"):
        u, usrc = _recent_route_utilization_v62(master, country, origin, r, window)
        p0, p0y = _safe_latest_value_v62(g, origin, f"{r}_production_actual")
        c0, c0y, _ = _capacity_value_source_v62(g, origin, f"{r}_capacity")
        qual = _route_capacity_quality_v62(master, country, origin, r)
        route[r] = {"u":u, "u_source":usrc, "p0":p0, "p0_year":p0y, "c0":c0, "c0_year":c0y, **qual}

    other = _recent_values_v60(g, origin, "route_other_production_actual", window)
    other_level = float(other.median()) if len(other) else 0.0
    # V155: reconcile only the operational anchor; leave raw inputs and diagnostics unchanged.
    raw_anchor = {r: max(float(route[r]["p0"]),0.0) if math.isfinite(route[r]["p0"]) else 0.0 for r in ("eaf","bof")}
    route_sum = sum(raw_anchor.values())
    anchor_scale = min(1.0,max(q0,0.0)/route_sum) if route_sum>0 else 1.0
    anchor = {r:raw_anchor[r]*anchor_scale for r in raw_anchor}
    other_anchor = max(q0-sum(anchor.values()),0.0)
    # Material-route gate: an inactive route should not invalidate a level model.
    material = {}
    for r in ("eaf", "bof"):
        p0 = route[r]["p0"]
        material[r] = bool(math.isfinite(p0) and p0 > 0.05 * max(q0, 1.0))
    full_level_allowed = all((not material[r]) or route[r]["level_allowed"] for r in ("eaf", "bof"))

    rows = []
    for year in target_years:
        caps = {}
        for r in ("eaf", "bof"):
            v, sy, carried = _capacity_value_source_v62(g, year, f"{r}_capacity")
            caps[r] = (v, sy, carried)

        qe = qb = math.nan
        method_valid = True
        method_note = ""
        other_forecast = other_level
        old_total = clip_correction = math.nan
        if method == "production_persistence":
            # Persist total production AND its observed route decomposition.
            # V62 previously left qe/qb as NaN for this candidate, which was
            # harmless for Q/TSU/scrap-generation forecasts but broke the
            # downstream scrap-use requirement model (notably Japan).
            qe = route["eaf"]["p0"] if math.isfinite(route["eaf"]["p0"]) else math.nan
            qb = route["bof"]["p0"] if math.isfinite(route["bof"]["p0"]) else math.nan
            total = q0
            method_note = "last_observed_Q_with_persisted_route_production"
        elif method == "capacity_delta_anchored":
            dp_by_route = {}
            for r in ("eaf", "bof"):
                cy = caps[r][0]; c0 = route[r]["c0"]; u = route[r]["u"]
                dp_by_route[r] = u*(cy-c0) if math.isfinite(cy) and math.isfinite(c0) else 0.0
            qe = max(anchor["eaf"]+dp_by_route["eaf"],0.0)
            qb = max(anchor["bof"]+dp_by_route["bof"],0.0)
            other_forecast = other_anchor
            total = qe+qb+other_forecast
            old_total = max(q0+sum(dp_by_route.values()),0.0)
            clip_correction = sum(max(-anchor[r]-dp_by_route[r],0.0) for r in anchor)
            method_note = "observed_Q_anchor_reconciled_routes_nonnegative_before_sum"
        elif method == "capacity_level_utilization":
            method_valid = bool(full_level_allowed)
            qe = caps["eaf"][0] * route["eaf"]["u"] if math.isfinite(caps["eaf"][0]) else math.nan
            qb = caps["bof"][0] * route["bof"]["u"] if math.isfinite(caps["bof"][0]) else math.nan
            if math.isfinite(qe) or math.isfinite(qb):
                total = max((qe if math.isfinite(qe) else 0.0) + (qb if math.isfinite(qb) else 0.0) + max(other_level,0.0), 0.0)
            else:
                total = q0; method_valid = False
            method_note = "absolute_capacity_x_recent_utilization"
        elif method == "route_quality_hybrid":
            vals = {}
            treatment = []
            for r in ("eaf", "bof"):
                cy = caps[r][0]; c0 = route[r]["c0"]; p0 = route[r]["p0"]; u = route[r]["u"]
                if route[r]["quality"] == "good" and math.isfinite(cy):
                    val = cy * u; kind = "level"
                elif math.isfinite(p0) and math.isfinite(cy) and math.isfinite(c0):
                    val = max(p0 + u * (cy-c0), 0.0); kind = "anchored"
                elif math.isfinite(p0):
                    val = p0; kind = "route_persistence"
                else:
                    val = math.nan; kind = "missing"
                vals[r] = val; treatment.append(f"{r.upper()}:{kind}")
            qe, qb = vals["eaf"], vals["bof"]
            total = max((qe if math.isfinite(qe) else 0.0) + (qb if math.isfinite(qb) else 0.0) + max(other_level,0.0), 0.0)
            if not (math.isfinite(qe) or math.isfinite(qb)):
                total = q0; method_valid = False
            method_note = "|".join(treatment)
        else:
            raise ValueError(f"Unknown production method: {method}")

        cap_sources = [x[1] for x in caps.values() if x[1] is not None]
        latest_cap_source = max(cap_sources) if cap_sources else None
        rows.append({
            "country": country, "origin": int(origin), "year": int(year),
            "production_method": method,
            "production_method_valid": bool(method_valid),
            "production_method_note": method_note,
            "Q_anchor_kt": q0, "Q_anchor_year": q0_year,
            "Q_forecast_kt": float(total),
            "eaf_production_forecast_kt": qe,
            "bof_production_forecast_kt": qb,
            "other_production_forecast_kt": other_forecast,
            "route_anchor_eaf_raw_kt": route["eaf"]["p0"],
            "route_anchor_bof_raw_kt": route["bof"]["p0"],
            "route_anchor_eaf_year": route["eaf"]["p0_year"],
            "route_anchor_bof_year": route["bof"]["p0_year"],
            "route_anchor_scale": anchor_scale,
            "route_anchor_eaf_kt": anchor["eaf"],
            "route_anchor_bof_kt": anchor["bof"],
            "route_anchor_other_kt": other_anchor,
            "route_anchor_raw_sum_minus_Q_kt": route_sum-q0,
            "legacy_unclipped_total_forecast_kt": old_total,
            "route_nonnegativity_correction_kt": clip_correction,
            "route_consistency_residual_kt": total-qe-qb-other_forecast if method=="capacity_delta_anchored" else math.nan,
            "eaf_capacity_kt": caps["eaf"][0], "bof_capacity_kt": caps["bof"][0],
            "eaf_capacity_source_year": caps["eaf"][1], "bof_capacity_source_year": caps["bof"][1],
            "eaf_capacity_carried_forward": caps["eaf"][2], "bof_capacity_carried_forward": caps["bof"][2],
            "latest_capacity_source_year": latest_cap_source,
            "years_since_latest_capacity_observation": int(year-latest_cap_source) if latest_cap_source is not None else math.nan,
            "eaf_utilization_assumption": route["eaf"]["u"],
            "bof_utilization_assumption": route["bof"]["u"],
            "eaf_utilization_source": route["eaf"]["u_source"],
            "bof_utilization_source": route["bof"]["u_source"],
            "eaf_capacity_quality": route["eaf"]["quality"],
            "bof_capacity_quality": route["bof"]["quality"],
        })
    return pd.DataFrame(rows)


def _weighted_primary_score_v62(fold_map: dict[str, float]) -> float:
    old = numeric(fold_map.get("primary_2010_2014", math.nan))
    rec = numeric(fold_map.get("primary_2015_2019", math.nan))
    if math.isfinite(old) and math.isfinite(rec):
        return PRIMARY_OLD_WEIGHT_V62*old + PRIMARY_RECENT_WEIGHT_V62*rec
    vals = [x for x in (old, rec) if math.isfinite(x)]
    return float(np.mean(vals)) if vals else math.nan


def _build_production_backtests_v62(master: pd.DataFrame, countries: list[str], window: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for fold_label, origin, start, end, fold_role in UPSTREAM_FOLDS_V60:
        years = list(range(start, end+1))
        actual = master[master["year"].between(start,end)][["country","year","Q"]].copy()
        for c in countries:
            a = actual[actual["country"].astype(str)==str(c)][["year","Q"]]
            for method in PRODUCTION_METHODS_V62:
                qf = _forecast_production_path_v62(master,c,origin,years,window,method)
                if qf.empty:
                    continue
                z = qf.merge(a,on="year",how="left")
                for r in z.itertuples(index=False):
                    rows.append({
                        "fold":fold_label,"fold_role":fold_role,"origin":origin,"country":c,"year":int(r.year),
                        "model":method,"candidate_allowed":bool(r.production_method_valid),
                        "actual_Q_kt":numeric(r.Q),"predicted_Q_kt":numeric(r.Q_forecast_kt),
                        "eaf_capacity_quality":r.eaf_capacity_quality,"bof_capacity_quality":r.bof_capacity_quality,
                        **{col:getattr(r,col) for col in ("Q_anchor_kt","Q_anchor_year","eaf_production_forecast_kt","bof_production_forecast_kt","other_production_forecast_kt","route_anchor_eaf_raw_kt","route_anchor_bof_raw_kt","route_anchor_eaf_year","route_anchor_bof_year","route_anchor_scale","route_anchor_eaf_kt","route_anchor_bof_kt","route_anchor_other_kt","route_anchor_raw_sum_minus_Q_kt","legacy_unclipped_total_forecast_kt","route_nonnegativity_correction_kt","route_consistency_residual_kt")},
                    })
    pred = pd.DataFrame(rows)
    score = _score_rows_v60(pred,"actual_Q_kt","predicted_Q_kt",["fold_role","fold","model"]) if len(pred) else pd.DataFrame()
    return pred, score


def _select_production_methods_v62(prod_bt: pd.DataFrame, master: pd.DataFrame, countries: list[str]) -> pd.DataFrame:
    """V63: fixed operational production policy for all countries.

    All four candidate models are still scored on the two primary folds so that
    the paper can report how much predictive information capacity contains.
    Deployment, however, is NOT country-selected: every country uses observed-Q
    anchoring plus route-capacity changes. A country that performs poorly under
    this common rule is flagged as capacity-limited rather than rescued by a
    different formula.
    """
    rows = []
    for c in countries:
        z = prod_bt[(prod_bt["country"].astype(str)==str(c)) & (prod_bt["fold_role"]=="primary")].copy()
        method_rows = []
        for method in PRODUCTION_METHODS_V62:
            m = z[z["model"]==method].copy()
            fs = {}
            for fold, gg in m.groupby("fold"):
                sc = _score_rows_v60(gg,"actual_Q_kt","predicted_Q_kt",["model"])
                fs[str(fold)] = numeric(sc.iloc[0]["wape"]) if len(sc) else math.nan
            method_rows.append({
                "method": method,
                "score": _weighted_primary_score_v62(fs),
                "wape_2010_2014": numeric(fs.get("primary_2010_2014",math.nan)),
                "wape_2015_2019": numeric(fs.get("primary_2015_2019",math.nan)),
            })
        d = pd.DataFrame(method_rows)
        pick = FIXED_PRODUCTION_METHOD_V63
        pr = d[d.method==pick].iloc[0] if len(d[d.method==pick]) else None
        rec = {
            "country": c,
            "selected_production_method": pick,
            "selection_reason": "V63_fixed_global_policy_observed_Q_anchor_plus_route_capacity_changes",
            "selected_primary_score": numeric(pr.score) if pr is not None else math.nan,
            "selected_2010_2014_wape": numeric(pr.wape_2010_2014) if pr is not None else math.nan,
            "selected_2015_2019_wape": numeric(pr.wape_2015_2019) if pr is not None else math.nan,
        }
        for _,r in d.iterrows():
            key=str(r.method)
            rec[f"{key}_primary_score"] = numeric(r.score)
            rec[f"{key}_wape_2010_2014"] = numeric(r.wape_2010_2014)
            rec[f"{key}_wape_2015_2019"] = numeric(r.wape_2015_2019)
            rec[f"{key}_allowed"] = True
            rec[f"{key}_recent_guard_pass"] = True
        rows.append(rec)
    return pd.DataFrame(rows)

def _tsu_stability_metrics_v62(master: pd.DataFrame, country: str, origin: int, window: int = 10) -> dict[str, Any]:
    g = master[(master["country"].astype(str)==str(country)) & (master["year"]<=int(origin))].sort_values("year").copy()
    q = pd.to_numeric(g["Q"],errors="coerce")
    t = pd.to_numeric(g["TSU"],errors="coerce")
    ratio = (t/q.replace(0,np.nan)).replace([np.inf,-np.inf],np.nan)
    pair = pd.DataFrame({"year":g.year,"Q":q,"TSU":t,"ratio":ratio}).dropna()
    pair = pair[(pair.Q>0)&(pair.TSU>=0)&pair.ratio.between(0.25,3.0)]
    recent = pair.tail(max(5,int(window)))
    rr = recent.ratio.to_numpy(float)
    ratio_cv = float(np.std(rr,ddof=1)/abs(np.mean(rr))) if len(rr)>=2 and abs(np.mean(rr))>1e-12 else math.nan
    last5 = pair.tail(5).ratio
    prev5 = pair.iloc[max(0,len(pair)-10):max(0,len(pair)-5)].ratio
    drift = math.nan
    if len(last5)>=2 and len(prev5)>=2 and abs(float(prev5.median()))>1e-12:
        drift = abs(float(last5.median())-float(prev5.median()))/abs(float(prev5.median()))
    corr = math.nan
    if len(recent)>=5 and recent.Q.std()>1e-12 and recent.TSU.std()>1e-12:
        corr = float(np.corrcoef(recent.Q,recent.TSU)[0,1])
    dq = recent.Q.diff(); dt = recent.TSU.diff()
    mc = np.isfinite(dq)&np.isfinite(dt)
    diff_corr = math.nan
    if int(mc.sum())>=4 and dq[mc].std()>1e-12 and dt[mc].std()>1e-12:
        diff_corr=float(np.corrcoef(dq[mc],dt[mc])[0,1])
    gate = bool(
        len(recent)>=5
        and math.isfinite(ratio_cv) and ratio_cv <= TSU_RATIO_CV_MAX_V62
        and (not math.isfinite(drift) or drift <= TSU_RATIO_DRIFT_MAX_V62)
        and (not math.isfinite(corr) or corr >= TSU_Q_CORR_MIN_V62)
    )
    return {
        "n_ratio_points":int(len(pair)),"recent_ratio_points":int(len(recent)),
        "ratio_cv":ratio_cv,"ratio_recent_drift_fraction":drift,
        "Q_TSU_level_corr":corr,"dQ_dTSU_corr":diff_corr,
        "ratio_gate_pass":gate,
    }


def _forecast_tsu_path_v62(
    master: pd.DataFrame,
    country: str,
    origin: int,
    q_forecast: pd.DataFrame,
    window: int,
    method: str,
) -> pd.DataFrame:
    g = master[master["country"].astype(str)==str(country)].sort_values("year")
    hist = g[g["year"]<=int(origin)].copy()
    q0, q0y = _safe_latest_value_v62(hist, origin, "Q")
    t0, t0y = _safe_latest_value_v62(hist, origin, "TSU")
    q = pd.to_numeric(hist["Q"],errors="coerce")
    t = pd.to_numeric(hist["TSU"],errors="coerce")
    recent = hist[hist["year"].between(origin-window+1,origin)].copy()
    ratio_recent = ratio_of_sums(
        recent["TSU"], recent["Q"], lower=0.25, upper=3.0
    )
    stab = _tsu_stability_metrics_v62(master,country,origin,max(10,window))

    trend_hist = hist[["year","TSU"]].copy()
    trend_hist["TSU"] = pd.to_numeric(trend_hist["TSU"],errors="coerce")
    trend_hist = trend_hist.dropna().tail(max(5,window))
    slope = math.nan
    if len(trend_hist)>=4:
        try:
            slope = float(np.polyfit(trend_hist.year.to_numpy(float),trend_hist.TSU.to_numpy(float),1)[0])
        except Exception:
            slope = math.nan

    rows=[]
    for r in q_forecast.itertuples(index=False):
        y=int(r.year); qhat=numeric(r.Q_forecast_kt); h=max(0,y-int(origin))
        valid=True; reason=""
        if method=="tsu_last":
            val=t0; reason="last_observed_TSU"
        elif method=="tsu_anchored_q_response":
            valid=math.isfinite(t0) and math.isfinite(q0) and math.isfinite(qhat) and math.isfinite(ratio_recent)
            val=max(t0 + ratio_recent*(qhat-q0),0.0) if valid else t0
            reason="TSU_anchor_plus_recent_ratio_times_Q_change"
        elif method=="tsu_q_ratio":
            valid=bool(stab["ratio_gate_pass"] and math.isfinite(ratio_recent) and math.isfinite(qhat))
            val=max(ratio_recent*qhat,0.0) if valid else t0
            reason="stable_recent_TSU_Q_ratio" if valid else "ratio_gate_failed_fallback_last_TSU"
        elif method=="tsu_damped_trend":
            valid=math.isfinite(t0) and math.isfinite(slope)
            if valid:
                if h<=0:
                    shift=0.0
                elif abs(1-TSU_TREND_DAMP_V62)<1e-12:
                    shift=slope*h
                else:
                    shift=slope*(1-TSU_TREND_DAMP_V62**h)/(1-TSU_TREND_DAMP_V62)
                val=max(t0+shift,0.0)
            else:
                val=t0
            reason="recent_TSU_linear_trend_with_geometric_damping"
        else:
            raise ValueError(method)
        rows.append({
            "country":country,"origin":origin,"year":y,"tsu_method":method,
            "tsu_method_valid":bool(valid),"tsu_method_note":reason,
            "TSU_forecast_kt":numeric(val),"last_observed_TSU_kt":t0,"last_observed_TSU_year":t0y,
            "recent_TSU_Q_ratio":ratio_recent,"recent_TSU_Q_ratio_cv":stab["ratio_cv"],
            "recent_TSU_Q_ratio_drift_fraction":stab["ratio_recent_drift_fraction"],
            "recent_Q_TSU_level_corr":stab["Q_TSU_level_corr"],
            "recent_dQ_dTSU_corr":stab["dQ_dTSU_corr"],
            "ratio_gate_pass":bool(stab["ratio_gate_pass"]),
            "recent_TSU_trend_kt_per_year":slope,
        })
    return pd.DataFrame(rows)


def _build_tsu_backtests_v62(
    master: pd.DataFrame,
    countries: list[str],
    production_methods: pd.DataFrame,
    window: int,
) -> tuple[pd.DataFrame,pd.DataFrame]:
    pmap = dict(zip(production_methods.country.astype(str),production_methods.selected_production_method))
    rows=[]
    for fold_label, origin, start, end, fold_role in UPSTREAM_FOLDS_V60:
        years=list(range(start,end+1))
        for c in countries:
            qf=_forecast_production_path_v62(master,c,origin,years,window,pmap.get(c,"production_persistence"))
            if qf.empty: continue
            actual=master[(master.country.astype(str)==str(c))&master.year.between(start,end)][["year","TSU"]]
            for method in TSU_METHODS_V62:
                tf=_forecast_tsu_path_v62(master,c,origin,qf,window,method).merge(actual,on="year",how="left")
                for r in tf.itertuples(index=False):
                    rows.append({
                        "fold":fold_label,"fold_role":fold_role,"origin":origin,"country":c,"year":int(r.year),
                        "model":method,"candidate_allowed":bool(r.tsu_method_valid),
                        "actual_TSU_kt":numeric(r.TSU),"predicted_TSU_kt":numeric(r.TSU_forecast_kt),
                        "recent_TSU_Q_ratio":numeric(r.recent_TSU_Q_ratio),
                        "recent_TSU_Q_ratio_cv":numeric(r.recent_TSU_Q_ratio_cv),
                        "recent_TSU_Q_ratio_drift_fraction":numeric(r.recent_TSU_Q_ratio_drift_fraction),
                        "recent_Q_TSU_level_corr":numeric(r.recent_Q_TSU_level_corr),
                        "ratio_gate_pass":bool(r.ratio_gate_pass),
                        "last_observed_TSU_kt":numeric(r.last_observed_TSU_kt),
                    })
    pred=pd.DataFrame(rows)
    score=_score_rows_v60(pred,"actual_TSU_kt","predicted_TSU_kt",["fold_role","fold","model"]) if len(pred) else pd.DataFrame()
    return pred,score


def _select_tsu_methods_v62(tsu_bt: pd.DataFrame, master: pd.DataFrame, countries: list[str]) -> pd.DataFrame:
    """V63: fixed TSU policy for all countries.

    TSU is anchored at the last observed level and responds only to the forecast
    change in Q, using the recent TSU/Q ratio as the response coefficient:
        T_hat(t) = T(origin) + r_recent * [Q_hat(t)-Q(origin)].
    Other TSU candidates remain in the backtest tables for diagnostics only.
    """
    rows=[]
    for c in countries:
        z=tsu_bt[(tsu_bt.country.astype(str)==str(c))&(tsu_bt.fold_role=="primary")].copy()
        stab=_tsu_stability_metrics_v62(master,c,VALIDATION_FINAL_ORIGIN,10)
        method_rows=[]
        for method in TSU_METHODS_V62:
            m=z[z.model==method].copy()
            fs={}
            for fold,gg in m.groupby("fold"):
                sc=_score_rows_v60(gg,"actual_TSU_kt","predicted_TSU_kt",["model"])
                fs[str(fold)]=numeric(sc.iloc[0].wape) if len(sc) else math.nan
            method_rows.append({
                "method":method,
                "score":_weighted_primary_score_v62(fs),
                "wape_2010_2014":numeric(fs.get("primary_2010_2014",math.nan)),
                "wape_2015_2019":numeric(fs.get("primary_2015_2019",math.nan)),
            })
        d=pd.DataFrame(method_rows)
        pick=FIXED_TSU_METHOD_V63
        pr=d[d.method==pick].iloc[0] if len(d[d.method==pick]) else None
        rec={
            "country":c,
            "selected_tsu_method":pick,
            "selection_reason":"V63_fixed_global_policy_TSU_anchor_plus_recent_ratio_times_Q_change",
            "selected_primary_score":numeric(pr.score) if pr is not None else math.nan,
            "selected_2010_2014_wape":numeric(pr.wape_2010_2014) if pr is not None else math.nan,
            "selected_2015_2019_wape":numeric(pr.wape_2015_2019) if pr is not None else math.nan,
            "ratio_gate_pass_asof_2019":bool(stab["ratio_gate_pass"]),
            "ratio_cv_asof_2019":stab["ratio_cv"],
            "ratio_drift_asof_2019":stab["ratio_recent_drift_fraction"],
            "Q_TSU_corr_asof_2019":stab["Q_TSU_level_corr"],
        }
        for _,r in d.iterrows():
            key=str(r.method)
            rec[f"{key}_primary_score"]=numeric(r.score)
            rec[f"{key}_wape_2010_2014"]=numeric(r.wape_2010_2014)
            rec[f"{key}_wape_2015_2019"]=numeric(r.wape_2015_2019)
            rec[f"{key}_allowed"]=True
            rec[f"{key}_recent_guard_pass"]=True
        rows.append(rec)
    return pd.DataFrame(rows)

def _selected_upstream_paths_v62(
    master: pd.DataFrame,
    countries: list[str],
    origin: int,
    start: int,
    end: int,
    production_methods: pd.DataFrame,
    tsu_methods: pd.DataFrame,
    window: int,
) -> tuple[pd.DataFrame,pd.DataFrame]:
    pmap=dict(zip(production_methods.country.astype(str),production_methods.selected_production_method))
    tmap=dict(zip(tsu_methods.country.astype(str),tsu_methods.selected_tsu_method))
    qrows=[]; trows=[]; years=list(range(start,end+1))
    for c in countries:
        qf=_forecast_production_path_v62(master,c,origin,years,window,pmap.get(c,"production_persistence"))
        if qf.empty: continue
        tf=_forecast_tsu_path_v62(master,c,origin,qf,window,tmap.get(c,"tsu_last"))
        qrows.append(qf); trows.append(tf)
    return (
        pd.concat(qrows,ignore_index=True) if qrows else pd.DataFrame(),
        pd.concat(trows,ignore_index=True) if trows else pd.DataFrame(),
    )


def _scrap_persistence_benchmark_v62(master: pd.DataFrame, countries: list[str]) -> pd.DataFrame:
    rows=[]
    for c in countries:
        g=master[master.country.astype(str)==str(c)].sort_values("year")
        g0=g[g.year<=VALIDATION_FINAL_ORIGIN]
        last=g0[pd.to_numeric(g0.G,errors="coerce").notna()]
        if last.empty: continue
        val=float(last.iloc[-1].G); sy=int(last.iloc[-1].year)
        actual=g[g.year.between(VALIDATION_FINAL_START,VALIDATION_FINAL_END)]
        for r in actual.itertuples(index=False):
            rows.append({
                "country":c,"year":int(r.year),"actual_G_kt":numeric(r.G),
                "scrap_persistence_forecast_kt":val,"source_year":sy,
            })
    return pd.DataFrame(rows)


def _selected_final_upstream_scores_v62(
    prod_bt: pd.DataFrame, tsu_bt: pd.DataFrame,
    production_methods: pd.DataFrame, tsu_methods: pd.DataFrame,
) -> tuple[pd.DataFrame,pd.DataFrame]:
    pm=production_methods[["country","selected_production_method"]]
    tm=tsu_methods[["country","selected_tsu_method"]]
    p=prod_bt[prod_bt.fold_role=="final"].merge(pm,on="country",how="inner")
    p=p[p.model==p.selected_production_method]
    t=tsu_bt[tsu_bt.fold_role=="final"].merge(tm,on="country",how="inner")
    t=t[t.model==t.selected_tsu_method]
    return p,t


def _country_validation_summary_v62(
    master:pd.DataFrame, validation:dict[str,Any], conditional:pd.DataFrame, e2e:pd.DataFrame,
    persistence:pd.DataFrame, production_methods:pd.DataFrame, tsu_methods:pd.DataFrame,
    prod_bt:pd.DataFrame, tsu_bt:pd.DataFrame, cap_audit:pd.DataFrame,
)->pd.DataFrame:
    def score_country(df,a,p):
        return _score_rows_v60(df,a,p,["country"]) if len(df) else pd.DataFrame()
    cond=score_country(conditional,"actual_G_kt","conditional_G_forecast_kt")
    ee=score_country(e2e,"actual_G_kt","end_to_end_G_forecast_kt")
    per=score_country(persistence,"actual_G_kt","scrap_persistence_forecast_kt")
    pfin,tfin=_selected_final_upstream_scores_v62(prod_bt,tsu_bt,production_methods,tsu_methods)
    ps=score_country(pfin,"actual_Q_kt","predicted_Q_kt")
    ts=score_country(tfin,"actual_TSU_kt","predicted_TSU_kt")
    latest=master[master.year<=VALIDATION_FINAL_END].copy()
    latest=latest[np.isfinite(pd.to_numeric(latest.G,errors="coerce"))].sort_values("year").groupby("country").tail(1)
    latest=latest[["country","G"]].rename(columns={"G":"latest_validation_G_kt"})
    out=validation["selection"].merge(latest,on="country",how="left")
    for df,col in [(cond,"conditional_scrap_OOS_wape"),(ee,"end_to_end_scrap_OOS_wape"),(per,"scrap_persistence_OOS_wape"),(ps,"selected_production_OOS_wape"),(ts,"selected_TSU_OOS_wape")]:
        if len(df): out=out.merge(df[["country","wape"]].rename(columns={"wape":col}),on="country",how="left")
        else: out[col]=np.nan
    out=out.merge(production_methods,on="country",how="left")
    out=out.merge(tsu_methods,on="country",how="left",suffixes=("_production_selection","_tsu_selection"))
    out=out.merge(cap_audit,on="country",how="left")
    out["beats_scrap_persistence_final_OOS"]=(out.end_to_end_scrap_OOS_wape<out.scrap_persistence_OOS_wape)
    out["upstream_penalty_pp"] = 100*(out.end_to_end_scrap_OOS_wape-out.conditional_scrap_OOS_wape)
    return out.sort_values(["latest_validation_G_kt","country"],ascending=[False,True]).reset_index(drop=True)


def _structural_upstream_classes_v62(summary:pd.DataFrame, master:pd.DataFrame)->pd.DataFrame:
    d=summary.copy()
    classes=[]; reasons=[]
    for _,r in d.iterrows():
        c=str(r.country); cond=numeric(r.conditional_scrap_OOS_wape); ee=numeric(r.end_to_end_scrap_OOS_wape); per=numeric(r.scrap_persistence_OOS_wape)
        g=master[master.country.astype(str)==c].set_index("year")
        q0=numeric(g.loc[VALIDATION_FINAL_ORIGIN,"Q"]) if VALIDATION_FINAL_ORIGIN in g.index else math.nan
        qh=pd.to_numeric(g.loc[g.index.to_series().between(VALIDATION_FINAL_START,VALIDATION_FINAL_END),"Q"],errors="coerce") if len(g) else pd.Series(dtype=float)
        min_ratio=float(qh.min()/q0) if math.isfinite(q0) and q0>0 and qh.notna().any() else math.nan
        shock=bool(math.isfinite(min_ratio) and min_ratio<0.40 and math.isfinite(cond) and cond>0.30)
        if shock:
            cls="D_shock_out_of_domain"; reason="large realized production regime break plus weak conditional scrap OOS"
        elif math.isfinite(cond) and (cond>=0.20 or (cond>=0.15 and math.isfinite(per) and cond>1.4*per)):
            cls="C_structural_limited"; reason="conditional scrap model fails before upstream forecast error is added"
        elif math.isfinite(cond) and math.isfinite(ee) and (ee-cond)>=0.02:
            cls="B_upstream_limited"; reason="conditional scrap is usable but end-to-end loses >=2 pp WAPE"
        else:
            cls="A_reliable_or_usable"; reason="conditional structure usable and upstream penalty limited"
        classes.append(cls); reasons.append(reason)
    d["diagnostic_class"]=classes; d["diagnostic_class_reason"]=reasons
    return d


def _coverage_summary_v62(classified:pd.DataFrame, master:pd.DataFrame, hist_end:int)->pd.DataFrame:
    total_modeled=float(pd.to_numeric(classified.latest_validation_G_kt,errors="coerce").sum())
    universe=master[(master.year==hist_end)&np.isfinite(pd.to_numeric(master.G,errors="coerce"))].copy()
    # One row per country; duplicated merge rows are not expected but guard anyway.
    universe=universe.sort_values("country").drop_duplicates("country",keep="last")
    total_universe=float(pd.to_numeric(universe.G,errors="coerce").sum())
    rows=[]
    for cls,g in classified.groupby("diagnostic_class"):
        s=float(pd.to_numeric(g.latest_validation_G_kt,errors="coerce").sum())
        rows.append({
            "diagnostic_class":cls,"n_countries":int(g.country.nunique()),"scrap_generation_kt":s,
            "share_of_modeled_countries":s/total_modeled if total_modeled>0 else math.nan,
            "share_of_observed_core_universe":s/total_universe if total_universe>0 else math.nan,
        })
    ab=classified[classified.diagnostic_class.isin(["A_reliable_or_usable","B_upstream_limited"])]
    s=float(pd.to_numeric(ab.latest_validation_G_kt,errors="coerce").sum())
    rows.append({
        "diagnostic_class":"A_plus_B_structurally_usable","n_countries":int(ab.country.nunique()),"scrap_generation_kt":s,
        "share_of_modeled_countries":s/total_modeled if total_modeled>0 else math.nan,
        "share_of_observed_core_universe":s/total_universe if total_universe>0 else math.nan,
    })
    rows.append({
        "diagnostic_class":"MODELED_TOTAL","n_countries":int(classified.country.nunique()),"scrap_generation_kt":total_modeled,
        "share_of_modeled_countries":1.0,"share_of_observed_core_universe":total_modeled/total_universe if total_universe>0 else math.nan,
    })
    rows.append({
        "diagnostic_class":"OBSERVED_CORE_UNIVERSE_TOTAL","n_countries":int(universe.country.nunique()),"scrap_generation_kt":total_universe,
        "share_of_modeled_countries":math.nan,"share_of_observed_core_universe":1.0,
    })
    return pd.DataFrame(rows)


def _forecast_future_upstream_v62(
    master:pd.DataFrame,countries:list[str],hist_end:int,forecast_end:int,
    production_methods:pd.DataFrame,tsu_methods:pd.DataFrame,window:int,
)->pd.DataFrame:
    q,t=_selected_upstream_paths_v62(
        master,countries,hist_end,hist_end+1,forecast_end,production_methods,tsu_methods,window
    )
    if q.empty: return pd.DataFrame()
    keep=[c for c in t.columns if c not in {"origin"}]
    z=q.merge(t[keep],on=["country","year"],how="left",suffixes=("","_tsu"))
    return z


def _fit_scrap_demand_intensity_asof_v62(master:pd.DataFrame,origin:int,window:int)->dict[str,Any]:
    """
    Scrap-use requirement model frozen as of each origin.

    IMPORTANT V62.1 FIX:
    Fit only on EAF and BOF/non-EAF route production.  Casting/foundry data are
    sparse across countries and years; requiring a non-missing casting column
    silently changes the calibration sample and caused the V62 scrap-use OOS
    WAPE to deteriorate sharply.  Persistent foundry/other scrap use is instead
    absorbed by the country recent-level scale, as in the better-performing
    V61.1 specification.
    """
    need={"scrap_use_actual","eaf_production_actual","bof_production_actual"}
    if not need.issubset(master.columns):
        return {"available":False}
    z=master[master.year<=origin].copy()
    cols=["eaf_production_actual","bof_production_actual"]
    w=z[["scrap_use_actual",*cols]].apply(pd.to_numeric,errors="coerce").dropna()
    if len(w)<20:
        return {"available":False}
    coef,_=nnls(w[cols].to_numpy(float),w.scrap_use_actual.to_numpy(float))
    coeff=dict(zip(cols,[float(x) for x in coef]))
    scale={}
    for c,g in z.groupby("country"):
        recent=g[g.year.between(origin-window+1,origin)].copy()
        base=np.zeros(len(recent),float)
        for col,b in coeff.items():
            x=pd.to_numeric(recent[col],errors="coerce").to_numpy(float)
            base += b*np.nan_to_num(x,nan=0.0)
        actual=pd.to_numeric(recent.scrap_use_actual,errors="coerce").to_numpy(float)
        recent_scale=ratio_of_sums(actual, base)
        scale[str(c)]=float(np.clip(recent_scale,0,3)) if math.isfinite(recent_scale) else 1.0
    return {
        "available":True,
        "coefficients":coeff,
        "country_scale":scale,
        "casting_ratio":{str(c):0.0 for c in z.country.dropna().astype(str).unique()},
        "n_fit_rows":int(len(w)),
        "note":"EAF+BOF route model; foundry/other scrap use absorbed by country recent-level scale",
    }


def _fit_scrap_demand_intensity_final_v621(master:pd.DataFrame,hist_end:int,window:int)->dict[str,Any]:
    """Final 2024-refit version of the leakage-safe EAF+BOF scrap-use model."""
    out=_fit_scrap_demand_intensity_asof_v62(master,hist_end,window)
    if out.get("available",False):
        out["fit_through_year"]=int(hist_end)
    return out


def _predict_scrap_use_from_qpath_v62(qpath:pd.DataFrame,demand_model:dict[str,Any])->pd.DataFrame:
    if qpath.empty or not demand_model.get("available",False): return pd.DataFrame()
    coeff=demand_model["coefficients"]; scale=demand_model["country_scale"]; cr=demand_model["casting_ratio"]
    rows=[]
    for r in qpath.itertuples(index=False):
        c=str(r.country); qe=numeric(r.eaf_production_forecast_kt); qb=numeric(r.bof_production_forecast_kt); q=numeric(r.Q_forecast_kt)
        qc=cr.get(c,0.0)*q if math.isfinite(q) else 0.0
        base=0.0
        if math.isfinite(qe): base+=coeff.get("eaf_production_actual",0.0)*qe
        if math.isfinite(qb): base+=coeff.get("bof_production_actual",0.0)*qb
        base+=coeff.get("casting_production_actual",0.0)*qc
        rows.append({"country":c,"year":int(r.year),"predicted_scrap_use_kt":scale.get(c,1.0)*base})
    return pd.DataFrame(rows)


def _scrap_use_backtests_v62(master:pd.DataFrame,countries:list[str],production_methods:pd.DataFrame,window:int)->tuple[pd.DataFrame,pd.DataFrame]:
    pmap=dict(zip(production_methods.country.astype(str),production_methods.selected_production_method))
    rows=[]
    if "scrap_use_actual" not in master.columns: return pd.DataFrame(),pd.DataFrame()
    for fold_label,origin,start,end,role in UPSTREAM_FOLDS_V60:
        dm=_fit_scrap_demand_intensity_asof_v62(master,origin,window)
        if not dm.get("available",False): continue
        years=list(range(start,end+1))
        for c in countries:
            qf=_forecast_production_path_v62(master,c,origin,years,window,pmap.get(c,"production_persistence"))
            pf=_predict_scrap_use_from_qpath_v62(qf,dm)
            actual=master[(master.country.astype(str)==str(c))&master.year.between(start,end)][["year","scrap_use_actual"]]
            z=pf.merge(actual,on="year",how="left")
            for r in z.itertuples(index=False):
                rows.append({"fold":fold_label,"fold_role":role,"origin":origin,"country":c,"year":int(r.year),
                             "model":"route_intensity_x_selected_production","actual_scrap_use_kt":numeric(r.scrap_use_actual),
                             "predicted_scrap_use_kt":numeric(r.predicted_scrap_use_kt)})
    pred=pd.DataFrame(rows)
    sc=_score_rows_v60(pred,"actual_scrap_use_kt","predicted_scrap_use_kt",["fold_role","fold","model"]) if len(pred) else pd.DataFrame()
    return pred,sc


def _gap_oos_v62(scrap_use_bt:pd.DataFrame,e2e:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    u=scrap_use_bt[scrap_use_bt.fold_role=="final"].copy() if len(scrap_use_bt) else pd.DataFrame()
    if u.empty or e2e.empty: return pd.DataFrame(),pd.DataFrame()
    z=u[["country","year","actual_scrap_use_kt","predicted_scrap_use_kt"]].merge(
        e2e[["country","year","actual_G_kt","end_to_end_G_forecast_kt"]],on=["country","year"],how="inner")
    z["actual_gap_kt"]=z.actual_scrap_use_kt-z.actual_G_kt
    z["predicted_gap_kt"]=z.predicted_scrap_use_kt-z.end_to_end_G_forecast_kt
    z["gap_abs_error_kt"]=(z.predicted_gap_kt-z.actual_gap_kt).abs()
    z["gap_sign_correct"]=(np.sign(z.predicted_gap_kt)==np.sign(z.actual_gap_kt))
    den=float(pd.to_numeric(z.actual_scrap_use_kt,errors="coerce").abs().sum())
    abs_gap=float(pd.to_numeric(z.actual_gap_kt,errors="coerce").abs().sum())
    weighted=float((z.gap_sign_correct.astype(float)*z.actual_gap_kt.abs()).sum()/abs_gap) if abs_gap>1e-12 else math.nan
    met=pd.DataFrame([{
        "period":"2020-2024","n":int(len(z)),"n_countries":int(z.country.nunique()),
        "gap_MAE_kt":float(z.gap_abs_error_kt.mean()),
        "gap_error_normalized_by_total_scrap_use":float(z.gap_abs_error_kt.sum()/den) if den>1e-12 else math.nan,
        "deficit_surplus_sign_accuracy":float(z.gap_sign_correct.mean()),
        "abs_gap_weighted_sign_accuracy":weighted,
    }])
    return z,met


def _future_sanity_audit_v62(master:pd.DataFrame,future:pd.DataFrame,summary:pd.DataFrame,hist_end:int)->pd.DataFrame:
    rows=[]
    sm=summary.set_index("country") if len(summary) else pd.DataFrame()
    for c,g in future.groupby("country"):
        g=g.sort_values("year"); h=master[(master.country.astype(str)==str(c))& (master.year<=hist_end)].sort_values("year")
        last=h.tail(1); flags=[]
        def frac(a,b): return (a-b)/abs(b) if math.isfinite(a) and math.isfinite(b) and abs(b)>1e-12 else math.nan
        q0=numeric(last.Q.iloc[0]) if len(last) else math.nan; t0=numeric(last.TSU.iloc[0]) if len(last) else math.nan; G0=numeric(last.G.iloc[0]) if len(last) else math.nan
        first=g.iloc[0]
        fq=frac(numeric(first.Q_forecast_kt),q0); ft=frac(numeric(first.TSU_forecast_kt),t0); fs=frac(numeric(first.scrap_generation_forecast_kt),G0)
        for name,val in [("first_Q_jump_gt20pct",fq),("first_TSU_jump_gt20pct",ft),("first_scrap_jump_gt20pct",fs)]:
            if math.isfinite(val) and abs(val)>0.20: flags.append(name)
        def maxchg(col):
            x=pd.to_numeric(g[col],errors="coerce"); r=x.pct_change().replace([np.inf,-np.inf],np.nan).abs(); return float(r.max()) if r.notna().any() else math.nan
        mq=maxchg("Q_forecast_kt"); mt=maxchg("TSU_forecast_kt"); ms=maxchg("scrap_generation_forecast_kt")
        if math.isfinite(mq) and mq>0.20: flags.append("future_Q_annual_change_gt20pct")
        if math.isfinite(mt) and mt>0.20: flags.append("future_TSU_annual_change_gt20pct")
        if math.isfinite(ms) and ms>0.20: flags.append("future_scrap_annual_change_gt20pct")
        if bool(g[["eaf_capacity_carried_forward","bof_capacity_carried_forward"]].astype("boolean").fillna(False).any().any()): flags.append("capacity_carried_forward_some_years")
        cls=str(sm.loc[c,"diagnostic_class"]) if len(sm) and c in sm.index and "diagnostic_class" in sm.columns else ""
        if cls.startswith("C_"): flags.append("structural_limited_country")
        if cls.startswith("D_"): flags.append("shock_out_of_domain_country")
        rows.append({"country":c,"historical_end_year":hist_end,"first_forecast_year":int(first.year),
                     "first_Q_change_fraction":fq,"first_TSU_change_fraction":ft,"first_scrap_change_fraction":fs,
                     "max_future_annual_Q_change_fraction":mq,"max_future_annual_TSU_change_fraction":mt,"max_future_annual_scrap_change_fraction":ms,
                     "review_flag_count":len(flags),"review_flags":"|".join(flags),"note":"Review flags only; they do not alter the forecast."})
    return pd.DataFrame(rows).sort_values(["review_flag_count","country"],ascending=[False,True])


def _safe_corr_v63(a: pd.Series, b: pd.Series) -> float:
    x=pd.to_numeric(a,errors="coerce").to_numpy(float); y=pd.to_numeric(b,errors="coerce").to_numpy(float)
    m=np.isfinite(x)&np.isfinite(y)
    if int(m.sum())<4 or np.std(x[m])<=1e-12 or np.std(y[m])<=1e-12: return math.nan
    return float(np.corrcoef(x[m],y[m])[0,1])


def _safe_slope_r2_v63(x: pd.Series, y: pd.Series) -> tuple[float,float,int]:
    xx=pd.to_numeric(x,errors="coerce").to_numpy(float); yy=pd.to_numeric(y,errors="coerce").to_numpy(float)
    m=np.isfinite(xx)&np.isfinite(yy)
    if int(m.sum())<4 or np.std(xx[m])<=1e-12: return math.nan,math.nan,int(m.sum())
    X=np.column_stack([np.ones(int(m.sum())),xx[m]])
    try:
        coef=np.linalg.lstsq(X,yy[m],rcond=None)[0]; pred=X@coef
        ssr=float(np.sum((yy[m]-pred)**2)); sst=float(np.sum((yy[m]-np.mean(yy[m]))**2))
        return float(coef[1]), (1-ssr/sst if sst>1e-12 else math.nan), int(m.sum())
    except Exception:
        return math.nan,math.nan,int(m.sum())


def _endpoint_change_v63(g:pd.DataFrame,col:str,start:int,end:int)->float:
    if col not in g.columns: return math.nan
    z=g[g.year.between(start,end)][["year",col]].copy(); z[col]=pd.to_numeric(z[col],errors="coerce"); z=z.dropna().sort_values("year")
    if len(z)<2: return math.nan
    a=float(z.iloc[0][col]); b=float(z.iloc[-1][col])
    return (b-a)/abs(a) if abs(a)>1e-12 else math.nan


def _capacity_relationship_statistics_v63(master:pd.DataFrame,countries:list[str],hist_end:int,summary:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    """Descriptive statistics for capacity -> Q -> TSU relationships.

    These are diagnostics only and never alter forecasts.  Statistics use observed
    history through hist_end, with a 2010+ focus where capacity coverage is usually
    strongest.  Annual-change correlations are deliberately reported alongside
    level correlations so common upward trends are not mistaken for predictability.
    """
    rows=[]
    sm=summary.set_index("country") if len(summary) else pd.DataFrame()
    for c in countries:
        g=master[(master.country.astype(str)==str(c))&(master.year<=hist_end)&(master.year>=2010)].sort_values("year").copy()
        if g.empty: continue
        for col in ("eaf_capacity","bof_capacity","Q","TSU"):
            if col not in g.columns: g[col]=np.nan
            g[col]=pd.to_numeric(g[col],errors="coerce")
        g["total_capacity_obs"]=g[["eaf_capacity","bof_capacity"]].sum(axis=1,min_count=1)
        g["utilization_Q_over_capacity"]=g.Q/g.total_capacity_obs.replace(0,np.nan)
        g["TSU_Q_ratio"]=g.TSU/g.Q.replace(0,np.nan)
        g["dC"]=g.total_capacity_obs.diff(); g["dQ"]=g.Q.diff(); g["dTSU"]=g.TSU.diff()
        util=g.utilization_Q_over_capacity.replace([np.inf,-np.inf],np.nan).dropna(); util=util[(util>=0)&(util<=2.5)]
        ratio=g.TSU_Q_ratio.replace([np.inf,-np.inf],np.nan).dropna(); ratio=ratio[(ratio>=0)&(ratio<=5)]
        slope_cq,r2_cq,nchg=_safe_slope_r2_v63(g.dC,g.dQ)
        slope_qt,r2_qt,nqt=_safe_slope_r2_v63(g.dQ,g.dTSU)
        rec={
            "country":c,"stats_start_year":int(g.year.min()),"stats_end_year":int(g.year.max()),
            "n_capacity_Q_level_pairs":int((np.isfinite(g.total_capacity_obs)&np.isfinite(g.Q)).sum()),
            "n_capacity_Q_change_pairs":nchg,
            "median_Q_capacity_utilization":float(util.median()) if len(util) else math.nan,
            "p10_Q_capacity_utilization":float(util.quantile(.10)) if len(util) else math.nan,
            "p90_Q_capacity_utilization":float(util.quantile(.90)) if len(util) else math.nan,
            "cv_Q_capacity_utilization":float(util.std(ddof=1)/abs(util.mean())) if len(util)>=2 and abs(float(util.mean()))>1e-12 else math.nan,
            "corr_capacity_Q_level":_safe_corr_v63(g.total_capacity_obs,g.Q),
            "corr_dcapacity_dQ":_safe_corr_v63(g.dC,g.dQ),
            "slope_dQ_per_dcapacity":slope_cq,"r2_dQ_from_dcapacity":r2_cq,
            "corr_Q_TSU_level":_safe_corr_v63(g.Q,g.TSU),
            "corr_dQ_dTSU":_safe_corr_v63(g.dQ,g.dTSU),
            "slope_dTSU_per_dQ":slope_qt,"r2_dTSU_from_dQ":r2_qt,
            "corr_capacity_TSU_level":_safe_corr_v63(g.total_capacity_obs,g.TSU),
            "corr_dcapacity_dTSU":_safe_corr_v63(g.dC,g.dTSU),
            "median_TSU_Q_ratio":float(ratio.median()) if len(ratio) else math.nan,
            "cv_TSU_Q_ratio":float(ratio.std(ddof=1)/abs(ratio.mean())) if len(ratio)>=2 and abs(float(ratio.mean()))>1e-12 else math.nan,
            "capacity_change_2015_to_latest_fraction":_endpoint_change_v63(g,"total_capacity_obs",2015,hist_end),
            "Q_change_2015_to_latest_fraction":_endpoint_change_v63(g,"Q",2015,hist_end),
            "TSU_change_2015_to_latest_fraction":_endpoint_change_v63(g,"TSU",2015,hist_end),
        }
        if len(sm) and c in sm.index:
            rec["fixed_Q_OOS_wape"]=numeric(sm.loc[c].get("selected_production_OOS_wape",math.nan))
            rec["fixed_TSU_OOS_wape"]=numeric(sm.loc[c].get("selected_TSU_OOS_wape",math.nan))
        g2024=master[(master.country.astype(str)==str(c))&(master.year==hist_end)]
        rec["scrap_2024_kt"]=numeric(g2024.iloc[-1].G) if len(g2024) and "G" in g2024.columns else math.nan
        qw=rec.get("fixed_Q_OOS_wape",math.nan); tw=rec.get("fixed_TSU_OOS_wape",math.nan)
        rec["capacity_to_Q_predictability"]=("good" if math.isfinite(qw) and qw<=.10 else "usable" if math.isfinite(qw) and qw<=.20 else "poor" if math.isfinite(qw) else "unknown")
        rec["Q_to_TSU_predictability"]=("good" if math.isfinite(tw) and tw<=.10 else "usable" if math.isfinite(tw) and tw<=.20 else "poor" if math.isfinite(tw) else "unknown")
        rows.append(rec)
    by=pd.DataFrame(rows)
    if by.empty: return by,pd.DataFrame()

    # Aggregate time series across countries with available observations.
    h=master[(master.year.between(2010,hist_end)) & (master.country.astype(str).isin(countries))].copy()
    for col in ("eaf_capacity","bof_capacity","Q","TSU"):
        h[col]=pd.to_numeric(h.get(col),errors="coerce")
    h["total_capacity_obs"]=h[["eaf_capacity","bof_capacity"]].sum(axis=1,min_count=1)
    agg=h.groupby("year",as_index=False).agg(total_capacity_kt=("total_capacity_obs","sum"),Q_kt=("Q","sum"),TSU_kt=("TSU","sum"))
    agg["dC"]=agg.total_capacity_kt.diff(); agg["dQ"]=agg.Q_kt.diff(); agg["dTSU"]=agg.TSU_kt.diff()
    global_rows=[
        {"metric":"country_median_Q_over_capacity","value":float(by.median_Q_capacity_utilization.median())},
        {"metric":"country_median_TSU_over_Q","value":float(by.median_TSU_Q_ratio.median())},
        {"metric":"median_country_corr_capacity_Q_level","value":float(by.corr_capacity_Q_level.median())},
        {"metric":"median_country_corr_dcapacity_dQ","value":float(by.corr_dcapacity_dQ.median())},
        {"metric":"median_country_corr_Q_TSU_level","value":float(by.corr_Q_TSU_level.median())},
        {"metric":"median_country_corr_dQ_dTSU","value":float(by.corr_dQ_dTSU.median())},
        {"metric":"share_countries_positive_corr_dcapacity_dQ","value":float((by.corr_dcapacity_dQ>0).mean())},
        {"metric":"share_countries_Q_capacity_good_or_usable","value":float(by.capacity_to_Q_predictability.isin(["good","usable"]).mean())},
        {"metric":"share_countries_Q_TSU_good_or_usable","value":float(by.Q_to_TSU_predictability.isin(["good","usable"]).mean())},
        {"metric":"share_2024_scrap_Q_capacity_good_or_usable","value":float(by.loc[by.capacity_to_Q_predictability.isin(["good","usable"]),"scrap_2024_kt"].sum()/by.scrap_2024_kt.sum()) if by.scrap_2024_kt.sum()>0 else math.nan},
        {"metric":"share_2024_scrap_Q_TSU_good_or_usable","value":float(by.loc[by.Q_to_TSU_predictability.isin(["good","usable"]),"scrap_2024_kt"].sum()/by.scrap_2024_kt.sum()) if by.scrap_2024_kt.sum()>0 else math.nan},
        {"metric":"share_2024_scrap_both_upstream_good_or_usable","value":float(by.loc[by.capacity_to_Q_predictability.isin(["good","usable"]) & by.Q_to_TSU_predictability.isin(["good","usable"]),"scrap_2024_kt"].sum()/by.scrap_2024_kt.sum()) if by.scrap_2024_kt.sum()>0 else math.nan},
        {"metric":"aggregate_corr_capacity_Q_level","value":_safe_corr_v63(agg.total_capacity_kt,agg.Q_kt)},
        {"metric":"aggregate_corr_dcapacity_dQ","value":_safe_corr_v63(agg.dC,agg.dQ)},
        {"metric":"aggregate_corr_Q_TSU_level","value":_safe_corr_v63(agg.Q_kt,agg.TSU_kt)},
        {"metric":"aggregate_corr_dQ_dTSU","value":_safe_corr_v63(agg.dQ,agg.dTSU)},
    ]
    glob=pd.DataFrame(global_rows)
    return by.sort_values(["scrap_2024_kt","country"],ascending=[False,True]),glob


def _plot_capacity_relationships_v63(build:Path,rel:pd.DataFrame,master:pd.DataFrame,countries:list[str],hist_end:int)->None:
    if rel.empty: return
    majors=rel.head(18).country.astype(str).tolist()
    d=rel.set_index("country").reindex(majors)
    fig,axes=plt.subplots(2,2,figsize=(12.6,8.4))

    ax=axes[0,0]
    h=master[(master.year.between(2010,hist_end)) & master.country.astype(str).isin(countries)].copy()
    h["eaf_capacity"]=pd.to_numeric(h.get("eaf_capacity"),errors="coerce"); h["bof_capacity"]=pd.to_numeric(h.get("bof_capacity"),errors="coerce")
    h["cap"]=h[["eaf_capacity","bof_capacity"]].sum(axis=1,min_count=1); h["Q"]=pd.to_numeric(h.Q,errors="coerce"); h["TSU"]=pd.to_numeric(h.TSU,errors="coerce")
    a=h.groupby("year",as_index=False).agg(cap=("cap","sum"),Q=("Q","sum"),TSU=("TSU","sum"))
    if len(a):
        base=a.iloc[0];
        for col,label in (("cap","Capacity"),("Q","Steel production"),("TSU","TSU")):
            b=numeric(base[col]); ax.plot(a.year,100*a[col]/b if math.isfinite(b) and abs(b)>1e-12 else np.nan,linewidth=1.8,label=label)
    ax.set_title("A  Aggregate historical trajectories"); ax.set_ylabel("Index (first year = 100)"); ax.set_xlabel("Year"); ax.grid(alpha=.14); ax.legend(fontsize=8)

    ax=axes[0,1]
    x=pd.to_numeric(rel.corr_dcapacity_dQ,errors="coerce"); y=100*pd.to_numeric(rel.fixed_Q_OOS_wape,errors="coerce")
    ax.scatter(x,y,s=22,alpha=.7)
    for c in majors[:12]:
        r=rel[rel.country==c].iloc[0]; xv=numeric(r.corr_dcapacity_dQ); yv=100*numeric(r.fixed_Q_OOS_wape)
        if math.isfinite(xv) and math.isfinite(yv): ax.annotate(c,(xv,yv),fontsize=7,xytext=(3,3),textcoords="offset points")
    ax.axhline(10,linestyle=":",linewidth=.9); ax.axhline(20,linestyle=":",linewidth=.9); ax.axvline(0,linewidth=.7)
    ax.set_xlabel("corr(Δcapacity, ΔQ)"); ax.set_ylabel("Fixed capacity-change Q OOS WAPE (%)"); ax.set_title("B  Capacity changes and production predictability"); ax.grid(alpha=.14)

    ax=axes[1,0]
    x=pd.to_numeric(rel.corr_dQ_dTSU,errors="coerce"); y=100*pd.to_numeric(rel.fixed_TSU_OOS_wape,errors="coerce")
    ax.scatter(x,y,s=22,alpha=.7)
    for c in majors[:12]:
        r=rel[rel.country==c].iloc[0]; xv=numeric(r.corr_dQ_dTSU); yv=100*numeric(r.fixed_TSU_OOS_wape)
        if math.isfinite(xv) and math.isfinite(yv): ax.annotate(c,(xv,yv),fontsize=7,xytext=(3,3),textcoords="offset points")
    ax.axhline(10,linestyle=":",linewidth=.9); ax.axhline(20,linestyle=":",linewidth=.9); ax.axvline(0,linewidth=.7)
    ax.set_xlabel("corr(ΔQ, ΔTSU)"); ax.set_ylabel("Fixed anchored-TSU OOS WAPE (%)"); ax.set_title("C  Production changes and TSU predictability"); ax.grid(alpha=.14)

    ax=axes[1,1]
    M=d[["corr_capacity_Q_level","corr_dcapacity_dQ","corr_Q_TSU_level","corr_dQ_dTSU"]].to_numpy(float)
    im=ax.imshow(M,aspect="auto",vmin=-1,vmax=1)
    ax.set_yticks(np.arange(len(majors)),majors,fontsize=7); ax.set_xticks(np.arange(4),["C-Q\nlevel","ΔC-ΔQ","Q-TSU\nlevel","ΔQ-ΔTSU"],fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i,j]): ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=6)
    ax.set_title("D  Major-country relationship correlations")
    fig.colorbar(im,ax=ax,fraction=.035,pad=.02,label="Correlation")
    fig.suptitle("Capacity → production → steel-use diagnostics (descriptive only)",fontsize=12)
    fig.subplots_adjust(left=.10,right=.96,bottom=.08,top=.92,hspace=.30,wspace=.26)
    fig.savefig(build/"39_capacity_production_TSU_relationships.png",dpi=250,bbox_inches="tight"); plt.close(fig)


def _plot_validation_ladder_v62(build:Path,prod_bt:pd.DataFrame,tsu_bt:pd.DataFrame,production_methods:pd.DataFrame,tsu_methods:pd.DataFrame,conditional:pd.DataFrame,e2e:pd.DataFrame,persistence:pd.DataFrame)->None:
    p,t=_selected_final_upstream_scores_v62(prod_bt,tsu_bt,production_methods,tsu_methods)
    vals=[
        _pooled_metric_v60(p,"actual_Q_kt","predicted_Q_kt"),
        _pooled_metric_v60(t,"actual_TSU_kt","predicted_TSU_kt"),
        _pooled_metric_v60(conditional,"actual_G_kt","conditional_G_forecast_kt"),
        _pooled_metric_v60(e2e,"actual_G_kt","end_to_end_G_forecast_kt"),
        _pooled_metric_v60(persistence,"actual_G_kt","scrap_persistence_forecast_kt"),
    ]
    labels=["Production\nfixed capacity-change","TSU\nfixed anchored response","Scrap\nconditional","Scrap\nend-to-end","Scrap\npersistence"]
    fig,ax=plt.subplots(figsize=(10.2,5.4)); x=np.arange(len(labels)); bars=ax.bar(x,100*np.asarray(vals,float))
    for b,v in zip(bars,vals):
        if math.isfinite(v): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.35,f"{100*v:.1f}%",ha="center",va="bottom",fontsize=9)
    ax.set_xticks(x,labels); ax.set_ylabel("Pooled WAPE (%)"); ax.set_title("Validation ladder: driver forecasts, structural scrap model, and naive baseline")
    ax.grid(axis="y",alpha=.16); ax.text(.01,.98,"2020-2024 is report-only final OOS",transform=ax.transAxes,ha="left",va="top",fontsize=8)
    fig.tight_layout(); fig.savefig(build/"31_validation_ladder.png",dpi=240,bbox_inches="tight"); plt.close(fig)


def _plot_upstream_selection_v62(build:Path,production_methods:pd.DataFrame,tsu_methods:pd.DataFrame,summary:pd.DataFrame)->None:
    order=summary.head(20).country.astype(str).tolist()
    if not order: return
    p=production_methods.set_index("country").reindex(order); t=tsu_methods.set_index("country").reindex(order)
    pnames=list(PRODUCTION_METHODS_V62); tnames=list(TSU_METHODS_V62)
    A=np.full((len(order),len(pnames)),np.nan); B=np.full((len(order),len(tnames)),np.nan)
    for i,c in enumerate(order):
        for j,m in enumerate(pnames): A[i,j]=100*numeric(p.loc[c].get(f"{m}_primary_score",math.nan)) if c in p.index else math.nan
        for j,m in enumerate(tnames): B[i,j]=100*numeric(t.loc[c].get(f"{m}_primary_score",math.nan)) if c in t.index else math.nan
    fig,axes=plt.subplots(1,2,figsize=(13.4,max(6.4,.36*len(order)+1.7)),sharey=True)
    for ax,mat,names,title in [(axes[0],A,pnames,"Production candidates"),(axes[1],B,tnames,"TSU candidates")]:
        im=ax.imshow(mat,aspect="auto",vmin=0)
        ax.set_xticks(np.arange(len(names)),[x.replace("capacity_","").replace("production_","").replace("tsu_","").replace("_","\n") for x in names],fontsize=7)
        ax.set_title(title+"\nweighted primary-fold WAPE (%)")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isfinite(mat[i,j]): ax.text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",fontsize=6)
        fig.colorbar(im,ax=ax,fraction=.03,pad=.02)
    axes[0].set_yticks(np.arange(len(order)),order); fig.suptitle("Upstream candidate benchmarks (diagnostic only; V63 forecast uses one fixed change-based policy)")
    fig.tight_layout(rect=(0,0,1,.97)); fig.savefig(build/"36_upstream_method_benchmarks.png",dpi=240,bbox_inches="tight"); plt.close(fig)


def _plot_country_validation_rank_v62(build:Path,summary:pd.DataFrame)->None:
    g=summary.head(20).iloc[::-1].copy(); fig,ax=plt.subplots(figsize=(10.2,7.4)); y=np.arange(len(g)); h=.24
    ax.barh(y-h,100*g.conditional_scrap_OOS_wape,height=h,label="Conditional")
    ax.barh(y,100*g.end_to_end_scrap_OOS_wape,height=h,label="End-to-end")
    ax.barh(y+h,100*g.scrap_persistence_OOS_wape,height=h,label="Persistence")
    ax.set_yticks(y,g.country); ax.set_xlabel("2020-2024 WAPE (%)"); ax.set_title("Largest scrap producers: structural model, deployable forecast, and persistence")
    ax.grid(axis="x",alpha=.16); ax.legend(ncol=3,fontsize=8)
    fig.tight_layout(); fig.savefig(build/"32_top_scrap_producers_validation.png",dpi=240,bbox_inches="tight"); plt.close(fig)


def _plot_coverage_v62(build:Path,coverage:pd.DataFrame)->None:
    d=coverage[coverage.diagnostic_class.isin(["A_reliable_or_usable","B_upstream_limited","C_structural_limited","D_shock_out_of_domain"])].copy()
    if d.empty: return
    order=["A_reliable_or_usable","B_upstream_limited","C_structural_limited","D_shock_out_of_domain"]
    d=d.set_index("diagnostic_class").reindex(order).dropna(how="all").reset_index()
    fig,ax=plt.subplots(figsize=(8.8,4.8)); bars=ax.bar(d.diagnostic_class.str.replace("_","\n"),100*d.share_of_observed_core_universe)
    for b,r in zip(bars,d.itertuples()): ax.text(b.get_x()+b.get_width()/2,b.get_height()+.5,f"{100*r.share_of_observed_core_universe:.1f}%\n{r.scrap_generation_kt/1000:.1f} Mt",ha="center",va="bottom",fontsize=8)
    ax.set_ylabel("Share of 2024 observed core scrap generation (%)"); ax.set_title("Where the forward framework is structurally usable")
    ax.grid(axis="y",alpha=.16); fig.tight_layout(); fig.savefig(build/"38_model_applicability_coverage.png",dpi=240,bbox_inches="tight"); plt.close(fig)


def _plot_global_future_balance_v62(build:Path,future:pd.DataFrame,master:pd.DataFrame,hist_end:int)->None:
    if future.empty: return
    g=future.groupby("year",as_index=False).agg(scrap_generation_forecast_kt=("scrap_generation_forecast_kt","sum"),scrap_use_requirement_forecast_kt=("scrap_use_requirement_forecast_kt","sum"),domestic_scrap_gap_forecast_kt=("domestic_scrap_gap_forecast_kt","sum"))
    h=master[(master.year==hist_end)&np.isfinite(pd.to_numeric(master.G,errors="coerce"))]
    histG=float(pd.to_numeric(h.G,errors="coerce").sum()) if len(h) else math.nan
    fig,ax=plt.subplots(figsize=(9.6,5.4))
    if math.isfinite(histG): ax.scatter([hist_end],[histG/1000],s=55,label=f"Observed {hist_end} scrap generation",zorder=4)
    ax.plot(g.year,g.scrap_generation_forecast_kt/1000,marker="o",markersize=2.2,markeredgewidth=.35,linewidth=1.9,label="Forecast scrap generation")
    if g.scrap_use_requirement_forecast_kt.notna().any(): ax.plot(g.year,g.scrap_use_requirement_forecast_kt/1000,marker="o",markersize=2.0,markeredgewidth=.35,linewidth=1.65,label="Forecast scrap use requirement")
    ax.axvline(hist_end+.5,linestyle=":",linewidth=1); ax.set_xlim(hist_end-.5,int(g.year.max())+.5); ax.set_xlabel("Year"); ax.set_ylabel("Mt")
    ax.set_title(f"Projected aggregate scrap balance, {hist_end+1}-{int(g.year.max())}"); ax.grid(alpha=.16); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(build/"34_global_future_scrap_balance.png",dpi=240,bbox_inches="tight"); plt.close(fig)
    if g.domestic_scrap_gap_forecast_kt.notna().any():
        fig,ax=plt.subplots(figsize=(9.6,4.8)); ax.bar(g.year,g.domestic_scrap_gap_forecast_kt/1000); ax.axhline(0,linewidth=1)
        ax.set_xlabel("Year"); ax.set_ylabel("Net requirement gap (Mt)"); ax.set_title(f"Projected aggregate domestic scrap gap, {hist_end+1}-{int(g.year.max())}"); ax.grid(axis="y",alpha=.16)
        fig.tight_layout(); fig.savefig(build/"35_global_future_scrap_gap.png",dpi=240,bbox_inches="tight"); plt.close(fig)


def _country_report_pages_v62(
    country:str,master:pd.DataFrame,summary:pd.DataFrame,validation:dict[str,Any],conditional:pd.DataFrame,e2e:pd.DataFrame,
    full_fit:pd.DataFrame,full_components:pd.DataFrame,full_curves:pd.DataFrame,model_map:dict[str,Any],future:pd.DataFrame,
)->list[plt.Figure]:
    s=summary[summary.country.astype(str)==country]
    if s.empty or country not in model_map: return []
    s=s.iloc[0]; m=master[master.country.astype(str)==country].sort_values("year"); f=future[future.country.astype(str)==country].sort_values("year")
    cond=conditional[conditional.country.astype(str)==country].sort_values("year"); ee=e2e[e2e.country.astype(str)==country].sort_values("year"); fitmap=model_map[country]["historical_fit"]
    hist_end_local=int(s.get("historical_end_year",2024)) if "historical_end_year" in s.index else 2024
    forecast_end_local=int(f.year.max()) if len(f) else hist_end_local
    m=m[m.year<=forecast_end_local].copy()
    hist=m[m.year<=hist_end_local]
    fig=plt.figure(figsize=(12.4,9.2)); gs=fig.add_gridspec(4,1,height_ratios=[1,1,1.4,.9],hspace=.12)
    ax1=fig.add_subplot(gs[0]); ax2=fig.add_subplot(gs[1],sharex=ax1); ax3=fig.add_subplot(gs[2],sharex=ax1); ax4=fig.add_subplot(gs[3],sharex=ax1)
    if "eaf_capacity" in m: ax1.plot(m.year,pd.to_numeric(m.eaf_capacity,errors="coerce")/1000,linewidth=1,label="EAF capacity")
    if "bof_capacity" in m: ax1.plot(m.year,pd.to_numeric(m.bof_capacity,errors="coerce")/1000,linewidth=1,label="BOF capacity")
    ax1.plot(hist.year,pd.to_numeric(hist.Q,errors="coerce")/1000,linewidth=2,label="Observed Q")
    if len(f): ax1.plot(f.year,f.Q_forecast_kt/1000,linestyle="--",linewidth=2,label="Forecast Q (capacity-change anchored)")
    ax1.set_ylabel("Mt"); ax1.set_title("Capacity and steel production"); ax1.grid(alpha=.12); _legend_if_any_v50(ax1,ncol=4,fontsize=7); plt.setp(ax1.get_xticklabels(),visible=False)
    ax2.plot(hist.year,pd.to_numeric(hist.TSU,errors="coerce")/1000,linewidth=2,label="Observed TSU")
    if len(f): ax2.plot(f.year,f.TSU_forecast_kt/1000,linestyle="--",linewidth=2,label="Forecast TSU (anchored response to ΔQ)")
    ax2.set_ylabel("Mt"); ax2.set_title("Steel use driver"); ax2.grid(alpha=.12); _legend_if_any_v50(ax2,ncol=3,fontsize=7); plt.setp(ax2.get_xticklabels(),visible=False)
    ax3.plot(hist.year,pd.to_numeric(hist.G,errors="coerce")/1000,linewidth=.8,alpha=.35,label="Observed annual G")
    obsser=pd.Series(pd.to_numeric(hist.G,errors="coerce").to_numpy(float),index=hist.year.to_numpy(int)); oma=calendar_ma(obsser,5)
    ax3.plot(oma.index,oma.values/1000,linewidth=2.1,label="Observed MA5 (display only)")
    fy=sorted(fitmap)
    if fy:
        fs=pd.Series([fitmap[y] for y in fy],index=fy); fma=calendar_ma(fs,5); ax3.plot(fy,np.asarray([fitmap[y] for y in fy])/1000,linewidth=.8,alpha=.35,label="Fitted annual"); ax3.plot(fma.index,fma.values/1000,linewidth=1.8,linestyle="--",label="Fitted MA5")
    if len(cond): ax3.plot(cond.year,cond.conditional_G_forecast_kt/1000,marker="o",markersize=1.6,markeredgewidth=.30,linewidth=1.20,label="Conditional OOS")
    if len(ee): ax3.plot(ee.year,ee.end_to_end_G_forecast_kt/1000,marker="o",markersize=1.6,markeredgewidth=.30,linewidth=1.20,label="End-to-end OOS")
    if len(f):
        ax3.plot(f.year,f.scrap_generation_forecast_kt/1000,marker="o",markersize=1.7,markeredgewidth=.30,linewidth=1.85,linestyle="--",label="Future scrap forecast")
        if f.scrap_generation_low_TSU_kt.notna().any(): ax3.fill_between(f.year,f.scrap_generation_low_TSU_kt/1000,f.scrap_generation_high_TSU_kt/1000,alpha=.10,label="TSU ±10% sensitivity")
    ax3.axvspan(2020,2024,alpha=.05)
    if forecast_end_local >= hist_end_local + 1:
        ax3.axvspan(hist_end_local+.5,forecast_end_local+.5,alpha=.022)
    ax3.axvline(hist_end_local+.5,linestyle=":",linewidth=1)
    ax3.set_ylabel("Mt"); ax3.set_title(f"Domestic scrap generation: fit, final OOS, and {hist_end_local+1}-{forecast_end_local} forecast"); ax3.grid(alpha=.12); _legend_if_any_v50(ax3,ncol=3,fontsize=7); plt.setp(ax3.get_xticklabels(),visible=False)
    if "scrap_use_actual" in hist.columns: ax4.plot(hist.year,pd.to_numeric(hist.scrap_use_actual,errors="coerce")/1000,linewidth=1.4,label="Observed scrap use")
    if len(f) and f.scrap_use_requirement_forecast_kt.notna().any():
        ax4.plot(f.year,f.scrap_use_requirement_forecast_kt/1000,linestyle="--",linewidth=1.7,label="Forecast scrap use requirement"); ax4.plot(f.year,f.domestic_scrap_gap_forecast_kt/1000,linewidth=1.5,label="Forecast gap"); ax4.axhline(0,linewidth=.8)
    ax4.set_ylabel("Mt"); ax4.set_xlabel("Year"); ax4.set_title("Scrap use requirement and national gap"); ax4.grid(alpha=.12); _legend_if_any_v50(ax4,ncol=3,fontsize=7)
    tick_candidates = list(range(1990, hist_end_local+1, 5)) + [hist_end_local, hist_end_local+1, 2030, forecast_end_local]
    ticks = sorted({int(x) for x in tick_candidates if 1990 <= int(x) <= forecast_end_local})
    ax4.set_xticks(ticks)
    ax4.tick_params(axis="x", labelrotation=35, labelsize=8)
    fig.suptitle(f"{country} | class={s.diagnostic_class} | conditional {100*numeric(s.conditional_scrap_OOS_wape):.1f}% | end-to-end {100*numeric(s.end_to_end_scrap_OOS_wape):.1f}%",fontsize=12)
    fig.subplots_adjust(left=.08,right=.98,bottom=.08,top=.93)

    fig2=plt.figure(figsize=(12.4,8.5)); gs2=fig2.add_gridspec(2,2,hspace=.28,wspace=.24); kax=fig2.add_subplot(gs2[0,0]); cax=fig2.add_subplot(gs2[0,1]); gax=fig2.add_subplot(gs2[1,0]); tax=fig2.add_subplot(gs2[1,1])
    cg=full_components[full_components.country.astype(str)==country].sort_values("effective_mode"); total=np.zeros(N_LAGS,float)
    for _,r in cg.iterrows():
        j=int(r.effective_mode)-1
        if j<len(model_map[country]["beta"]):
            comp=model_map[country]["beta"][j]*model_map[country]["kernels"][j]; total+=comp; kax.plot(LAGS,comp,linewidth=1.5,label=f"M{j+1}: beta={numeric(r.beta):.2f}, centroid={numeric(r.discrete_centroid_years):.1f}y")
    if total.sum()>0: kax.plot(LAGS,total,linewidth=2.3,label="Combined h(lag)")
    else: kax.text(.5,.5,"No material delayed mode",transform=kax.transAxes,ha="center",va="center")
    kax.set_xlabel("Lag / age (years, including same-year lag 0)"); kax.set_ylabel("Response weight"); kax.set_title("Effective release-age response"); kax.grid(alpha=.12); _legend_if_any_v50(kax,fontsize=7)
    if len(f): cax.plot(f.year,100*f.historical_TSU_coverage_of_delayed_response,marker="o",markersize=1.8,markeredgewidth=.30,linewidth=1.35); cax.set_ylim(0,105)
    cax.set_xlabel("Forecast year"); cax.set_ylabel("Historical TSU coverage (%)"); cax.set_title("How much delayed response is already fixed?"); cax.grid(alpha=.12)
    if len(f) and f.domestic_scrap_gap_forecast_kt.notna().any(): gax.bar(f.year,f.domestic_scrap_gap_forecast_kt/1000); gax.axhline(0,linewidth=.8); gax.set_ylabel("Gap (Mt)")
    gax.set_xlabel("Year"); gax.set_title("Projected national scrap gap"); gax.grid(axis="y",alpha=.12)
    tax.axis("off")
    lines=[f"Diagnostic class: {s.diagnostic_class}",f"Production method: {s.selected_production_method}",f"TSU method: {s.selected_tsu_method}",f"Production OOS WAPE: {100*numeric(s.selected_production_OOS_wape):.2f}%",f"TSU OOS WAPE: {100*numeric(s.selected_TSU_OOS_wape):.2f}%",f"Conditional scrap OOS: {100*numeric(s.conditional_scrap_OOS_wape):.2f}%",f"End-to-end scrap OOS: {100*numeric(s.end_to_end_scrap_OOS_wape):.2f}%",f"Scrap persistence OOS: {100*numeric(s.scrap_persistence_OOS_wape):.2f}%","",f"Capacity quality: {s.absolute_capacity_quality}",f"EAF quality: {s.eaf_quality}; BOF quality: {s.bof_quality}",f"TSU/Q stability gate: {bool(s.ratio_gate_pass_asof_2019)}","","Operational upstream policy is fixed across countries.","Alternative methods are diagnostic benchmarks only.","2020-2024 is retrospective final OOS.","Future capacity is carried forward only when no later value is available."]
    tax.text(.01,.99,"\n".join(lines),va="top",ha="left",family="monospace",fontsize=8.6); tax.set_title("Upstream and validation summary")
    fig2.suptitle(f"{country}: model mechanism and forecastability",fontsize=12); fig2.subplots_adjust(left=.08,right=.98,bottom=.08,top=.92)
    return [fig,fig2]


def _write_country_pdf_v62(path:Path,countries:list[str],master:pd.DataFrame,summary:pd.DataFrame,validation:dict[str,Any],conditional:pd.DataFrame,e2e:pd.DataFrame,full_fit:pd.DataFrame,full_components:pd.DataFrame,full_curves:pd.DataFrame,model_map:dict[str,Any],future:pd.DataFrame)->None:
    with PdfPages(path) as pdf:
        for c in countries:
            for fig in _country_report_pages_v62(c,master,summary,validation,conditional,e2e,full_fit,full_components,full_curves,model_map,future):
                pdf.savefig(fig,bbox_inches="tight"); plt.close(fig)


def _self_test_v62()->None:
    toy=pd.DataFrame({
        "country":["A"]*11,"year":list(range(2015,2026)),
        "Q":[100,102,104,106,108,110,108,109,110,111,np.nan],
        "TSU":[90,91,93,94,96,98,98,99,100,101,np.nan],"G":[40]*10+[np.nan],
        "eaf_capacity":[80,82,84,86,88,90,92,94,96,98,100],"bof_capacity":[50]*11,
        "eaf_production_actual":[60,61,63,64,66,68,68,69,70,71,np.nan],"bof_production_actual":[40]*10+[np.nan],
        "route_other_production_actual":[0]*11,
    })
    for m in PRODUCTION_METHODS_V62:
        z=_forecast_production_path_v62(toy,"A",2024,[2025,2030,2035],5,m); assert len(z)==3 and np.isfinite(z.Q_forecast_kt).all()
    zp=_forecast_production_path_v62(toy,"A",2024,[2025],5,"production_persistence")
    assert np.isfinite(zp.eaf_production_forecast_kt.iloc[0]) and np.isfinite(zp.bof_production_forecast_kt.iloc[0])
    q=_forecast_production_path_v62(toy,"A",2024,[2025,2026],5,"capacity_delta_anchored")
    for m in TSU_METHODS_V62:
        z=_forecast_tsu_path_v62(toy,"A",2024,q,5,m); assert len(z)==2 and np.isfinite(z.TSU_forecast_kt).all()


def parse_args_v60()->argparse.Namespace:
    p=argparse.ArgumentParser(description="Integrated fixed-upstream steel-scrap forecast with rolling validation, RAS trade and Cu diagnostics")
    p.add_argument("--input-pickle",help="scrap_stock_core.pkl; defaults to stable core")
    p.add_argument("--capacity-panel",help="legacy country panel used for historical production; default is previous centered5 panel")
    p.add_argument("--gem-capacity-csv",help="authoritative GEM June 2026 extracted capacity CSV; place beside script by default")
    p.add_argument("--output-dir")
    p.add_argument("--workers",type=int,default=max(1,min(6,(os.cpu_count() or 2)//2)))
    p.add_argument("--recent-window",type=int,default=DEFAULT_RECENT_WINDOW)
    p.add_argument("--forecast-end",type=int,default=DEFAULT_FORECAST_END_V62)
    p.add_argument("--tsu-sensitivity",type=float,default=TSU_SENSITIVITY_DEFAULT)
    p.add_argument("--baci-dir",help="optional BACI_ton directory containing BACI_4digits_YEAR.pk; auto-resolved if omitted")
    p.add_argument("--cu-csv",help="optional explicit country Cu CSV; Panasiuk-2022 literature anchors remain fallback and unknowns remain unknown")
    p.add_argument("--coordinates",help="optional ITN_pos pickle or country coordinate CSV for trade maps")
    p.add_argument("--skip-trade",action="store_true",help="skip BACI/RAS/Cu downstream module")
    p.add_argument("--quick",action="store_true")
    p.add_argument("--no-fit-cache",action="store_true")
    p.add_argument("--rebuild-fits",action="store_true")
    p.add_argument("--exclude-tsu-identity-fail",action="store_true")
    return p.parse_args()



# =============================================================================
# V64 ROLLING-ORIGIN VALIDATION LAYER
# =============================================================================
# This layer does not change the fitted scrap mechanism or the fixed V63
# upstream policy.  It evaluates the whole forecasting chain repeatedly at
# historical origins.  The 2015-2019 fold remains a diagnostic confirmatory
# fold, but PRIMARY PAPER APPLICABILITY is determined only from the untouched
# 2020-2024 final OOS fold.  Structural K selection is leakage-safe:
#   2010-14: cold-start choice from pre-2010 training fit + simplicity
#   2015-19: K chosen from the already-observed 2010-14 holdout
#   2020-24: K chosen from pooled 2010-14 + 2015-19 primary CV (V51 rule)
# Thus no evaluation fold is used to choose its own K.

ROLLING_FOLDS_V64 = [
    ("2010-2014", 2009, 2010, 2014, "cold_start"),
    ("2015-2019", 2014, 2015, 2019, "confirmatory"),
    ("2020-2024", 2019, 2020, 2024, "confirmatory"),
]
ROLLING_STRUCTURAL_WAPE_LIMIT_V64 = 0.20
ROLLING_PRIMARY_E2E_LIMIT_V64 = 0.20
# Retained only as a legacy diagnostic comparator; no longer the primary domain.
ROLLING_LEGACY_E2E_LIMIT_V64 = 0.15
# Worst-fold behavior remains diagnostic only and does not gate the primary 20/20 domain.
ROLLING_WORST_FOLD_GUARD_V64 = 0.30


def _rolling_structural_selection_v64(validation: dict[str,Any]) -> pd.DataFrame:
    ps=validation["pruned_scores"].copy()
    final_sel=validation["selection"].copy()
    countries=sorted(set(final_sel.country.astype(str)))
    rows=[]
    for c in countries:
        for fold,cutoff,start,end,role in ROLLING_FOLDS_V64:
            z=ps[(ps.country.astype(str)==c)&(ps.cutoff==cutoff)].copy()
            if z.empty: continue
            basis=""
            if cutoff==2009:
                # No earlier OOS fold exists.  Use only pre-origin training data
                # and choose the simplest candidate within 0.5 pp of best fit.
                z=z[np.isfinite(pd.to_numeric(z.train_wape,errors="coerce"))].copy()
                if z.empty: continue
                best=float(z.train_wape.min())
                near=z[z.train_wape<=best+CV_TOL_V51+1e-12].copy()
                near=near.sort_values(["effective_K","nominal_search_K","train_wape"])
                pick=near.iloc[0]
                basis="pre_origin_training_fit_plus_simplicity_cold_start"
                selection_score=numeric(pick.train_wape)
            elif cutoff==2014:
                prior=ps[(ps.country.astype(str)==c)&(ps.cutoff==2009)].copy()
                prior=prior[(pd.to_numeric(prior.holdout_n,errors="coerce")>=COUNTRY_MIN_HOLDOUT_POINTS)&np.isfinite(pd.to_numeric(prior.holdout_wape,errors="coerce"))]
                if prior.empty: continue
                best=float(prior.holdout_wape.min())
                near=prior[prior.holdout_wape<=best+CV_TOL_V51+1e-12].copy()
                near=near.sort_values(["effective_K","nominal_search_K","holdout_wape"])
                nominal=int(near.iloc[0].nominal_search_K)
                cur=z[z.nominal_search_K==nominal]
                if cur.empty: continue
                pick=cur.iloc[0]
                basis="previous_2010_2014_OOS_only"
                selection_score=numeric(near.iloc[0].holdout_wape)
            else:
                fs=final_sel[final_sel.country.astype(str)==c]
                if fs.empty: continue
                nominal=int(fs.iloc[0].selected_nominal_search_K)
                cur=z[z.nominal_search_K==nominal]
                if cur.empty: continue
                pick=cur.iloc[0]
                basis="pooled_prior_2010_2014_and_2015_2019_CV"
                selection_score=numeric(fs.iloc[0].selected_pruned_primary_CV_wape)
            rows.append({
                "country":c,"fold":fold,"fold_role":role,"origin":cutoff,
                "start_year":start,"end_year":end,
                "selected_nominal_search_K":int(pick.nominal_search_K),
                "selected_effective_K_at_origin":int(pick.effective_K),
                "selection_basis":basis,"selection_score":selection_score,
            })
    return pd.DataFrame(rows)


def _model_from_pruned_candidate_v64(country:str, cutoff:int, nominal:int, validation:dict[str,Any])->dict[str,Any]|None:
    ps=validation["pruned_scores"]
    comps=validation["components"]
    z=ps[(ps.country.astype(str)==str(country))&(ps.cutoff==int(cutoff))&(ps.nominal_search_K==int(nominal))]
    if z.empty: return None
    alpha=numeric(z.iloc[0].pruned_alpha_production)
    cg=comps[(comps.country.astype(str)==str(country))&(comps.cutoff==int(cutoff))&(comps.nominal_search_K==int(nominal))].sort_values("effective_mode")
    h=np.zeros(N_LAGS,float)
    for _,r in cg.iterrows():
        H=lognormal_kernel(numeric(r.continuous_mean_parameter_years),numeric(r.continuous_std_parameter_years))
        h += numeric(r.beta)*H
    return {"alpha":alpha,"h":h,"effective_K":int(z.iloc[0].effective_K),"nominal_K":int(nominal)}


def _rolling_scrap_predictions_v64(
    master:pd.DataFrame, validation:dict[str,Any], prod_bt:pd.DataFrame, tsu_bt:pd.DataFrame,
    rolling_sel:pd.DataFrame,
)->pd.DataFrame:
    rows=[]
    pred_struct=validation["predictions"]
    fold_hist=validation["fold_objects"]
    for sr in rolling_sel.itertuples(index=False):
        c=str(sr.country); cutoff=int(sr.origin); start=int(sr.start_year); end=int(sr.end_year); fold=str(sr.fold)
        K=int(sr.selected_nominal_search_K)
        model=_model_from_pruned_candidate_v64(c,cutoff,K,validation)
        if model is None or cutoff not in fold_hist or c not in fold_hist[cutoff]["histories"]: continue
        # Conditional structural prediction uses realized Q and historical/reconstructed TSU.
        cp=pred_struct[(pred_struct.country.astype(str)==c)&(pred_struct.cutoff==cutoff)&(pred_struct.nominal_search_K==K)&pred_struct.year.between(start,end)].copy()
        cmap={int(r.year):(numeric(r.observed_G_kt),numeric(r.predicted_G_kt),numeric(r.unanchored_predicted_G_kt)) for r in cp.itertuples(index=False)}
        adjustment, applied, anchor_obs, anchor_fit = _candidate_origin_diagnostic_v153(pred_struct,c,cutoff,K)
        # Fixed operational upstream policy only; alternatives stay diagnostic elsewhere.
        q=prod_bt[(prod_bt.country.astype(str)==c)&(prod_bt.fold.str.contains(str(start),regex=False))&(prod_bt.model==FIXED_PRODUCTION_METHOD_V63)].copy()
        if q.empty:
            # robust exact match fallback
            q=prod_bt[(prod_bt.country.astype(str)==c)&(prod_bt.origin==cutoff)&(prod_bt.model==FIXED_PRODUCTION_METHOD_V63)].copy()
        t=tsu_bt[(tsu_bt.country.astype(str)==c)&(tsu_bt.origin==cutoff)&(tsu_bt.model==FIXED_TSU_METHOD_V63)].copy()
        qmap={int(r.year):(numeric(r.actual_Q_kt),numeric(r.predicted_Q_kt)) for r in q.itertuples(index=False) if start<=int(r.year)<=end}
        tmap={int(r.year):(numeric(r.actual_TSU_kt),numeric(r.predicted_TSU_kt)) for r in t.itertuples(index=False) if start<=int(r.year)<=end}
        hhist=fold_hist[cutoff]["histories"][c].set_index("year")
        hist_tsu=pd.to_numeric(hhist["tsu_model_input_kt"],errors="coerce").to_dict()
        forecast_tsu={y:tmap[y][1] for y in tmap if math.isfinite(tmap[y][1])}
        actual_master=master[master.country.astype(str)==c].set_index("year")
        # Persistence benchmark is frozen at the last pre-fold observed G.
        g0=math.nan
        pre=master[(master.country.astype(str)==c)&(master.year<=cutoff)].sort_values("year")
        if len(pre):
            vals=pd.to_numeric(pre.G,errors="coerce").dropna()
            if len(vals): g0=float(vals.iloc[-1])
        for y in range(start,end+1):
            aq,qp=qmap.get(y,(math.nan,math.nan)); at,tp=tmap.get(y,(math.nan,math.nan))
            actualG=numeric(actual_master.loc[y,"G"]) if y in actual_master.index else math.nan
            cond_actual,cond_pred,cond_raw=cmap.get(y,(actualG,math.nan,math.nan))
            e2e=math.nan
            if math.isfinite(qp):
                delayed=0.0; ok=True
                for lag,w in zip(LAGS.astype(int), np.asarray(model["h"], float)):
                    yy=y-lag
                    tv=hist_tsu.get(yy,math.nan) if yy<=cutoff else forecast_tsu.get(yy,math.nan)
                    if not math.isfinite(tv): ok=False; break
                    delayed += float(w)*float(tv)
                if ok: e2e=model["alpha"]*qp+delayed
            e2e_raw=e2e
            e2e=float(e2e_raw)
            rows.append({
                "country":c,"fold":fold,"fold_role":str(sr.fold_role),"origin":cutoff,"year":y,
                "selected_nominal_search_K":K,"selected_effective_K_at_origin":int(sr.selected_effective_K_at_origin),
                "selection_basis":str(sr.selection_basis),
                "actual_Q_kt":aq,"Q_forecast_kt":qp,"actual_TSU_kt":at,"TSU_forecast_kt":tp,
                "actual_G_kt":actualG,"conditional_G_forecast_kt":cond_pred,
                "end_to_end_G_forecast_kt":e2e,"scrap_persistence_forecast_kt":g0,
                "unanchored_conditional_G_forecast_kt":cond_raw,
                "unanchored_end_to_end_G_forecast_kt":e2e_raw,
                "forecast_anchor_adjustment_kt":adjustment,"forecast_anchor_applied":applied,
                "forecast_anchor_observed_G_kt":anchor_obs,"forecast_anchor_model_G_kt":anchor_fit,
                "forecast_anchor_year":cutoff,
            })
    return pd.DataFrame(rows)


def _hybrid_publication_QA_v154(annual, countries, conditional, e2e, future, outdir):
    final = annual.loc[annual.fold.eq("2020-2024")].copy()
    for table, field in [(conditional,"conditional_G_forecast_kt"),(e2e,"end_to_end_G_forecast_kt")]:
        ref = final.set_index(["country","year"])[field]
        got = table.set_index(["country","year"])[field]
        ref = ref[np.isfinite(ref)].sort_index(); got = got[np.isfinite(got)].sort_index()
        if not ref.index.equals(got.index) or not np.allclose(ref,got,rtol=1e-8,atol=1e-5):
            raise RuntimeError(f"Final and rolling validation disagree: {field}")
    if annual.forecast_anchor_applied.any() or not (annual.forecast_anchor_adjustment_kt == 0).all():
        raise RuntimeError("V154 historical validation must remain direct")
    for k in ("conditional","end_to_end"):
        if not np.allclose(annual[k+"_G_forecast_kt"], annual["unanchored_"+k+"_G_forecast_kt"], equal_nan=True):
            raise RuntimeError(f"Non-direct validation prediction: {k}")
    raw = future.prompt_component_kt + future.delayed_component_kt
    residual = future.forecast_anchor_observed_G_kt - future.forecast_anchor_model_G_kt
    valid = np.isfinite(residual)
    if not future.forecast_anchor_mode.eq("exact_last_observation_level").all():
        raise RuntimeError("V154 requires anchored operational projections")
    if not np.array_equal(future.forecast_anchor_applied.to_numpy(bool), valid.to_numpy(bool)):
        raise RuntimeError("Future anchor availability mismatch")
    if not np.allclose(future.forecast_anchor_adjustment_kt, residual.where(valid, 0.0)):
        raise RuntimeError("Future adjustment is not the final reconstruction residual")
    if not np.allclose(future.unanchored_scrap_generation_forecast_kt, raw, equal_nan=True):
        raise RuntimeError("Structural generation is not prompt plus delayed components")
    if not np.allclose(future.scrap_generation_forecast_kt, np.maximum(0, raw + future.forecast_anchor_adjustment_kt), equal_nan=True):
        raise RuntimeError("Future generation does not match the anchored scenario")
    keep = set(countries.loc[countries.validated_20pct,"country"].astype(str))
    totals = countries.latest_G_kt.sum()
    rows = []
    for fold, z in annual.groupby("fold"):
        for label, sub in [("all",z),("retained",z[z.country.isin(keep)])]:
            residual = sub.forecast_anchor_observed_G_kt-sub.forecast_anchor_model_G_kt
            rec={"fold":fold,"scope":label,"n_countries":sub.country.nunique(),"n_rows":len(sub),
                 "generation_policy":"direct_validation_anchored_projection",
                 "n_origin_residuals_missing":int(sub.loc[~np.isfinite(residual),"country"].nunique())}
            for k in ("conditional","end_to_end"):
                direct=sub[k+"_G_forecast_kt"]
                rec[k+"_direct_wape_pct"]=100*_wape_arrays_v64(sub.actual_G_kt,direct)
                # Diagnostic counterfactual only, on identical selected models and rows.
                rec[k+"_hypothetical_anchored_same_model_wape_pct"]=100*_wape_arrays_v64(sub.actual_G_kt,np.maximum(0,direct+residual.fillna(0)))
            rec["persistence_wape_pct"]=100*_wape_arrays_v64(sub.actual_G_kt,sub.scrap_persistence_forecast_kt)
            rows.append(rec)
    pd.DataFrame(rows).to_csv(outdir/"QA_hybrid_validation_summary.csv",index=False)
    z=future[(future.year==2035)&future.country.isin(keep)].copy()
    z["balance_kt"]=z.scrap_generation_forecast_kt-z.scrap_use_requirement_forecast_kt
    if set(z.country)!=keep or z[["scrap_generation_forecast_kt","scrap_use_requirement_forecast_kt"]].isna().any().any():
        raise RuntimeError("Incomplete 2035 forecasts for retained domain")
    z["direct_balance_kt"] = z.unanchored_scrap_generation_forecast_kt-z.scrap_use_requirement_forecast_kt
    z.sort_values("balance_kt").to_csv(outdir/"QA_hybrid_2035_country_results.csv",index=False)
    sensitivity = future.copy()
    sensitivity["anchored_minus_direct_kt"] = sensitivity.scrap_generation_forecast_kt-sensitivity.unanchored_scrap_generation_forecast_kt
    sensitivity["retained"] = sensitivity.country.isin(keep)
    sensitivity.to_csv(outdir/"QA_hybrid_projection_sensitivity.csv",index=False)
    summary={"generation_policy":"direct_validation_anchored_projection","n_modeled":len(countries),"n_retained":len(keep),"retained_countries":sorted(keep),
             "coverage_pct":100*float(countries.loc[countries.country.isin(keep),"latest_G_kt"].sum())/float(totals),
             "generation_2035_Mt":float(z.scrap_generation_forecast_kt.sum()/1000),
             "requirement_2035_Mt":float(z.scrap_use_requirement_forecast_kt.sum()/1000),
             "net_shortage_2035_Mt":float(-z.balance_kt.sum()/1000),
             "direct_generation_2035_Mt":float(z.unanchored_scrap_generation_forecast_kt.sum()/1000),
             "direct_net_shortage_2035_Mt":float(-z.direct_balance_kt.sum()/1000),
             "missing_future_anchor_countries":sorted(future.loc[~future.forecast_anchor_applied,"country"].unique().tolist())}
    (outdir/"QA_hybrid_manuscript_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("[HYBRID GENERATION QA]",summary)


def _wape_arrays_v64(actual:pd.Series,pred:pd.Series)->float:
    a=pd.to_numeric(actual,errors="coerce").to_numpy(float); p=pd.to_numeric(pred,errors="coerce").to_numpy(float)
    m=np.isfinite(a)&np.isfinite(p)
    if not m.any(): return math.nan
    den=float(np.abs(a[m]).sum())
    return float(np.abs(a[m]-p[m]).sum()/den) if den>1e-12 else math.nan


def _rolling_validation_summaries_v64(annual:pd.DataFrame, master:pd.DataFrame, hist_end:int)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Summarize rolling validation with 2020-2024 as the PRIMARY applicability window.

    Compatibility policy
    --------------------
    Existing downstream readers expect columns named ``confirmatory_*`` and the
    flags ``validated_20pct`` / ``expanded_20pct``.  Those names are therefore
    retained, but from this version onward ``confirmatory_*`` is a compatibility
    alias for the untouched 2020-2024 final-OOS metric used by the paper.

    The former pooled 2015-2019 + 2020-2024 confirmatory metrics are NOT lost:
    they are exported explicitly as ``pooled_confirmatory_*`` diagnostics.
    This lets older analyses be reproduced while ensuring every publication-
    domain consumer that already reads ``confirmatory_*`` automatically uses
    the new 2020-2024-only definition.
    """
    if annual.empty: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    metrics={
        "production_wape":("actual_Q_kt","Q_forecast_kt"),
        "TSU_wape":("actual_TSU_kt","TSU_forecast_kt"),
        "conditional_scrap_wape":("actual_G_kt","conditional_G_forecast_kt"),
        "end_to_end_scrap_wape":("actual_G_kt","end_to_end_G_forecast_kt"),
        "scrap_persistence_wape":("actual_G_kt","scrap_persistence_forecast_kt"),
    }

    # Fold table is unchanged in schema and retains all three chronological folds.
    fold_rows=[]
    for (c,f,role),g in annual.groupby(["country","fold","fold_role"],sort=True):
        r={"country":c,"fold":f,"fold_role":role,"n_years":int(g.year.nunique())}
        for name,(a,p) in metrics.items(): r[name]=_wape_arrays_v64(g[a],g[p])
        fold_rows.append(r)
    folds=pd.DataFrame(fold_rows)

    latest=(master[(master.year==hist_end)&master.country.isin(annual.country.unique())][["country","G"]]
            .rename(columns={"G":"latest_G_kt"}).drop_duplicates("country"))

    country_rows=[]
    for c,g in annual.groupby("country",sort=True):
        r={"country":c,"primary_validation_window":"2020-2024"}

        # All-fold metrics remain unchanged.
        z_all=g.copy()
        for name,(a,p) in metrics.items():
            r[f"all3_{name}"]=_wape_arrays_v64(z_all[a],z_all[p]) if len(z_all) else math.nan

        # Preserve the old pooled-confirmatory values under explicit new names.
        z_pool=g[g.fold_role.eq("confirmatory")].copy()
        for name,(a,p) in metrics.items():
            r[f"pooled_confirmatory_{name}"]=_wape_arrays_v64(z_pool[a],z_pool[p]) if len(z_pool) else math.nan

        # PRIMARY publication applicability: untouched 2020-2024 final OOS only.
        z_final=g[g.fold.eq("2020-2024")].copy()
        if z_final.empty:
            z_final=g[g.year.between(2020,2024)].copy()
        for name,(a,p) in metrics.items():
            value=_wape_arrays_v64(z_final[a],z_final[p]) if len(z_final) else math.nan
            r[f"final_2020_2024_{name}"]=value
            # Backward-compatible alias used by existing figure/trade code.
            r[f"confirmatory_{name}"]=value

        # Fold-to-fold diagnostics stay exactly that: diagnostics, not gates.
        fg=folds[folds.country.astype(str)==str(c)].copy()
        conf=fg[fg.fold_role=="confirmatory"]
        for met in ["conditional_scrap_wape","end_to_end_scrap_wape","production_wape","TSU_wape"]:
            vals=pd.to_numeric(conf[met],errors="coerce").dropna().to_numpy(float)
            r[f"confirmatory_worst_{met}"]=float(np.max(vals)) if len(vals) else math.nan
            r[f"confirmatory_sd_{met}"]=float(np.std(vals,ddof=1)) if len(vals)>=2 else 0.0 if len(vals)==1 else math.nan
        country_rows.append(r)

    countries=pd.DataFrame(country_rows).merge(latest,on="country",how="left")

    # Primary and compatibility flags all key off the same 2020-2024 metrics.
    countries["e2e_le_15pct"]=countries.confirmatory_end_to_end_scrap_wape<=ROLLING_LEGACY_E2E_LIMIT_V64
    countries["e2e_le_20pct"]=countries.confirmatory_end_to_end_scrap_wape<=ROLLING_PRIMARY_E2E_LIMIT_V64
    countries["conditional_le_20pct"]=countries.confirmatory_conditional_scrap_wape<=ROLLING_STRUCTURAL_WAPE_LIMIT_V64
    countries["worst_fold_guard_pass"]=countries.confirmatory_worst_end_to_end_scrap_wape<=ROLLING_WORST_FOLD_GUARD_V64

    # Canonical paper/domain rule: BOTH 2020-2024 conditional and E2E WAPE <=20%.
    # The worst-fold guard and pooled-confirmatory history remain diagnostics only.
    countries["validated_20pct"]=(countries.e2e_le_20pct & countries.conditional_le_20pct)
    # Paper-facing aliases: validation is organized as Null model -> End-to-end -> Trade.
    countries["null_model_wape"]=countries.confirmatory_scrap_persistence_wape
    countries["end_to_end_wape"]=countries.confirmatory_end_to_end_scrap_wape
    countries["expanded_20pct"]=countries["validated_20pct"]

    # Legacy comparator retained for old downstream readers.  The 15% E2E and
    # 20% conditional parts now use 2020-2024; its historical worst-fold guard
    # is intentionally retained because this column is legacy-only.
    countries["validated_15pct"]=(countries.e2e_le_15pct & countries.worst_fold_guard_pass)

    # Preserve the exact legacy column ordering first, then append the new audit
    # columns. This avoids breaking readers that display or compare CSV schemas
    # positionally even though all official downstream code addresses by name.
    _legacy_cols=["country"]
    _legacy_cols += [f"all3_{name}" for name in metrics]
    _legacy_cols += [f"confirmatory_{name}" for name in metrics]
    for met in ["conditional_scrap_wape","end_to_end_scrap_wape","production_wape","TSU_wape"]:
        _legacy_cols += [f"confirmatory_worst_{met}",f"confirmatory_sd_{met}"]
    _legacy_cols += ["latest_G_kt","e2e_le_15pct","e2e_le_20pct","conditional_le_20pct",
                     "worst_fold_guard_pass","validated_20pct","expanded_20pct","validated_15pct"]
    _audit_cols=["primary_validation_window"]
    _audit_cols += [f"pooled_confirmatory_{name}" for name in metrics]
    _audit_cols += [f"final_2020_2024_{name}" for name in metrics]
    _remaining=[c for c in countries.columns if c not in _legacy_cols and c not in _audit_cols]
    countries=countries[[c for c in _legacy_cols if c in countries.columns] +
                        [c for c in _audit_cols if c in countries.columns] + _remaining]
    countries=countries.sort_values(["latest_G_kt","country"],ascending=[False,True])

    # Threshold/coverage table keeps its exact schema. Because the compatibility
    # ``confirmatory_*`` columns above now equal final-2020-2024 metrics, every
    # existing reader automatically gets the new publication criterion.
    total=float(pd.to_numeric(countries.latest_G_kt,errors="coerce").fillna(0).sum())
    core_now=master[master.year==hist_end].copy()
    observed_core_total=float(pd.to_numeric(core_now.G,errors="coerce").dropna().abs().sum()) if "G" in core_now.columns else math.nan
    cov=[]
    thresholds=sorted(set([round(x,2) for x in np.arange(0.05,0.301,0.01)]+[0.15,0.20]))
    for th in thresholds:
        for rule in ("end_to_end_only","structural_plus_end_to_end"):
            m=pd.to_numeric(countries.confirmatory_end_to_end_scrap_wape,errors="coerce")<=th
            if rule=="structural_plus_end_to_end":
                m=m & (pd.to_numeric(countries.confirmatory_conditional_scrap_wape,errors="coerce")<=ROLLING_STRUCTURAL_WAPE_LIMIT_V64)
            scrap=float(pd.to_numeric(countries.loc[m,"latest_G_kt"],errors="coerce").fillna(0).sum())
            cov.append({"threshold":th,"threshold_percent":100*th,"rule":rule,"n_countries":int(m.sum()),
                        "scrap_kt":scrap,"modeled_scrap_share":scrap/total if total>1e-12 else math.nan,
                        "observed_core_scrap_share":scrap/observed_core_total if math.isfinite(observed_core_total) and observed_core_total>1e-12 else math.nan})
    coverage=pd.DataFrame(cov)
    return folds,countries,coverage


def _plot_rolling_validation_v64(build:Path, folds:pd.DataFrame, countries:pd.DataFrame)->None:
    if folds.empty or countries.empty: return
    order=countries.country.astype(str).tolist()
    fold_order=["2010-2014","2015-2019","2020-2024"]
    mat=np.full((len(order),len(fold_order)),np.nan)
    for i,c in enumerate(order):
        z=folds[folds.country.astype(str)==c].set_index("fold")
        for j,f in enumerate(fold_order):
            if f in z.index: mat[i,j]=100*numeric(z.loc[f,"end_to_end_scrap_wape"])
    fig,axs=plt.subplots(1,2,figsize=(13.2,max(7.0,0.25*len(order)+2.0)),gridspec_kw={"width_ratios":[1.05,1.0]})
    im=axs[0].imshow(mat,aspect="auto",vmin=0,vmax=30)
    axs[0].set_xticks(range(len(fold_order)),fold_order); axs[0].set_yticks(range(len(order)),order,fontsize=7)
    axs[0].set_title("End-to-end WAPE by rolling-origin fold")
    cb=fig.colorbar(im,ax=axs[0],fraction=.045,pad=.03); cb.set_label("WAPE (%)")
    # Primary 2020-2024 final-OOS structural vs deployable error.
    x=100*pd.to_numeric(countries.confirmatory_conditional_scrap_wape,errors="coerce")
    y=100*pd.to_numeric(countries.confirmatory_end_to_end_scrap_wape,errors="coerce")
    s=np.clip(pd.to_numeric(countries.latest_G_kt,errors="coerce").fillna(0).to_numpy(float)/250,18,260)
    axs[1].scatter(x,y,s=s,alpha=.58,linewidth=.35)
    axs[1].axvline(20,linestyle="--",linewidth=.9,label="Conditional 20%")
    axs[1].axhline(20,linestyle="--",linewidth=.9,label="End-to-end 20%")
    top=countries.head(12)
    for _,r in top.iterrows():
        xx=100*numeric(r.confirmatory_conditional_scrap_wape); yy=100*numeric(r.confirmatory_end_to_end_scrap_wape)
        if math.isfinite(xx) and math.isfinite(yy): axs[1].annotate(str(r.country),(xx,yy),xytext=(3,3),textcoords="offset points",fontsize=7)
    axs[1].set_xlabel("2020–2024 conditional WAPE (%)"); axs[1].set_ylabel("2020–2024 end-to-end WAPE (%)")
    axs[1].set_title("Structural validity vs deployable forecast")
    axs[1].grid(alpha=.13); axs[1].legend(fontsize=8,loc="upper left")
    fig.suptitle("Rolling-origin diagnostics with 2020–2024 final OOS defining applicability",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97)); fig.savefig(build/"50_rolling_origin_validation.png",dpi=240,bbox_inches="tight"); plt.close(fig)


def _plot_threshold_coverage_v64(build:Path, coverage:pd.DataFrame)->None:
    if coverage.empty: return
    fig,axs=plt.subplots(1,2,figsize=(11.4,4.4))
    for rule,label in [("end_to_end_only","End-to-end only"),("structural_plus_end_to_end","Conditional ≤20% + end-to-end")]:
        g=coverage[coverage.rule==rule].sort_values("threshold_percent")
        axs[0].plot(g.threshold_percent,100*g.modeled_scrap_share,marker="o",markersize=2.2,linewidth=1.35,label=label)
        axs[1].plot(g.threshold_percent,g.n_countries,marker="o",markersize=2.2,linewidth=1.35,label=label)
    for ax in axs:
        ax.axvline(20,linestyle="--",linewidth=1.0,label="Primary 20% cutoff")
        ax.grid(alpha=.14); ax.set_xlabel("End-to-end WAPE threshold (%)")
    axs[0].set_ylabel("2024 modeled scrap covered (%)"); axs[0].set_ylim(0,102); axs[0].set_title("Production-weighted applicability")
    axs[1].set_ylabel("Countries covered"); axs[1].set_title("Country coverage")
    axs[0].legend(fontsize=8,loc="lower right")
    fig.suptitle("2020–2024 final-OOS applicability sensitivity to the error cutoff",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.95)); fig.savefig(build/"51_error_threshold_coverage.png",dpi=240,bbox_inches="tight"); plt.close(fig)



# =============================================================================
# V72 DOWNSTREAM TRADE + Cu QUALITY LAYER
# =============================================================================
# The stock-release model, fixed V63 upstream equations, and V64 rolling-origin
# applicability rule are unchanged.  Future trade is a downstream CONDITIONAL
# network projection.  The physical model predicts only each country's net scrap
# balance g = use - generation; it does not independently predict gross imports
# and gross exports.  Therefore the future bilateral matrix minimizes generalized
# KL divergence from the recent BACI HS7204 prior subject ONLY to
#
#       imports_i - exports_i = g_i.
#
# This retains the minimum-change / relative-entropy interpretation of IPFP/RAS
# without imposing the former import-only/export-only margins.  Countries may
# import and export simultaneously.  Unconstrained external BACI country nodes absorb the
# modeled-domain aggregate net balance without external target optimization.

TRADE_HS4_V68 = "7204"
BACI_SCALE_V68 = 0.001  # BACI_ton is in tonnes; report/model units are kt.
BACI_RECENT_WINDOW_V68 = 5
REST_OF_WORLD_V65 = "Rest of world"

# Net-balance minimum-generalized-KL numerical controls.
KL_COORD_MAX_SWEEPS_V72 = 20000
KL_ABS_TOL_V72 = 1e-7
KL_REL_TOL_V72 = 1e-10
KL_PRIOR_FLOOR_RELATIVE_V72 = 1e-9
KL_SOLVER_MATRIX_AGREEMENT_V72 = 1e-7
KL_SOLVER_OBJECTIVE_AGREEMENT_V72 = 1e-8
TRADE_MAP_FLOW_COVERAGE_V65 = 0.90
TRADE_MAP_MAX_EDGES_V65 = 100
UNKNOWN_CU_EDGE_COLOR_V65 = "#7f7f7f"

# Literature Cu anchors used by the downstream quality-exposure layer.
# Panasiuk et al. (2022), Supporting Information Table S2 medians, wt.% Cu.
# The Netherlands sample is used as the paper's representative Western-Europe
# cluster anchor and is therefore assigned to Netherlands, Germany, Belgium,
# France, and the United Kingdom. Unknown countries are deliberately NOT imputed.
PANASIUK_EXPLICIT_CU_PCT_V71 = {
    "Japan": 0.320,
    "China": 0.080,
    "Vietnam": 0.090,
    "Ukraine": 0.170,
    "Netherlands": 0.290,
    "Germany": 0.290,
    "Belgium": 0.290,
    "France": 0.290,
    "United Kingdom": 0.290,
}


def _canon_country_scalar_v68(x: Any) -> str:
    """Canonicalize BACI country names BEFORE calculating national balances.

    Some BACI sources mix proper UTF-8 names with mojibake aliases, notably
    Türkiye/TÃ¼rkiye, Curaçao/CuraÃ§ao, and Côte d'Ivoire/CÃ´te d'Ivoire.
    Without this repair, an unmodeled alias of a modeled country is given a
    free external balance and destroys the intended country-level constraint.
    """
    if x is None or pd.isna(x):
        return ""
    name = str(x).strip()
    if any(marker in name for marker in ("Ã", "Â", "â")):
        for codec in ("latin1", "cp1252"):
            try:
                repaired = name.encode(codec).decode("utf-8")
            except UnicodeError:
                continue
            if repaired:
                name = repaired
                break
    return str(_canonical_country_v60(pd.Series([name], dtype="string")).iloc[0]).strip()


def _resolve_baci_dir_v68(explicit: str|None) -> Path|None:
    candidates=[]
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    candidates.extend([
        (SCRIPT_DIR.parent/"save2"/"BACI_ton").resolve(),
        (SCRIPT_DIR/"save2"/"BACI_ton").resolve(),
        (SCRIPT_DIR.parent.parent/"save2"/"BACI_ton").resolve(),
    ])
    for p in candidates:
        if p.is_dir() and any(p.glob("BACI_4digits_*.pk")):
            return p
    return None


def _resolve_coordinate_path_v68(explicit: str|None) -> Path|None:
    candidates=[]
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    candidates.extend([
        (SCRIPT_DIR.parent/"save"/"ITN_pos.txt").resolve(),
        (SCRIPT_DIR/"../save"/"ITN_pos.txt").resolve(),
        (SCRIPT_DIR.parent/"raw_data"/"steel"/"countryCoordinates.csv").resolve(),
        (SCRIPT_DIR/"srcData"/"countryCoordinates.csv").resolve(),
        (SCRIPT_DIR.parent/"srcData"/"countryCoordinates.csv").resolve(),
    ])
    for p in candidates:
        if p.is_file(): return p
    return None


def _available_baci_years_v68(baci_dir:Path, max_year:int|None=None)->list[int]:
    ys=[]
    for p in baci_dir.glob("BACI_4digits_*.pk"):
        m=re.search(r"(\d{4})",p.stem)
        if m:
            y=int(m.group(1))
            if max_year is None or y<=int(max_year): ys.append(y)
    return sorted(set(ys))


def _hs4_string_v68(x:Any)->str:
    s=str(x).strip()
    try: s=str(int(float(s)))
    except Exception: pass
    return s.zfill(4)[-4:]


def _load_baci_hs7204_year_v68(baci_dir:Path, year:int, scale:float=BACI_SCALE_V68)->pd.DataFrame:
    p=baci_dir/f"BACI_4digits_{int(year)}.pk"
    if not p.is_file(): return pd.DataFrame(columns=["exporter","importer","year","flow_kt"])
    with p.open("rb") as f: obj=pickle.load(f)
    rows=[]
    if isinstance(obj,dict):
        for hs,od in obj.items():
            if _hs4_string_v68(hs)!=TRADE_HS4_V68 or not isinstance(od,dict): continue
            for src,inner in od.items():
                if not isinstance(inner,dict): continue
                s=_canon_country_scalar_v68(src)
                for dst,val in inner.items():
                    d=_canon_country_scalar_v68(dst)
                    try: w=float(val)*float(scale)
                    except Exception: continue
                    if s and d and s!=d and np.isfinite(w) and w>0:
                        rows.append((s,d,int(year),w))
    if not rows: return pd.DataFrame(columns=["exporter","importer","year","flow_kt"])
    z=pd.DataFrame(rows,columns=["exporter","importer","year","flow_kt"])
    return z.groupby(["exporter","importer","year"],as_index=False).flow_kt.sum()


def _recent_baci_prior_v68(baci_dir:Path,hist_end:int,window:int=BACI_RECENT_WINDOW_V68)->tuple[pd.DataFrame,list[int]]:
    available=_available_baci_years_v68(baci_dir,hist_end)
    years=available[-max(1,int(window)):]
    pieces=[]
    for y in years:
        d=_load_baci_hs7204_year_v68(baci_dir,y)
        if len(d): pieces.append(d)
    if not pieces:
        return pd.DataFrame(columns=["exporter","importer","prior_flow_kt"]),years
    d=pd.concat(pieces,ignore_index=True)
    n=max(1,len(set(d.year.astype(int))))
    p=d.groupby(["exporter","importer"],as_index=False).flow_kt.sum()
    p["prior_flow_kt"]=p.flow_kt/float(n)
    return p[["exporter","importer","prior_flow_kt"]].sort_values("prior_flow_kt",ascending=False),years


def _aggregate_prior_to_scope_v68(prior:pd.DataFrame,scope_countries:list[str])->pd.DataFrame:
    allowed=set(map(str,scope_countries))
    rows=[]
    for r in prior.itertuples(index=False):
        s=str(r.exporter) if str(r.exporter) in allowed else REST_OF_WORLD_V65
        d=str(r.importer) if str(r.importer) in allowed else REST_OF_WORLD_V65
        if s==d: continue
        w=numeric(r.prior_flow_kt)
        if np.isfinite(w) and w>0: rows.append((s,d,w))
    if not rows: return pd.DataFrame(columns=["exporter","importer","prior_flow_kt"])
    z=pd.DataFrame(rows,columns=["exporter","importer","prior_flow_kt"])
    return z.groupby(["exporter","importer"],as_index=False).prior_flow_kt.sum()


def _generalized_kl_v72(X:np.ndarray,P:np.ndarray)->float:
    """Generalized KL / I-divergence for non-normalized nonnegative flows."""
    X=np.asarray(X,float); P=np.asarray(P,float)
    mask=(P>0)&(~np.eye(P.shape[0],dtype=bool))
    x=X[mask]; p=P[mask]
    if np.any(x<0) or np.any(~np.isfinite(x)):
        return math.inf
    positive=x>0
    val=float(np.sum(p-x))
    if np.any(positive):
        val += float(np.sum(x[positive]*np.log(x[positive]/p[positive])))
    return val


def _kl_matrix_from_lambda_v72(P:np.ndarray,lam:np.ndarray)->np.ndarray:
    P=np.asarray(P,float); lam=np.asarray(lam,float)
    n=len(lam)
    if P.shape!=(n,n): raise ValueError("KL P/lambda dimension mismatch")
    mask=~np.eye(n,dtype=bool)
    if np.any(P[mask]<=0) or np.any(~np.isfinite(P[mask])):
        raise ValueError("Effective KL prior must be finite and strictly positive off-diagonal")
    logx=np.full_like(P,-np.inf,dtype=float)
    delta=lam[:,None]-lam[None,:]
    logx[mask]=np.log(P[mask])+delta[mask]
    maxlog=float(np.max(logx[mask])); minlog=float(np.min(logx[mask]))
    if maxlog>700:
        raise FloatingPointError(f"KL exponent overflow risk: max log-flow={maxlog:.2f}")
    if minlog<-740:
        raise FloatingPointError(f"KL exponent underflow risk: min log-flow={minlog:.2f}")
    X=np.zeros_like(P,float); X[mask]=np.exp(logx[mask]); np.fill_diagonal(X,0.0)
    return X


def _kl_balance_residual_v72(X:np.ndarray,g:np.ndarray)->np.ndarray:
    """Positive g means required net import: imports - exports = g."""
    return np.asarray(X,float).sum(axis=0)-np.asarray(X,float).sum(axis=1)-np.asarray(g,float)


def _kl_dual_phi_v72(X:np.ndarray,g:np.ndarray,lam:np.ndarray)->float:
    # Additive constant sum(P) is irrelevant for optimization.
    return float(np.sum(X)+np.dot(np.asarray(g,float),np.asarray(lam,float)))


def _kl_coordinate_multiplier_v72(imports:float,exports:float,gap:float)->float:
    """Cancellation-safe positive root of E*y^2 + g*y - I = 0."""
    I=float(imports); E=float(exports); g=float(gap)
    if not (np.isfinite(I) and np.isfinite(E) and np.isfinite(g)):
        raise FloatingPointError("Non-finite KL coordinate state")
    if I<=0 or E<=0:
        raise FloatingPointError("KL coordinate solve requires positive incoming/outgoing support")
    disc=float(np.hypot(g,2.0*np.sqrt(I)*np.sqrt(E)))
    if g>=0:
        denom=disc+g
        if denom<=0: raise FloatingPointError("Invalid KL coordinate denominator")
        y=2.0*I/denom
    else:
        y=(disc-g)/(2.0*E)
    if not np.isfinite(y) or y<=0:
        raise FloatingPointError(f"Invalid KL coordinate multiplier y={y}")
    return float(y)


def _kl_solver_tolerance_v72(g:np.ndarray,abs_tol:float=KL_ABS_TOL_V72,rel_tol:float=KL_REL_TOL_V72)->float:
    return max(float(abs_tol),float(rel_tol)*max(1.0,float(np.max(np.abs(np.asarray(g,float))))))


def _solve_netbalance_kl_coordinate_v72(
    P:np.ndarray,
    g:np.ndarray,
    *,
    order:str="forward",
    initial_lambda:np.ndarray|None=None,
    abs_tol:float=KL_ABS_TOL_V72,
    rel_tol:float=KL_REL_TOL_V72,
    max_sweeps:int=KL_COORD_MAX_SWEEPS_V72,
)->tuple[np.ndarray,np.ndarray,dict[str,Any]]:
    """Exact cyclic coordinate descent on the convex minimum-KL dual."""
    P=np.asarray(P,float); g=np.asarray(g,float); n=len(g)
    if P.shape!=(n,n): raise ValueError("KL P/g dimension mismatch")
    if abs(float(np.sum(g)))>1e-8*max(1.0,float(np.sum(np.abs(g)))):
        raise ValueError("KL net-balance targets must sum to zero including Rest of world")
    lam=np.zeros(n,float) if initial_lambda is None else np.asarray(initial_lambda,float).copy()
    lam-=float(np.mean(lam))
    X=_kl_matrix_from_lambda_v72(P,lam)
    if order=="forward": indices=np.arange(n)
    elif order=="reverse": indices=np.arange(n-1,-1,-1)
    else: raise ValueError("order must be 'forward' or 'reverse'")
    tol=_kl_solver_tolerance_v72(g,abs_tol,rel_tol)
    phi_hist=[_kl_dual_phi_v72(X,g,lam)]
    max_step=0.0; max_drift=0.0; converged=False
    for sweep in range(1,int(max_sweeps)+1):
        for i in indices:
            I=float(np.sum(X[:,i])); E=float(np.sum(X[i,:]))
            y=_kl_coordinate_multiplier_v72(I,E,float(g[i])); delta=float(np.log(y))
            lam[i]+=delta; max_step=max(max_step,abs(delta))
            X[i,:]*=y; X[:,i]/=y; X[i,i]=0.0
            if not np.all(np.isfinite(X)) or np.any(X<0):
                raise FloatingPointError(f"Non-finite/negative KL flow at sweep {sweep}")
        # Gauge centering changes no lambda differences and hence no X.
        lam-=float(np.mean(lam))
        if sweep%25==0:
            rebuilt=_kl_matrix_from_lambda_v72(P,lam)
            drift=float(np.sum(np.abs(rebuilt-X))/max(np.sum(rebuilt),1.0))
            max_drift=max(max_drift,drift); X=rebuilt
        phi_hist.append(_kl_dual_phi_v72(X,g,lam))
        if float(np.max(np.abs(_kl_balance_residual_v72(X,g))))<=tol:
            converged=True; break
    X=_kl_matrix_from_lambda_v72(P,lam)
    resid=_kl_balance_residual_v72(X,g)
    ph=np.asarray(phi_hist,float)
    if len(ph)>1:
        inc=np.diff(ph); scale=max(1.0,float(np.max(np.abs(ph))))
        monotone=bool(np.max(inc)<=1e-11*scale); max_inc=float(max(0.0,np.max(inc)))
    else:
        monotone=True; max_inc=0.0
    info={
        "converged":bool(converged),"coordinate_sweeps":int(sweep),"tolerance_kt":float(tol),
        "max_abs_balance_residual_kt":float(np.max(np.abs(resid))),
        "coordinate_KL_objective":float(_generalized_kl_v72(X,P)),
        "dual_objective_monotone":monotone,"max_dual_objective_increase":max_inc,
        "max_abs_coordinate_step":float(max_step),"lambda_span":float(np.max(lam)-np.min(lam)),
        "reconstruction_l1_drift":float(max_drift),
    }
    return X,lam,info


def _kl_dual_state_v72(P:np.ndarray,g:np.ndarray,lam:np.ndarray)->tuple[np.ndarray,float,np.ndarray,np.ndarray]:
    X=_kl_matrix_from_lambda_v72(P,lam)
    exports=X.sum(axis=1); imports=X.sum(axis=0)
    grad=exports-imports+np.asarray(g,float)
    n=len(g); H=np.zeros((n,n),float)
    for i in range(n):
        for j in range(i+1,n):
            w=float(X[i,j]+X[j,i])
            H[i,i]+=w; H[j,j]+=w; H[i,j]-=w; H[j,i]-=w
    return X,_kl_dual_phi_v72(X,g,lam),grad,H


def _solve_netbalance_kl_scipy_v72(
    P:np.ndarray,
    g:np.ndarray,
    *,
    abs_tol:float=KL_ABS_TOL_V72,
    rel_tol:float=KL_REL_TOL_V72,
    max_iter:int=5000,
)->tuple[np.ndarray,np.ndarray,dict[str,Any]]:
    """Independent trust-region root solve of the convex-dual KKT equations."""
    P=np.asarray(P,float); g=np.asarray(g,float); n=len(g)
    if n<2: raise ValueError("KL solve requires at least two nodes")
    tol=_kl_solver_tolerance_v72(g,abs_tol,rel_tol)
    def unpack(theta:np.ndarray)->np.ndarray:
        lam=np.zeros(n,float); lam[:-1]=np.asarray(theta,float); return lam
    def fun(theta:np.ndarray)->np.ndarray:
        _,_,grad,_=_kl_dual_state_v72(P,g,unpack(theta)); return grad[:-1]
    def jac(theta:np.ndarray)->np.ndarray:
        _,_,_,H=_kl_dual_state_v72(P,g,unpack(theta)); return H[:-1,:-1]
    res=least_squares(fun,np.zeros(n-1,float),jac=jac,method="trf",xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=int(max_iter),x_scale="jac")
    lam=unpack(np.asarray(res.x,float)); X,phi,grad,H=_kl_dual_state_v72(P,g,lam)
    residual=-grad
    eig=np.linalg.eigvalsh(H[:-1,:-1]); positive=eig[eig>max(1e-14,float(np.max(eig))*1e-15)]
    cond=float(np.max(positive)/np.min(positive)) if len(positive) else math.inf
    max_resid=float(np.max(np.abs(residual)))
    info={
        "converged":bool(max_resid<=5.0*tol),"scipy_success_flag":bool(res.success),
        "scipy_iterations":int(getattr(res,"nfev",0)),"scipy_status":int(getattr(res,"status",-1)),
        "scipy_message":str(getattr(res,"message","")),"tolerance_kt":float(tol),
        "max_abs_balance_residual_kt":max_resid,"scipy_KL_objective":float(_generalized_kl_v72(X,P)),
        "lambda_span_scipy":float(np.max(lam)-np.min(lam)),"reduced_hessian_condition":cond,
        "dual_phi_scipy":float(phi),
    }
    return X,lam,info


def _matrix_relative_l1_v72(A:np.ndarray,B:np.ndarray)->float:
    return float(np.sum(np.abs(np.asarray(A,float)-np.asarray(B,float)))/max(np.sum(np.abs(np.asarray(A,float))),1.0))


def _matrix_relative_max_v72(A:np.ndarray,B:np.ndarray)->float:
    return float(np.max(np.abs(np.asarray(A,float)-np.asarray(B,float)))/max(np.max(np.abs(np.asarray(A,float))),1.0))


def _build_effective_prior_v72(prior:pd.DataFrame,countries:list[str])->tuple[np.ndarray,np.ndarray,list[str],float]:
    """Full global BACI country network, with the constrained modeled countries first.

    External countries remain separate nodes and carry NO prescribed net balance.
    A positive floor is present only on previously absent off-diagonal links.
    """
    modeled=list(dict.fromkeys(map(str,countries)))
    if not modeled: raise ValueError("Empty modeled trade scope")
    p=prior.copy()
    p["exporter"]=p["exporter"].map(_canon_country_scalar_v68)
    p["importer"]=p["importer"].map(_canon_country_scalar_v68)
    p["prior_flow_kt"]=pd.to_numeric(p["prior_flow_kt"],errors="coerce")
    p=p[(p.exporter!=p.importer)&p.prior_flow_kt.notna()&(p.prior_flow_kt>0)].copy()
    p=p.groupby(["exporter","importer"],as_index=False).prior_flow_kt.sum()
    universe=set(p.exporter)|set(p.importer)
    external=sorted(universe-set(modeled))
    names=modeled+external
    idx={c:i for i,c in enumerate(names)}
    n=len(names)
    observed=np.zeros((n,n),float)
    for r in p.itertuples(index=False):
        observed[idx[str(r.exporter)],idx[str(r.importer)]]+=float(r.prior_flow_kt)
    np.fill_diagonal(observed,0.0)
    pos=observed[observed>0]
    if not len(pos): raise RuntimeError("No positive BACI historical flows")
    floor=max(float(np.median(pos))*KL_PRIOR_FLOOR_RELATIVE_V72,float(pos.sum())*1e-15,1e-12)
    P=observed.copy()
    missing=(P<=0)&(~np.eye(n,dtype=bool))
    P[missing]=floor
    return P,observed,names,float(floor)


def _solve_partial_ras_coordinate_v149(
    P:np.ndarray, targets:np.ndarray, modeled_n:int,
    *, order:str="forward", abs_tol:float=KL_ABS_TOL_V72,
    rel_tol:float=KL_REL_TOL_V72,max_sweeps:int=KL_COORD_MAX_SWEEPS_V72,
)->tuple[np.ndarray,np.ndarray,dict[str,Any]]:
    """Modified RAS: quadratic net balance row/column updates on modeled nodes ONLY.

    For a modeled country i, multiply its export row by a>0, divide its import
    column by a, choosing a from E*a*a + g*a - I = 0. Unmodeled dual potentials
    are exactly zero. No outside-country targets, ROW or soft penalty are used.
    """
    P=np.asarray(P,float)
    g=np.asarray(targets,float)
    n=P.shape[0]; m=int(modeled_n)
    if P.shape!=(n,n) or g.shape!=(m,) or not 0<m<n:
        raise ValueError("partial modified RAS expects positive modeled and external counts")
    if np.any(~np.isfinite(g)): raise ValueError("Nonfinite modeled targets")
    lam=np.zeros(n,float)
    X=P.copy()
    idx=np.arange(m) if order=="forward" else np.arange(m-1,-1,-1)
    tol=_kl_solver_tolerance_v72(g,abs_tol,rel_tol)
    d=np.empty(m,float)
    converged=False; maxstep=0.; maxdrift=0.; sweep=0
    # Dual objective is formed using constrained multipliers only.
    obj_prev=float(X.sum()+np.dot(g,lam[:m]))
    largest_obj_increase=0.
    for sweep in range(1,int(max_sweeps)+1):
        for i in idx:
            I=float(X[:,i].sum()); E=float(X[i,:].sum())
            a=_kl_coordinate_multiplier_v72(I,E,float(g[i]))
            inc=float(np.log(a)); lam[i]+=inc
            maxstep=max(maxstep,abs(inc))
            X[i,:]*=a; X[:,i]/=a; X[i,i]=0.
            if np.any(~np.isfinite(X)) or np.any(X<0):
                raise FloatingPointError(f"Bad partial modified RAS matrix at sweep {sweep}")
        if sweep%25==0:
            rebuilt=_kl_matrix_from_lambda_v72(P,lam)
            maxdrift=max(maxdrift,float(np.abs(rebuilt-X).sum()/max(rebuilt.sum(),1.)))
            X=rebuilt
        d=X.sum(axis=0)[:m]-X.sum(axis=1)[:m]-g
        if sweep==1 or sweep%10==0:
            obj=float(X.sum()+np.dot(g,lam[:m]))
            largest_obj_increase=max(largest_obj_increase,obj-obj_prev)
            obj_prev=obj
        if float(np.abs(d).max())<=tol:
            converged=True; break
    X=_kl_matrix_from_lambda_v72(P,lam)
    d=X.sum(axis=0)[:m]-X.sum(axis=1)[:m]-g
    return X,lam,{
        "converged":bool(converged),"coordinate_sweeps":int(sweep),
        "tolerance_kt":float(tol),"max_abs_balance_residual_kt":float(np.abs(d).max()),
        "coordinate_KL_objective":float(_generalized_kl_v72(X,P)),
        "dual_objective_monotone":bool(largest_obj_increase<=1e-9*max(1.0,float(X.sum()))),
        "max_dual_objective_increase":float(max(0.,largest_obj_increase)),
        "max_abs_coordinate_step":float(maxstep),
        "lambda_span":float(np.ptp(lam[:m])),
        "reconstruction_l1_drift":float(maxdrift),
    }


def _solve_partial_ras_scipy_v149(
    P:np.ndarray,targets:np.ndarray,modeled_n:int,
    *, abs_tol:float=KL_ABS_TOL_V72,rel_tol:float=KL_REL_TOL_V72,
    max_iter:int=5000,
)->tuple[np.ndarray,np.ndarray,dict[str,Any]]:
    """Independent KKT root check in just the modeled-country multiplier space."""
    P=np.asarray(P,float); g=np.asarray(targets,float)
    m=int(modeled_n); n=P.shape[0]
    tol=_kl_solver_tolerance_v72(g,abs_tol,rel_tol)
    def state(theta):
        lam=np.zeros(n,float); lam[:m]=theta
        X=_kl_matrix_from_lambda_v72(P,lam)
        net=X.sum(axis=0)[:m]-X.sum(axis=1)[:m]
        S=X[:m,:m]+X[:m,:m].T
        H=-S
        np.fill_diagonal(H,(X+X.T).sum(axis=1)[:m]-np.diag(S))
        return X,lam,g-net,H
    def fun(theta):return state(theta)[2]
    def jac(theta):return state(theta)[3]
    res=least_squares(fun,np.zeros(m,float),jac=jac,method="trf",
        xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=int(max_iter),x_scale="jac")
    X,lam,gradient,H=state(np.asarray(res.x,float))
    resid=float(np.max(np.abs(gradient)))
    eig=np.linalg.eigvalsh(H); positive=eig[eig>max(1e-14,float(np.max(eig))*1e-15)]
    cond=float(np.max(positive)/np.min(positive)) if len(positive) else math.inf
    return X,lam,{
       "converged":bool(resid<=5*tol),"scipy_success_flag":bool(res.success),
       "scipy_iterations":int(res.nfev),"scipy_status":int(res.status),
       "scipy_message":str(res.message),"tolerance_kt":float(tol),
       "max_abs_balance_residual_kt":float(resid),
       "scipy_KL_objective":float(_generalized_kl_v72(X,P)),
       "lambda_span_scipy":float(np.ptp(lam[:m])),
       "reduced_hessian_condition":cond,
    }

def _future_trade_targets_v68(future:pd.DataFrame,rolling_country:pd.DataFrame,scope_col:str,scope_name:str)->pd.DataFrame:
    """Paper-facing national physical balance targets; positive gap = required net import."""
    if future.empty or rolling_country.empty or scope_col not in rolling_country.columns: return pd.DataFrame()
    allowed=set(rolling_country.loc[rolling_country[scope_col].fillna(False).astype(bool),"country"].astype(str))
    d=future[future.country.astype(str).isin(allowed)].copy()
    if d.empty: return d
    d["scrap_supply_kt"]=pd.to_numeric(d.scrap_generation_forecast_kt,errors="coerce")
    d["scrap_use_kt"]=pd.to_numeric(d.scrap_use_requirement_forecast_kt,errors="coerce")
    d=d[np.isfinite(d.scrap_supply_kt)&np.isfinite(d.scrap_use_kt)].copy()
    d["gap_kt"]=d.scrap_use_kt-d.scrap_supply_kt
    # These two columns remain useful paper-facing descriptions of the domestic balance,
    # but are NO LONGER imposed as gross import/export margins.
    d["shortage_kt"]=np.maximum(d.gap_kt,0)
    d["surplus_kt"]=np.maximum(-d.gap_kt,0)
    d["net_balance_kt"]=d.scrap_supply_kt-d.scrap_use_kt
    d["target_net_import_kt"]=d.gap_kt
    d["trade_constraint"]="imports_minus_exports_equals_gap"
    d["scope"]=scope_name
    return d[["scope","country","year","scrap_supply_kt","scrap_use_kt","gap_kt","shortage_kt","surplus_kt","net_balance_kt","target_net_import_kt","trade_constraint"]]


def _build_future_netbalance_kl_v72(targets:pd.DataFrame,prior:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    """Full BACI network, exactly constrain ONLY the forecast-domain countries.

    Modified RAS preserves the original reciprocal row/column quadratic update.
    External countries are unconstrained, not given modeled production/demand,
    and never collapsed into an artificial ROW node.
    """
    if targets.empty or prior.empty:return pd.DataFrame(),pd.DataFrame()
    flow_rows=[];diag_rows=[]
    for (scope,year),grp in targets.groupby(["scope","year"],sort=True):
        countries=sorted(grp.country.astype(str).unique())
        P,observed,names,floor=_build_effective_prior_v72(prior,countries)
        m=len(countries); gg=grp.set_index("country")
        g=np.array([numeric(gg.loc[c,"gap_kt"]) for c in countries],float)
        if not np.isfinite(g).all():raise RuntimeError(f"Nonfinite trade target: {scope}, {year}")
        X,lam,coord=_solve_partial_ras_coordinate_v149(P,g,m,order="forward")
        Xrev,_,rev=_solve_partial_ras_coordinate_v149(P,g,m,order="reverse")
        Xsci,_,sci=_solve_partial_ras_scipy_v149(P,g,m)
        tol=_kl_solver_tolerance_v72(g)
        imports=X.sum(axis=0);exports=X.sum(axis=1);net=imports-exports
        residual=net[:m]-g
        rev_l1=_matrix_relative_l1_v72(X,Xrev)
        sci_l1=_matrix_relative_l1_v72(X,Xsci)
        obj_rel=abs(float(coord["coordinate_KL_objective"])-float(sci["scipy_KL_objective"]))/max(1.,abs(float(coord["coordinate_KL_objective"])))
        failures=[]
        if not coord["converged"]:failures.append("forward solver did not converge")
        if not rev["converged"]:failures.append("reverse solver did not converge")
        if not sci["converged"]:failures.append("independent SciPy check did not converge")
        if np.abs(residual).max()>1.05*tol:failures.append("modeled-country balance residual too large")
        if rev_l1>KL_SOLVER_MATRIX_AGREEMENT_V72:failures.append(f"forward/reverse matrices differ {rev_l1:.2e}")
        if sci_l1>KL_SOLVER_MATRIX_AGREEMENT_V72:failures.append(f"coordinate/SciPy matrices differ {sci_l1:.2e}")
        if obj_rel>KL_SOLVER_OBJECTIVE_AGREEMENT_V72:failures.append(f"KL objective differs {obj_rel:.2e}")
        if not coord["dual_objective_monotone"]:failures.append("dual objective not monotone")
        ext_external_diff=float(np.max(np.abs(X[m:,m:]-P[m:,m:])))
        if ext_external_diff>1e-8:failures.append("external-to-external flows modified")
        if abs(float(net.sum()))>1e-7:failures.append("world trade identity fails")
        if abs(float(net[m:].sum()+g.sum()))>max(1e-7,2*m*tol):failures.append("external aggregate balance fails")
        if failures:raise RuntimeError(f"Partial modified RAS QA failed {scope} {year}: "+"; ".join(failures))
        floor_mask=(observed<=0)&(~np.eye(len(names),dtype=bool))
        floor_flow=float(X[floor_mask].sum());total_flow=float(X.sum());prior_total=float(observed.sum())
        is_model=np.zeros(len(names),bool);is_model[:m]=True
        # Avoid saving tens of thousands of vanishing floor-supported links;
        # keep ALL historical links even if scaled down. QA uses the full matrix.
        keep=(observed>0)|((X>1e-5)&floor_mask)
        ii,jj=np.where(keep)
        for i,j in zip(ii.tolist(),jj.tolist()):
            flow_rows.append({
                "scope":scope,"year":int(year),"exporter":names[i],"importer":names[j],
                "flow_kt":float(X[i,j]),"prior_flow_kt":float(observed[i,j]),
                "effective_prior_kt":float(P[i,j]),"used_floor_support":bool(observed[i,j]<=0),
                "method":"modified_RAS_partial_net_balance",
                "is_rest_of_world_edge":False,
                "is_modeled_to_modeled_edge":bool(is_model[i] and is_model[j]),
                "is_modeled_external_edge":bool(is_model[i]!=is_model[j]),
                "is_external_to_external_edge":bool(not is_model[i] and not is_model[j]),
            })
        diag_rows.append({
            "scope":scope,"year":int(year),"n_countries":m,
            "n_external_nodes":len(names)-m,"converged":True,
            "national_surplus_kt":float(np.maximum(-g,0).sum()),
            "national_shortage_kt":float(np.maximum(g,0).sum()),
            "modeled_target_net_import_sum_kt":float(g.sum()),
            "external_net_import_sum_kt":float(net[m:].sum()),
            "external_external_max_absolute_change_kt":ext_external_diff,
            "max_abs_external_balance_shift_kt":float(np.max(np.abs(net[m:]-(observed.sum(axis=0)-observed.sum(axis=1))[m:]))) if len(names)>m else math.nan,
            "projected_total_flow_kt":total_flow,"prior_observed_total_flow_kt":prior_total,
            "projected_to_prior_gross_trade_ratio":total_flow/max(prior_total,1e-30),
            "support_floor_kt":floor,"flow_on_floor_support_kt":floor_flow,
            "flow_on_floor_support_share":floor_flow/max(total_flow,1e-30),
            "max_abs_balance_residual_kt":float(np.abs(residual).max()),
            "tolerance_kt":float(tol),"coordinate_sweeps":int(coord["coordinate_sweeps"]),
            "reverse_sweeps":int(rev["coordinate_sweeps"]),
            "scipy_iterations":int(sci["scipy_iterations"]),
            "scipy_success_flag":bool(sci["scipy_success_flag"]),
            "scipy_status":int(sci["scipy_status"]),
            "scipy_message":str(sci["scipy_message"]),
            "coordinate_KL_objective":float(coord["coordinate_KL_objective"]),
            "scipy_KL_objective":float(sci["scipy_KL_objective"]),
            "objective_relative_diff":float(obj_rel),
            "forward_reverse_matrix_l1_diff":float(rev_l1),
            "coordinate_scipy_matrix_l1_diff":float(sci_l1),
            "coordinate_scipy_matrix_max_diff":float(_matrix_relative_max_v72(X,Xsci)),
            "dual_objective_monotone":bool(coord["dual_objective_monotone"]),
            "max_dual_objective_increase":float(coord["max_dual_objective_increase"]),
            "lambda_span":float(coord["lambda_span"]),
            "reconstruction_l1_drift":float(coord["reconstruction_l1_drift"]),
            "reduced_hessian_condition":float(sci["reduced_hessian_condition"]),
            "iterations":int(coord["coordinate_sweeps"]),"row_error":math.nan,
            "column_error":math.nan,"allocated_trade_kt":total_flow,
            "trade_method":"modified_RAS_partial_net_balance",
        })
    return pd.DataFrame(flow_rows),pd.DataFrame(diag_rows)

def _build_future_ras_v68(targets:pd.DataFrame,prior:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    return _build_future_netbalance_kl_v72(targets,prior)

def _load_coordinates_v68(path:Path|None)->dict[str,tuple[float,float]]:
    if path is None or not path.is_file(): return {}
    if path.suffix.lower()==".csv":
        try:
            d=pd.read_csv(path)
            cc=next((c for c in ("country","Country","Country/Area") if c in d.columns),None)
            lon=next((c for c in ("lon","longitude","Longitude (average)") if c in d.columns),None)
            lat=next((c for c in ("lat","latitude","Latitude (average)") if c in d.columns),None)
            if not cc or not lon or not lat: return {}
            # iterrows is deliberate here because source coordinate columns may contain spaces.
            out={}
            for _,r in d.iterrows():
                c=_canon_country_scalar_v68(r[cc]); x=numeric(r[lon]); y=numeric(r[lat])
                if c and np.isfinite(x) and np.isfinite(y): out[c]=(float(x),float(y))
            return out
        except Exception: return {}
    try:
        with path.open("rb") as f: raw=pickle.load(f)
        if isinstance(raw,dict): obj=raw
        elif isinstance(raw,(tuple,list)) and len(raw) and isinstance(raw[-1],dict): obj=raw[-1]
        else: return {}
        out={}
        for k,v in obj.items():
            try: x,y=float(v[0]),float(v[1])
            except Exception: continue
            c=_canon_country_scalar_v68(k)
            if c and np.isfinite(x) and np.isfinite(y): out[c]=(x,y)
        return out
    except Exception: return {}


def _load_cu_estimates_v68(explicit:str|None)->pd.DataFrame:
    rows=[{"country":_canon_country_scalar_v68(c),"cu_content_pct":float(v),"cu_source":"Panasiuk_2022_SI_Table_S2_median"} for c,v in PANASIUK_EXPLICIT_CU_PCT_V71.items()]
    candidates=[]
    if explicit: candidates.append(Path(explicit).expanduser().resolve())
    candidates.extend([(SCRIPT_DIR/"cu_estimates.csv").resolve(),(SCRIPT_DIR.parent/"cu_estimates.csv").resolve(),(SCRIPT_DIR.parent/"raw_data"/"steel"/"cu_estimates.csv").resolve()])
    for p in candidates:
        if not p.is_file(): continue
        try:
            d=pd.read_csv(p)
            cc=next((c for c in ("country","Country","Country/Area") if c in d.columns),None)
            vc=next((c for c in ("prod_est","cu_content_pct","cu","Cu","copper") if c in d.columns),None)
            if not cc or not vc: continue
            for _,r in d.iterrows():
                c=_canon_country_scalar_v68(r[cc]); v=numeric(r[vc])
                if c and np.isfinite(v): rows.append({"country":c,"cu_content_pct":float(v),"cu_source":str(p)})
            break
        except Exception: continue
    if not rows: return pd.DataFrame(columns=["country","cu_content_pct","cu_source"])
    # explicit CSV rows are appended last and therefore override legacy anchors.
    return pd.DataFrame(rows).drop_duplicates("country",keep="last").sort_values("country").reset_index(drop=True)


def _add_cu_to_trade_v68(flows:pd.DataFrame,cu:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    if flows.empty: return flows,pd.DataFrame()
    out=flows.copy()
    cmap=dict(zip(cu.country.astype(str),pd.to_numeric(cu.cu_content_pct,errors="coerce"))) if len(cu) else {}
    smap=dict(zip(cu.country.astype(str),cu.cu_source.astype(str))) if len(cu) else {}
    out["exporter_cu_pct"]=out.exporter.astype(str).map(cmap)
    out["exporter_cu_source"]=out.exporter.astype(str).map(smap)
    out["cu_known"]=np.isfinite(pd.to_numeric(out.exporter_cu_pct,errors="coerce"))
    national=out[~out.is_rest_of_world_edge.astype("boolean").fillna(False)].copy()
    if national.empty: return out,pd.DataFrame()
    national["known_flow_kt"]=np.where(national.cu_known,national.flow_kt,0.0)
    national["known_weighted_cu"]=np.where(national.cu_known,national.flow_kt*pd.to_numeric(national.exporter_cu_pct,errors="coerce"),0.0)
    exp=national.groupby(["scope","year","importer"],as_index=False).agg(
        total_import_kt=("flow_kt","sum"),known_cu_import_kt=("known_flow_kt","sum"),known_cu_weighted_sum=("known_weighted_cu","sum"))
    exp["known_cu_flow_share"]=np.divide(exp.known_cu_import_kt,exp.total_import_kt,out=np.zeros(len(exp),float),where=exp.total_import_kt.to_numpy(float)>0)
    exp["known_cu_weighted_mean_pct"]=np.where(exp.known_cu_import_kt>0,exp.known_cu_weighted_sum/exp.known_cu_import_kt,np.nan)
    return out,exp


def _actual_baci_net_import_v68(baci_dir:Path,years:list[int])->pd.DataFrame:
    rows=[]
    for y in years:
        d=_load_baci_hs7204_year_v68(baci_dir,y)
        if d.empty: continue
        imp=d.groupby("importer",as_index=False).flow_kt.sum().rename(columns={"importer":"country","flow_kt":"imports_kt"})
        exp=d.groupby("exporter",as_index=False).flow_kt.sum().rename(columns={"exporter":"country","flow_kt":"exports_kt"})
        z=imp.merge(exp,on="country",how="outer").fillna(0)
        z["year"]=int(y); z["actual_net_import_kt"]=z.imports_kt-z.exports_kt
        rows.append(z)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=["country","year","imports_kt","exports_kt","actual_net_import_kt"])


def _source_or_default_v70(row: pd.Series, col: str, default: str) -> str:
    if col in row.index:
        v = row.get(col)
        if pd.notna(v) and str(v).strip() and str(v).strip().lower() not in {"nan", "none", "missing", "unavailable"}:
            return str(v).strip()
    return default


def _trade_diff_class_v70(a: float, b: float) -> str:
    if not (np.isfinite(a) and np.isfinite(b)):
        return "not_comparable"
    den = max(abs(float(a)), abs(float(b)), 1e-9)
    rd = abs(float(a) - float(b)) / den
    if rd <= 0.05:
        return "<=5%"
    if rd <= 0.10:
        return "5-10%"
    if rd <= 0.20:
        return "10-20%"
    return ">20%"


def _build_yearbook_first_national_trade_v70(
    master: pd.DataFrame,
    baci_dir: Path | None,
    years: list[int],
) -> pd.DataFrame:
    """Build country-year national scrap trade with strict source hierarchy.

    1) Keep the values already present in the model-ready core.  The Yearbook
       builder defines these as Worldsteel-first and BACI-fallback, with source
       provenance in ``scrap_*_source``.
    2) If a value is still missing, fill only that value from BACI HS7204.
    3) If both sources are missing, keep NaN.  Missing trade is never converted
       to zero in this downstream pipeline.
    """
    cols = ["country", "year"]
    for c in [
        "scrap_import_kt", "scrap_export_kt",
        "scrap_import_source", "scrap_export_source",
        "scrap_use_actual", "G", "accounting_net_import_from_G_use_kt",
    ]:
        if c in master.columns:
            cols.append(c)
    core = master[cols].copy()
    core = core[core["year"].isin([int(y) for y in years])].copy()
    core["country"] = _canonical_country_v60(core["country"])

    for c in ["scrap_import_kt", "scrap_export_kt", "scrap_use_actual", "G", "accounting_net_import_from_G_use_kt"]:
        if c not in core.columns:
            core[c] = np.nan
        else:
            core[c] = pd.to_numeric(core[c], errors="coerce")
    for c in ["scrap_import_source", "scrap_export_source"]:
        if c not in core.columns:
            core[c] = pd.Series(pd.NA, index=core.index, dtype="string")

    if baci_dir is not None:
        baci = _actual_baci_net_import_v68(baci_dir, [int(y) for y in years]).copy()
    else:
        baci = pd.DataFrame(columns=["country", "year", "imports_kt", "exports_kt", "actual_net_import_kt"])
    if len(baci):
        baci["country"] = _canonical_country_v60(baci["country"])
        baci = baci.rename(columns={
            "imports_kt": "baci_import_kt",
            "exports_kt": "baci_export_kt",
            "actual_net_import_kt": "baci_net_import_kt",
        })
    else:
        for c in ["baci_import_kt", "baci_export_kt", "baci_net_import_kt"]:
            baci[c] = pd.Series(dtype=float)

    z = core.merge(baci, on=["country", "year"], how="outer")
    for c in ["scrap_import_kt", "scrap_export_kt", "baci_import_kt", "baci_export_kt", "baci_net_import_kt", "scrap_use_actual", "G", "accounting_net_import_from_G_use_kt"]:
        if c not in z.columns:
            z[c] = np.nan
        z[c] = pd.to_numeric(z[c], errors="coerce")

    z["selected_import_kt"] = z["scrap_import_kt"].combine_first(z["baci_import_kt"])
    z["selected_export_kt"] = z["scrap_export_kt"].combine_first(z["baci_export_kt"])

    def select_source(row: pd.Series, value_col: str, source_col: str, baci_col: str) -> str:
        if np.isfinite(numeric(row.get(value_col, np.nan))):
            return _source_or_default_v70(row, source_col, "core_yearbook_first")
        if np.isfinite(numeric(row.get(baci_col, np.nan))):
            return "BACI_HS7204_downstream_fallback"
        return "missing"

    z["selected_import_source"] = z.apply(lambda r: select_source(r, "scrap_import_kt", "scrap_import_source", "baci_import_kt"), axis=1)
    z["selected_export_source"] = z.apply(lambda r: select_source(r, "scrap_export_kt", "scrap_export_source", "baci_export_kt"), axis=1)
    both = np.isfinite(z["selected_import_kt"]) & np.isfinite(z["selected_export_kt"])
    z["selected_net_import_kt"] = np.where(both, z["selected_import_kt"] - z["selected_export_kt"], np.nan)
    z["selected_trade_complete"] = both

    if "accounting_net_import_from_G_use_kt" not in z.columns or z["accounting_net_import_from_G_use_kt"].isna().all():
        z["accounting_net_import_from_G_use_kt"] = z["scrap_use_actual"] - z["G"]
    z["selected_minus_accounting_net_kt"] = z["selected_net_import_kt"] - z["accounting_net_import_from_G_use_kt"]
    z["selected_vs_accounting_class"] = [
        _trade_diff_class_v70(a, b)
        for a, b in zip(z["selected_net_import_kt"].to_numpy(float), z["accounting_net_import_from_G_use_kt"].to_numpy(float))
    ]
    z["baci_vs_selected_net_diff_kt"] = z["baci_net_import_kt"] - z["selected_net_import_kt"]
    z["baci_vs_selected_class"] = [
        _trade_diff_class_v70(a, b)
        for a, b in zip(z["baci_net_import_kt"].to_numpy(float), z["selected_net_import_kt"].to_numpy(float))
    ]
    keep = [
        "country", "year",
        "scrap_import_kt", "scrap_import_source", "scrap_export_kt", "scrap_export_source",
        "baci_import_kt", "baci_export_kt", "baci_net_import_kt",
        "selected_import_kt", "selected_import_source", "selected_export_kt", "selected_export_source",
        "selected_net_import_kt", "selected_trade_complete",
        "accounting_net_import_from_G_use_kt", "selected_minus_accounting_net_kt", "selected_vs_accounting_class",
        "baci_vs_selected_net_diff_kt", "baci_vs_selected_class",
    ]
    for c in keep:
        if c not in z.columns:
            z[c] = np.nan
    return z[keep].sort_values(["country", "year"]).reset_index(drop=True)


def _trade_data_qa_v70(
    national_trade: pd.DataFrame,
    prior: pd.DataFrame,
    rolling_country: pd.DataFrame,
    hist_end: int,
) -> pd.DataFrame:
    modeled = rolling_country[[c for c in ["country", "validated_20pct", "validated_15pct", "expanded_20pct"] if c in rolling_country.columns]].copy()
    modeled["country"] = _canonical_country_v60(modeled["country"])
    latest = national_trade[national_trade["year"].eq(int(hist_end))].copy()
    latest = latest[[c for c in [
        "country", "selected_import_kt", "selected_export_kt", "selected_net_import_kt",
        "selected_import_source", "selected_export_source", "selected_trade_complete",
        "baci_import_kt", "baci_export_kt",
    ] if c in latest.columns]]
    qa = modeled.merge(latest, on="country", how="left")
    universe = set()
    if len(prior):
        universe |= set(prior["exporter"].astype(str))
        universe |= set(prior["importer"].astype(str))
    qa["present_in_recent_BACI_prior"] = qa["country"].astype(str).isin(universe)
    qa["latest_trade_missing"] = ~qa.get("selected_trade_complete", pd.Series(False, index=qa.index)).fillna(False).astype(bool)
    qa["qa_issue"] = "ok"
    qa.loc[qa["latest_trade_missing"], "qa_issue"] = "missing_latest_national_trade"
    qa.loc[~qa["present_in_recent_BACI_prior"] & ~qa["latest_trade_missing"], "qa_issue"] = "missing_from_recent_BACI_prior"
    qa.loc[~qa["present_in_recent_BACI_prior"] & qa["latest_trade_missing"], "qa_issue"] = "missing_national_trade_and_BACI_prior"
    return qa.sort_values(["qa_issue", "country"]).reset_index(drop=True)


def _trade_validation_v68(gap_oos:pd.DataFrame,rolling_country:pd.DataFrame,baci_dir:Path)->tuple[pd.DataFrame,pd.DataFrame]:
    if gap_oos.empty: return pd.DataFrame(),pd.DataFrame()
    years=sorted(set(pd.to_numeric(gap_oos.year,errors="coerce").dropna().astype(int)))
    actual=_actual_baci_net_import_v68(baci_dir,years)
    if actual.empty: return pd.DataFrame(),pd.DataFrame()
    d=gap_oos[["country","year","predicted_gap_kt","actual_gap_kt"]].merge(actual,on=["country","year"],how="inner")
    if d.empty: return d,pd.DataFrame()
    flags=rolling_country[[c for c in ["country","validated_20pct","validated_15pct","expanded_20pct"] if c in rolling_country.columns]].copy()
    d=d.merge(flags,on="country",how="left")
    rows=[]
    for scope,mask in [
        ("all_modeled",np.ones(len(d),bool)),
        ("primary20",d.get("validated_20pct",pd.Series(False,index=d.index)).fillna(False).astype(bool).to_numpy()),
        ("legacy15",d.get("validated_15pct",pd.Series(False,index=d.index)).fillna(False).astype(bool).to_numpy()),
    ]:
        z=d.loc[mask].copy()
        m=np.isfinite(pd.to_numeric(z.predicted_gap_kt,errors="coerce"))&np.isfinite(pd.to_numeric(z.actual_net_import_kt,errors="coerce"))
        z=z[m]
        if not len(z): continue
        pear=float(z.predicted_gap_kt.corr(z.actual_net_import_kt,method="pearson")) if len(z)>1 else math.nan
        spear=float(z.predicted_gap_kt.corr(z.actual_net_import_kt,method="spearman")) if len(z)>1 else math.nan
        sign=float(np.mean(np.sign(z.predicted_gap_kt.to_numpy(float))==np.sign(z.actual_net_import_kt.to_numpy(float))))
        rows.append({"scope":scope,"n_country_year":len(z),"n_countries":z.country.nunique(),"pearson_predicted_gap_vs_BACI_net_import":pear,"spearman_predicted_gap_vs_BACI_net_import":spear,"sign_agreement":sign})
    return d,pd.DataFrame(rows)




def _historical_trade_targets_v73(
    gap_oos: pd.DataFrame,
    rolling_country: pd.DataFrame,
    scope_col: str | None,
    scope_name: str,
) -> pd.DataFrame:
    """Build historical OOS net-import constraints from predicted physical gaps."""
    if gap_oos.empty:
        return pd.DataFrame()
    d = gap_oos.copy()
    if scope_col is not None:
        if rolling_country.empty or scope_col not in rolling_country.columns:
            return pd.DataFrame()
        allowed = set(
            rolling_country.loc[
                rolling_country[scope_col].fillna(False).astype(bool), "country"
            ].astype(str)
        )
        d = d[d["country"].astype(str).isin(allowed)].copy()
    if d.empty:
        return pd.DataFrame()
    d["gap_kt"] = pd.to_numeric(d["predicted_gap_kt"], errors="coerce")
    d = d[np.isfinite(d["gap_kt"])].copy()
    d["target_net_import_kt"] = d["gap_kt"]
    d["scope"] = scope_name
    d["trade_constraint"] = "imports_minus_exports_equals_predicted_gap"
    return d[["scope", "country", "year", "gap_kt", "target_net_import_kt", "trade_constraint"]]


def _observed_bilateral_scope_v73(baci_dir:Path,year:int,countries:list[str])->pd.DataFrame:
    """Full observed BACI country-to-country links (no artificial ROW aggregation)."""
    raw=_load_baci_hs7204_year_v68(baci_dir,int(year))
    if raw.empty:return pd.DataFrame(columns=["exporter","importer","observed_flow_kt"])
    return raw.groupby(["exporter","importer"],as_index=False).flow_kt.sum().rename(columns={"flow_kt":"observed_flow_kt"})

def _bilateral_metrics_v73(z: pd.DataFrame) -> dict[str, Any]:
    """Matrix-level validation metrics. CPC=1 is exact; WAPE=0 is exact."""
    if z.empty:
        return {}
    obs = pd.to_numeric(z["observed_flow_kt"], errors="coerce").fillna(0.0).to_numpy(float)
    pred = pd.to_numeric(z["predicted_flow_kt"], errors="coerce").fillna(0.0).to_numpy(float)
    m = np.isfinite(obs) & np.isfinite(pred) & (obs >= 0) & (pred >= 0)
    obs, pred = obs[m], pred[m]
    if not len(obs):
        return {}
    so, sp = float(obs.sum()), float(pred.sum())
    den = so + sp
    cpc = float(2.0 * np.minimum(obs, pred).sum() / den) if den > 1e-12 else math.nan
    wape = float(np.abs(pred - obs).sum() / so) if so > 1e-12 else math.nan
    mae = float(np.mean(np.abs(pred - obs)))
    union = (obs > 0) | (pred > 0)
    pear_log = math.nan
    spear_log = math.nan
    if int(union.sum()) > 1:
        a = pd.Series(np.log1p(obs[union])); b = pd.Series(np.log1p(pred[union]))
        pear_log = float(a.corr(b, method="pearson"))
        spear_log = float(a.corr(b, method="spearman"))
    obs_pos = obs > 0
    pred_pos = pred > 0
    precision = float(np.sum(obs_pos & pred_pos) / np.sum(pred_pos)) if pred_pos.any() else math.nan
    recall = float(np.sum(obs_pos & pred_pos) / np.sum(obs_pos)) if obs_pos.any() else math.nan
    return {
        "n_edges": int(len(obs)),
        "n_observed_positive_edges": int(obs_pos.sum()),
        "n_predicted_positive_edges": int(pred_pos.sum()),
        "observed_total_trade_kt": so,
        "predicted_total_trade_kt": sp,
        "CPC": cpc,
        "bilateral_WAPE": wape,
        "bilateral_MAE_kt": mae,
        "pearson_log1p_flow": pear_log,
        "spearman_log1p_flow": spear_log,
        "positive_edge_precision": precision,
        "positive_edge_recall": recall,
    }


def _bilateral_trade_backtest_v73(gap_oos:pd.DataFrame,rolling_country:pd.DataFrame,baci_dir:Path)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Final OOS full-network trade test. Score ONLY links touching modeled countries."""
    if gap_oos.empty or rolling_country.empty:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    targets=_historical_trade_targets_v73(gap_oos,rolling_country,"validated_20pct","primary20")
    targets=targets[targets.year.between(2020,2024)].copy()
    if targets.empty:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    prior,pyears=_recent_baci_prior_v68(baci_dir,2019,BACI_RECENT_WINDOW_V68)
    if prior.empty:return pd.DataFrame(),pd.DataFrame([{"scope":"primary20","year":"2020-2024 pooled","status":"missing_prior"}]),pd.DataFrame()
    edge_frames=[];diag_frames=[];metric_rows=[];prior_label=";".join(map(str,pyears))
    for year,grp in targets.groupby("year",sort=True):
        year=int(year);print(f"[TRADE OOS] full network {year}, prior={prior_label}",flush=True)
        flows,diag=_build_future_netbalance_kl_v72(grp.copy(),prior)
        modeled=set(grp.country.astype(str))
        obs=_observed_bilateral_scope_v73(baci_dir,year,list(modeled))
        if flows.empty or obs.empty:
            metric_rows.append({"scope":"primary20","year":year,"status":"missing_trade"});continue
        pred=flows[["exporter","importer","flow_kt","prior_flow_kt","effective_prior_kt","used_floor_support","is_modeled_to_modeled_edge"]].rename(columns={"flow_kt":"predicted_flow_kt"})
        z=pred.merge(obs,on=["exporter","importer"],how="outer")
        z=z[(z.exporter.isin(modeled))|(z.importer.isin(modeled))].copy()
        for col in ["predicted_flow_kt","observed_flow_kt","prior_flow_kt","effective_prior_kt"]:
            z[col]=pd.to_numeric(z[col],errors="coerce").fillna(0.)
        z["used_floor_support"]=z.used_floor_support.astype("boolean").fillna(False).astype(bool)
        z["is_rest_of_world_edge"]=False
        z["is_modeled_to_modeled_edge"]=z.exporter.isin(modeled)&z.importer.isin(modeled)
        z["scope"]="primary20";z["year"]=year;z["prior_years"]=prior_label
        z["abs_error_kt"]=(z.predicted_flow_kt-z.observed_flow_kt).abs()
        edge_frames.append(z)
        metric_rows.append({"scope":"primary20","year":year,"status":"ok","prior_years":prior_label,**_bilateral_metrics_v73(z)})
        if len(diag):
            dd=diag.copy();dd["validation_target_year"]=year;dd["validation_prior_years"]=prior_label;diag_frames.append(dd)
    edges=pd.concat(edge_frames,ignore_index=True) if edge_frames else pd.DataFrame()
    metrics=pd.DataFrame(metric_rows)
    if len(edges):
        pooled={"scope":"primary20","year":"2020-2024 pooled","status":"ok","prior_years":prior_label,**_bilateral_metrics_v73(edges)}
        metrics=pd.DataFrame([*metric_rows,pooled])
    diagnostics=pd.concat(diag_frames,ignore_index=True) if diag_frames else pd.DataFrame()
    return edges,metrics,diagnostics

def _r2_log1p_v75(obs: np.ndarray, pred: np.ndarray) -> float:
    obs=np.asarray(obs,float); pred=np.asarray(pred,float)
    m=np.isfinite(obs)&np.isfinite(pred)&(obs>=0)&(pred>=0)
    if int(m.sum())<2: return math.nan
    y=np.log1p(obs[m]); yh=np.log1p(pred[m])
    den=float(np.sum((y-float(np.mean(y)))**2))
    return float(1.0-np.sum((y-yh)**2)/den) if den>1e-15 else math.nan

def _national_trade_from_edges_v75(edges:pd.DataFrame)->pd.DataFrame:
    """Modeled country gross imports/exports including every actual outside partner."""
    if edges is None or edges.empty:return pd.DataFrame()
    d=edges[edges.scope.astype(str)=="primary20"].copy()
    if d.empty:return pd.DataFrame()
    modeled=set(d.loc[d.is_modeled_to_modeled_edge.astype("boolean").fillna(False),"exporter"].astype(str))
    modeled|=set(d.loc[d.is_modeled_to_modeled_edge.astype("boolean").fillna(False),"importer"].astype(str))
    # An isolated modeled node may not have internal links. Recover additional modeled
    # nodes via the country domain supplied by the validation caller if necessary.
    exp=d.groupby(["year","exporter"],as_index=False)[["observed_flow_kt","predicted_flow_kt"]].sum().rename(columns={"exporter":"country","observed_flow_kt":"observed_export_kt","predicted_flow_kt":"predicted_export_kt"})
    imp=d.groupby(["year","importer"],as_index=False)[["observed_flow_kt","predicted_flow_kt"]].sum().rename(columns={"importer":"country","observed_flow_kt":"observed_import_kt","predicted_flow_kt":"predicted_import_kt"})
    z=exp.merge(imp,on=["year","country"],how="outer").fillna(0.)
    return z[z.country.astype(str).isin(modeled)].copy() if modeled else z

def _trade_2024_persistence_benchmark_v75(baci_dir:Path,rolling_country:pd.DataFrame,trade_edges:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    """2019 persistence vs same-origin modified RAS on actual modeled-country edges."""
    if rolling_country.empty or trade_edges is None or trade_edges.empty:return pd.DataFrame(),pd.DataFrame()
    countries=sorted(rolling_country.loc[rolling_country.validated_20pct.astype("boolean").fillna(False).astype(bool),"country"].astype(str).unique())
    if not countries:return pd.DataFrame(),pd.DataFrame()
    modeled=set(countries)
    obs=_observed_bilateral_scope_v73(baci_dir,2024,countries)
    raw19=_load_baci_hs7204_year_v68(baci_dir,2019)
    if obs.empty or raw19.empty:return pd.DataFrame(),pd.DataFrame()
    prior19=raw19.groupby(["exporter","importer"],as_index=False).flow_kt.sum().rename(columns={"flow_kt":"prior_flow_kt"})
    e24=trade_edges[(trade_edges.scope.astype(str)=="primary20")&(pd.to_numeric(trade_edges.year,errors="coerce")==2024)].copy()
    if e24.empty:return pd.DataFrame(),pd.DataFrame()
    pred_imp=e24.groupby("importer").predicted_flow_kt.sum();pred_exp=e24.groupby("exporter").predicted_flow_kt.sum()
    targets=pd.DataFrame([{"scope":"primary20","country":c,"year":2024,"gap_kt":float(pred_imp.get(c,0.)-pred_exp.get(c,0.))} for c in countries])
    kl,_=_build_future_netbalance_kl_v72(targets,prior19)
    if kl.empty:return pd.DataFrame(),pd.DataFrame()
    p=prior19.rename(columns={"prior_flow_kt":"persistence_2019_kt"})
    z=obs.rename(columns={"observed_flow_kt":"observed_2024_kt"}).merge(p,on=["exporter","importer"],how="outer").merge(kl[["exporter","importer","flow_kt"]].rename(columns={"flow_kt":"KL_2024_kt"}),on=["exporter","importer"],how="outer")
    z=z[(z.exporter.isin(modeled))|(z.importer.isin(modeled))].copy()
    for c in ["observed_2024_kt","persistence_2019_kt","KL_2024_kt"]:z[c]=pd.to_numeric(z[c],errors="coerce").fillna(0.)
    z["is_rest_of_world_edge"]=False
    rows=[]
    for name,col in [("2019 trade persistence","persistence_2019_kt"),("Net-balance KL","KL_2024_kt")]:
        obsarr=z.observed_2024_kt.to_numpy(float);predarr=z[col].to_numpy(float)
        met=_bilateral_metrics_v73(z.rename(columns={"observed_2024_kt":"observed_flow_kt",col:"predicted_flow_kt"}))
        rows.append({"model":name,"target_year":2024,"R2_log1p":_r2_log1p_v75(obsarr,predarr),"CPC":numeric(met.get("CPC",math.nan)),"WAPE":numeric(met.get("bilateral_WAPE",math.nan)),"n_edges":len(z)})
    return z,pd.DataFrame(rows)

def _plot_trade_2024_benchmark_v75(path:Path, d:pd.DataFrame, metrics:pd.DataFrame)->None:
    if d is None or d.empty: return
    z=d[~d.is_rest_of_world_edge.astype("boolean").fillna(False).astype(bool)].copy()
    fig,axs=plt.subplots(1,2,figsize=(9.3,4.2),sharex=True,sharey=True)
    configs=[("persistence_2019_kt","A  2019 trade persistence","2019 trade (kt)"),("KL_2024_kt","B  Net-balance KL","Predicted 2024 trade (kt)")]
    vals=np.r_[pd.to_numeric(z.observed_2024_kt,errors="coerce").fillna(0).to_numpy(float),pd.to_numeric(z.persistence_2019_kt,errors="coerce").fillna(0).to_numpy(float),pd.to_numeric(z.KL_2024_kt,errors="coerce").fillna(0).to_numpy(float)]
    vmax=max(float(np.nanmax(vals)) if len(vals) else 1.0,1.0)
    for ax,(col,title,ylab) in zip(axs,configs):
        x=pd.to_numeric(z.observed_2024_kt,errors="coerce").fillna(0).to_numpy(float); y=pd.to_numeric(z[col],errors="coerce").fillna(0).to_numpy(float)
        ax.scatter(x,y,s=12,alpha=.38); ax.plot([0,vmax],[0,vmax],linestyle="--",linewidth=.9)
        ax.set_xscale("symlog",linthresh=1.0); ax.set_yscale("symlog",linthresh=1.0); ax.set_xlim(0,vmax*1.05); ax.set_ylim(0,vmax*1.05)
        m=metrics[metrics.model==("2019 trade persistence" if "persistence" in col else "Net-balance KL")]
        r2=numeric(m.R2_log1p.iloc[0]) if len(m) else math.nan; cpc=numeric(m.CPC.iloc[0]) if len(m) else math.nan
        ax.set_title(f"{title}\n$R^2_{{log}}$ = {r2:.2f}, CPC = {cpc:.2f}"); ax.set_xlabel("Observed 2024 trade (kt)"); ax.set_ylabel(ylab); ax.grid(alpha=.12)
    fig.suptitle("Bilateral HS7204 trade prediction for 2024",fontsize=12); fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(path,dpi=270,bbox_inches="tight"); plt.close(fig)

def _copper_edge_color_v68(v:float,vmin:float,vmax:float):
    if not np.isfinite(v): return UNKNOWN_CU_EDGE_COLOR_V65
    q=0.5 if vmax<=vmin else float(np.clip((v-vmin)/(vmax-vmin),0,1))
    cmap=mcolors.LinearSegmentedColormap.from_list("cu_v65",["#d99545","#b87333","#5c2a0c"])
    return cmap(q)


def _draw_base_map_v68(ax)->None:
    try:
        from mpl_toolkits.basemap import Basemap
        m=Basemap(projection="cyl",llcrnrlon=-180,urcrnrlon=180,llcrnrlat=-60,urcrnrlat=85,resolution="c",ax=ax)
        m.drawmapboundary(fill_color="white",linewidth=0); m.fillcontinents(color="0.94",lake_color="white",zorder=0)
        m.drawcoastlines(linewidth=.35,color="0.55",zorder=1); m.drawcountries(linewidth=.22,color="0.72",zorder=1)
    except Exception:
        ax.set_xlim(-180,180); ax.set_ylim(-60,85); ax.set_facecolor("white")
        ax.grid(alpha=.07,linewidth=.4)


def _select_map_edges_v68(d:pd.DataFrame)->pd.DataFrame:
    if d.empty:return d
    if "is_modeled_to_modeled_edge" in d:
        keep=d.is_modeled_to_modeled_edge.astype("boolean").fillna(False).astype(bool)
    else:
        keep=~d.is_rest_of_world_edge.astype("boolean").fillna(False).astype(bool)
    z=d[keep&(d.flow_kt>0)].sort_values("flow_kt",ascending=False).copy()
    if z.empty:return z
    total=float(z.flow_kt.sum());z["cum_share"]=z.flow_kt.cumsum()/max(total,1e-12)
    n=max(1,int(np.searchsorted(z.cum_share.to_numpy(float),TRADE_MAP_FLOW_COVERAGE_V65,side="left")+1))
    n=min(max(n,20),TRADE_MAP_MAX_EDGES_V65,len(z))
    return z.head(n).copy()

def _great_circle_segments_v68(lon0:float,lat0:float,lon1:float,lat1:float,n:int=72)->list[tuple[np.ndarray,np.ndarray]]:
    def vec(lon,lat):
        lo=np.deg2rad(lon); la=np.deg2rad(lat)
        return np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],float)
    a=vec(lon0,lat0); b=vec(lon1,lat1); dot=float(np.clip(np.dot(a,b),-1,1)); om=float(np.arccos(dot))
    if om<1e-8:
        lons=np.array([lon0,lon1],float); lats=np.array([lat0,lat1],float)
    else:
        t=np.linspace(0,1,max(8,int(n))); so=np.sin(om)
        V=np.array([(np.sin((1-x)*om)/so)*a+(np.sin(x*om)/so)*b for x in t])
        V=V/np.linalg.norm(V,axis=1)[:,None]
        lons=np.rad2deg(np.arctan2(V[:,1],V[:,0])); lats=np.rad2deg(np.arcsin(np.clip(V[:,2],-1,1)))
    cuts=np.where(np.abs(np.diff(lons))>180)[0]
    segs=[]; st=0
    for k in cuts:
        if k+1-st>=2: segs.append((lons[st:k+1],lats[st:k+1]))
        st=k+1
    if len(lons)-st>=2: segs.append((lons[st:],lats[st:]))
    return segs

def _plot_trade_map_v68(path:Path,balance:pd.DataFrame,flows:pd.DataFrame,coords:dict[str,tuple[float,float]],cu:pd.DataFrame,title:str)->None:
    if balance.empty or flows.empty or not coords: return
    node=balance[balance.country.astype(str).isin(coords)].copy()
    if node.empty: return
    edge=_select_map_edges_v68(flows)
    edge=edge[edge.exporter.astype(str).isin(coords)&edge.importer.astype(str).isin(coords)].copy()
    known=pd.to_numeric(cu.cu_content_pct,errors="coerce").dropna().to_numpy(float) if len(cu) else np.array([])
    vmin=float(np.min(known)) if len(known) else 0; vmax=float(np.max(known)) if len(known) else 1
    cmap=dict(zip(cu.country.astype(str),pd.to_numeric(cu.cu_content_pct,errors="coerce"))) if len(cu) else {}
    fig,ax=plt.subplots(figsize=(13.2,6.6)); _draw_base_map_v68(ax)
    if len(edge):
        f=edge.flow_kt.to_numpy(float); fmax=max(float(np.nanmax(f)),1e-9)
        edge=edge.assign(_w=.45+4.5*np.sqrt(f/fmax),_a=.14+.32*np.sqrt(f/fmax)).sort_values("flow_kt")
        for _,r in edge.iterrows():
            x0,y0=coords[str(r.exporter)]; x1,y1=coords[str(r.importer)]
            col=_copper_edge_color_v68(numeric(r.exporter_cu_pct),vmin,vmax)
            segs=_great_circle_segments_v68(x0,y0,x1,y1)
            for sx,sy in segs:
                ax.plot(sx,sy,color=col,linewidth=float(r["_w"]),alpha=float(r["_a"]),zorder=3,solid_capstyle="round")
            if segs and len(segs[-1][0])>=2:
                sx,sy=segs[-1]
                ax.annotate("",xy=(sx[-1],sy[-1]),xytext=(sx[-2],sy[-2]),arrowprops=dict(arrowstyle="-|>",color=col,lw=max(.45,float(r["_w"])*.55),alpha=float(r["_a"]),mutation_scale=5+1.1*float(r["_w"])),zorder=4)
    bal=pd.to_numeric(node.net_balance_kt,errors="coerce").to_numpy(float)
    mag=np.abs(bal); mx=max(float(np.nanmax(mag)) if len(mag) else 1,1)
    sizes=24+220*np.sqrt(mag/mx)
    colors=np.where(bal>=0,"#2166ac","#b2182b")
    xs=[coords[str(c)][0] for c in node.country]; ys=[coords[str(c)][1] for c in node.country]
    ax.scatter(xs,ys,s=sizes*1.22,c="white",edgecolors="none",alpha=.9,zorder=5)
    ax.scatter(xs,ys,s=sizes,c=colors,edgecolors="black",linewidths=.3,alpha=.93,zorder=6)
    # explicit Cu rings only
    for (_,r),sz in zip(node.iterrows(),sizes):
        c=str(r.country); v=cmap.get(c,math.nan)
        if not np.isfinite(v): continue
        q=.5 if vmax<=vmin else float(np.clip((v-vmin)/(vmax-vmin),0,1))
        x,y=coords[c]; radius=1.7+0.018*np.sqrt(sz)*10; width=.45
        ax.add_patch(Wedge((x,y),radius,0,360,width=width,facecolor="none",edgecolor="0.68",linewidth=.35,zorder=7))
        ax.add_patch(Wedge((x,y),radius,90-360*q,90,width=width,facecolor="#b87333",edgecolor="none",zorder=8))
    # label only largest balance countries
    lab=node.assign(_mag=mag).nlargest(min(10,len(node)),"_mag")
    for _,r in lab.iterrows():
        x,y=coords[str(r.country)]; ax.text(x+2,y+1.5,str(r.country),fontsize=7,zorder=9)
    from matplotlib.lines import Line2D
    leg=[
        Line2D([0],[0],marker="o",color="w",label="Projected surplus",markerfacecolor="#2166ac",markeredgecolor="black",markersize=7),
        Line2D([0],[0],marker="o",color="w",label="Projected shortage",markerfacecolor="#b2182b",markeredgecolor="black",markersize=7),
        Line2D([0],[0],color="#b87333",lw=3,label="Known exporter Cu: copper scale"),
        Line2D([0],[0],color=UNKNOWN_CU_EDGE_COLOR_V65,lw=3,label="Exporter Cu unknown"),
        Line2D([0],[0],color="#b87333",lw=3,label="Explicit Cu estimate: node ring"),
    ]
    ax.legend(handles=leg,loc="lower left",frameon=False,fontsize=8,ncol=2)
    ax.set_title(title,fontsize=12); ax.set_xlim(-180,180); ax.set_ylim(-60,85)
    ax.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.tight_layout(); fig.savefig(path,dpi=280,bbox_inches="tight"); plt.close(fig)


def _plot_trade_validation_v68(path:Path,d:pd.DataFrame,metrics:pd.DataFrame)->None:
    if d.empty: return
    z=d[d.get("validated_20pct",pd.Series(False,index=d.index)).fillna(False).astype(bool)].copy()
    if z.empty: z=d.copy()
    fig,ax=plt.subplots(figsize=(6.8,5.4))
    ax.scatter(z.predicted_gap_kt/1000,z.actual_net_import_kt/1000,s=18,alpha=.6)
    lim=max(float(np.nanmax(np.abs(np.r_[z.predicted_gap_kt.to_numpy(float),z.actual_net_import_kt.to_numpy(float)])))/1000,1)
    ax.plot([-lim,lim],[-lim,lim],linestyle="--",linewidth=.8,color="0.55",label="1:1 reference")
    ax.axhline(0,linewidth=.6,color="0.5"); ax.axvline(0,linewidth=.6,color="0.5")
    met=metrics[metrics.scope=="primary20"] if len(metrics) else pd.DataFrame()
    if len(met):
        r=met.iloc[0]; subtitle=f"Pearson r={numeric(r.pearson_predicted_gap_vs_BACI_net_import):.2f}; Spearman ρ={numeric(r.spearman_predicted_gap_vs_BACI_net_import):.2f}; sign={100*numeric(r.sign_agreement):.0f}%"
        ax.text(.02,.98,subtitle,transform=ax.transAxes,va="top",fontsize=8)
    ax.set_xlabel("Predicted domestic scrap gap (Mt)\npositive = shortage")
    ax.set_ylabel("Observed BACI HS7204 net imports (Mt)")
    ax.set_title("Domestic-gap signal versus observed scrap trade, 2020–2024")
    ax.grid(alpha=.14); fig.tight_layout(); fig.savefig(path,dpi=260,bbox_inches="tight"); plt.close(fig)


def _plot_cu_exposure_v68(path:Path,exposure:pd.DataFrame,scope:str,year:int)->None:
    z=exposure[(exposure.scope==scope)&(exposure.year==int(year))].copy() if len(exposure) else pd.DataFrame()
    z=z[(z.total_import_kt>0)&(z.known_cu_import_kt>0)&np.isfinite(z.known_cu_weighted_mean_pct)].copy()
    if z.empty: return
    fig,ax=plt.subplots(figsize=(7.4,5.3))
    s=25+180*np.sqrt(z.total_import_kt/float(z.total_import_kt.max()))
    ax.scatter(100*z.known_cu_flow_share,z.known_cu_weighted_mean_pct,s=s,alpha=.7,edgecolors="black",linewidths=.3)
    for _,r in z.nlargest(min(10,len(z)),"total_import_kt").iterrows():
        ax.annotate(str(r.importer),(100*r.known_cu_flow_share,r.known_cu_weighted_mean_pct),xytext=(4,3),textcoords="offset points",fontsize=7)
    ax.axvline(50,linestyle=":",linewidth=.8,color="0.55")
    ax.set_xlim(-2,102); ax.set_xlabel("Share of projected imports with explicit exporter Cu data (%)")
    ax.set_ylabel("Flow-weighted Cu among known flows (wt.%)")
    ax.set_title(f"Projected scrap-import Cu exposure, {year} ({scope})")
    ax.grid(alpha=.14); fig.tight_layout(); fig.savefig(path,dpi=260,bbox_inches="tight"); plt.close(fig)


def _plot_main_validation_summary_v68(path:Path,rolling_annual:pd.DataFrame,rolling_country:pd.DataFrame)->None:
    if rolling_country.empty: return
    fig,axs=plt.subplots(1,3,figsize=(13.8,4.25),gridspec_kw={"width_ratios":[1.25,.85,.85]})
    rc=rolling_country.copy(); valid=rc.validated_20pct.astype("boolean").fillna(False).astype(bool)
    latest=pd.to_numeric(rc.latest_G_kt,errors="coerce").fillna(0)
    sizes=18+220*np.sqrt(latest/max(float(latest.max()),1))
    axs[0].scatter(100*rc.confirmatory_conditional_scrap_wape,100*rc.confirmatory_end_to_end_scrap_wape,s=sizes,c=np.where(valid,"#2f6f9f","0.74"),alpha=.76,edgecolors="white",linewidths=.4)
    axs[0].axvline(20,linestyle="--",linewidth=.8); axs[0].axhline(20,linestyle="--",linewidth=.8)
    axs[0].set_xlabel("Conditional WAPE (%)"); axs[0].set_ylabel("End-to-end WAPE (%)"); axs[0].set_title("Country-level 2020–2024 final OOS validation"); axs[0].grid(alpha=.12)
    for _,r in rc[valid].nlargest(min(7,int(valid.sum())),"latest_G_kt").iterrows():
        axs[0].annotate(str(r.country),(100*r.confirmatory_conditional_scrap_wape,100*r.confirmatory_end_to_end_scrap_wape),xytext=(3,3),textcoords="offset points",fontsize=6.8)
    va=rolling_annual.merge(rc[["country","validated_20pct"]],on="country",how="left")
    va=va[(va.validated_20pct.astype("boolean").fillna(False))&(va.fold=="2020-2024")].copy()
    metrics=[]
    for lab,col in [("Conditional","conditional_G_forecast_kt"),("End-to-end","end_to_end_G_forecast_kt"),("Persistence","scrap_persistence_forecast_kt")]:
        metrics.append((lab,100*_pooled_metric_v60(va,"actual_G_kt",col) if len(va) else math.nan))
    bx=np.arange(len(metrics)); bars=axs[1].bar(bx,[v for _,v in metrics],width=.62)
    axs[1].set_xticks(bx,[k for k,_ in metrics],rotation=20); axs[1].set_ylabel("Pooled 2020–2024 WAPE (%)"); axs[1].set_title("End-to-end ≤20% forecasting domain")
    for b,(_,v) in zip(bars,metrics):
        if np.isfinite(v): axs[1].text(b.get_x()+b.get_width()/2,b.get_height()+.25,f"{v:.2f}%",ha="center",fontsize=8)
    ymax=max([v for _,v in metrics if np.isfinite(v)]+[10]); axs[1].set_ylim(0,ymax*1.22); axs[1].grid(axis="y",alpha=.12)
    vals=[int(valid.sum()),int(rc.validated_15pct.astype("boolean").fillna(False).sum())]
    shares=[]; den=float(latest.sum())
    for col in ["validated_20pct","validated_15pct"]:
        m=rc[col].fillna(False).astype(bool); shares.append(100*float(pd.to_numeric(rc.loc[m,"latest_G_kt"],errors="coerce").fillna(0).sum())/den if den>0 else math.nan)
    x=np.arange(2); bars=axs[2].bar(x,shares,width=.58)
    axs[2].set_xticks(x,["E2E ≤20% primary","Legacy 15%"]); axs[2].set_ylim(0,100); axs[2].set_ylabel("2024 modeled scrap covered (%)"); axs[2].set_title("Forecasting-domain coverage")
    for b,n in zip(bars,vals): axs[2].text(b.get_x()+b.get_width()/2,b.get_height()+1.7,f"{b.get_height():.1f}%\n{n} countries",ha="center",fontsize=8)
    axs[2].grid(axis="y",alpha=.12)
    fig.suptitle("Validation and coverage of the steel-scrap forecasting domain",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(path,dpi=270,bbox_inches="tight"); plt.close(fig)



def _plot_three_stage_validation_v75(path:Path, rolling_annual:pd.DataFrame, rolling_country:pd.DataFrame, trade_edges:pd.DataFrame)->None:
    """Paper-facing validation: Null scrap -> End-to-end scrap -> national gross trade."""
    if rolling_annual.empty or rolling_country.empty: return
    valid=set(rolling_country.loc[rolling_country.validated_20pct.astype("boolean").fillna(False).astype(bool),"country"].astype(str))
    va=rolling_annual[(rolling_annual.fold=="2020-2024") & rolling_annual.country.astype(str).isin(valid)].copy()
    if va.empty: return
    fig,axs=plt.subplots(1,3,figsize=(13.8,4.25))
    def _scatter_scrap(ax,pred_col,title):
        z=va[["actual_G_kt",pred_col]].apply(pd.to_numeric,errors="coerce").dropna(); x=z.actual_G_kt.to_numpy(float)/1000.; y=z[pred_col].to_numpy(float)/1000.
        lim=max(float(np.nanmax(np.r_[x,y])) if len(z) else 1.,1e-6); ax.scatter(x,y,s=17,alpha=.58); ax.plot([0,lim],[0,lim],linestyle="--",linewidth=.9); ax.set_xlim(0,lim*1.03); ax.set_ylim(0,lim*1.03)
        ax.set_xlabel("Observed scrap generation (Mt)"); ax.set_ylabel("Predicted scrap generation (Mt)"); w=100*_wape_arrays_v64(z.actual_G_kt,z[pred_col]) if len(z) else math.nan; ax.set_title(f"{title}\nWAPE = {w:.1f}%"); ax.grid(alpha=.12)
    _scatter_scrap(axs[0],"scrap_persistence_forecast_kt","A  Null model")
    _scatter_scrap(axs[1],"end_to_end_G_forecast_kt","B  End-to-end model")
    nt=_national_trade_from_edges_v75(trade_edges)
    if len(nt):
        # Keep the paper-facing trade panel consistent with the other figures:
        # show only countries that are observed net importers over 2020-2024.
        # Collapse the five OOS country-years to one mean point per country so
        # repeated observations from large countries do not dominate visually.
        cols=["observed_import_kt","predicted_import_kt","observed_export_kt","predicted_export_kt"]
        navg=(nt.groupby("country",as_index=False)[cols].mean())
        navg["observed_net_import_kt"]=navg.observed_import_kt-navg.observed_export_kt
        navg=navg[navg.observed_net_import_kt>0].copy()
        navg=navg[np.isfinite(navg.observed_import_kt)&np.isfinite(navg.predicted_import_kt)].copy()
        if len(navg):
            oi=navg.observed_import_kt.to_numpy(float)/1000.; pi=navg.predicted_import_kt.to_numpy(float)/1000.
            axs[2].scatter(oi,pi,s=24,alpha=.68)
            lim=max(float(np.nanmax(np.r_[oi,pi])),1e-6)
            axs[2].plot([0,lim],[0,lim],linestyle="--",linewidth=.9)
            axs[2].set_xlim(0,lim*1.03); axs[2].set_ylim(0,lim*1.03)
            r2=_r2_log1p_v75(navg.observed_import_kt.to_numpy(float),navg.predicted_import_kt.to_numpy(float))
            w=100*float(np.sum(np.abs(navg.predicted_import_kt-navg.observed_import_kt))/max(float(np.sum(navg.observed_import_kt)),1e-12))
            axs[2].set_xlabel("Observed mean gross imports, 2020–2024 (Mt)")
            axs[2].set_ylabel("Predicted mean gross imports, 2020–2024 (Mt)")
            axs[2].set_title(f"C  Net-importing countries\nWAPE = {w:.1f}%, $R^2_{{log}}$ = {r2:.2f}, n = {len(navg)}")
            axs[2].grid(alpha=.12)
        else:
            axs[2].text(.5,.5,"No net-importing countries available",ha="center",va="center",transform=axs[2].transAxes)
            axs[2].set_title("C  Net-importing countries")
    else:
        axs[2].text(.5,.5,"Trade validation unavailable",ha="center",va="center",transform=axs[2].transAxes); axs[2].set_title("C  Net-importing countries")
    fig.suptitle("Final out-of-sample validation, 2020–2024",fontsize=12); fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(path,dpi=270,bbox_inches="tight"); plt.close(fig)

def _plot_representative_fits_v68(path:Path,master:pd.DataFrame,model_map:dict[str,Any],rolling_country:pd.DataFrame,e2e:pd.DataFrame,hist_end:int)->None:
    if rolling_country.empty: return
    top=rolling_country[rolling_country.validated_20pct.astype("boolean").fillna(False)].nlargest(4,"latest_G_kt").country.astype(str).tolist()
    if not top: return
    fig,axs=plt.subplots(2,2,figsize=(12.0,7.3),sharex=True); axs=np.ravel(axs)
    for ax,c in zip(axs,top):
        m=master[(master.country.astype(str)==c)&(master.year<=hist_end)].sort_values("year")
        if m.empty or c not in model_map: continue
        obs=pd.Series(pd.to_numeric(m.G,errors="coerce").to_numpy(float),index=m.year.to_numpy(int)); oma=calendar_ma(obs,5)
        fitmap=model_map[c]["historical_fit"]; fy=sorted(fitmap); fs=pd.Series([fitmap[y] for y in fy],index=fy); fma=calendar_ma(fs,5)
        ax.plot(m.year,pd.to_numeric(m.G,errors="coerce")/1000,linewidth=.65,alpha=.28,label="Observed annual")
        ax.plot(oma.index,oma.values/1000,linewidth=1.9,label="Observed MA5")
        ax.plot(fy,np.asarray([fitmap[y] for y in fy])/1000,linewidth=.65,alpha=.28,label="Fitted annual")
        ax.plot(fma.index,fma.values/1000,linewidth=1.5,linestyle="--",label="Fitted MA5")
        ee=e2e[e2e.country.astype(str)==c].sort_values("year")
        if len(ee): ax.plot(ee.year,ee.end_to_end_G_forecast_kt/1000,marker="o",markersize=1.6,linewidth=1.15,label="2020–24 E2E OOS")
        ax.axvspan(2020,2024,alpha=.045); ax.set_title(c); ax.set_ylabel("Mt"); ax.grid(alpha=.11)
    for ax in axs[-2:]: ax.set_xlabel("Year")
    handles,labels=axs[0].get_legend_handles_labels(); fig.legend(handles,labels,loc="lower center",ncol=5,fontsize=7.5,frameon=False)
    fig.suptitle("Historical fit and final out-of-sample performance in major validated producers",fontsize=12)
    fig.tight_layout(rect=(0,.055,1,.95)); fig.savefig(path,dpi=270,bbox_inches="tight"); plt.close(fig)


def _run_trade_cu_v68(future:pd.DataFrame,rolling_country:pd.DataFrame,gap_oos:pd.DataFrame,hist_end:int,baci_dir:Path|None,cu_csv:str|None,coord_path:Path|None,master:pd.DataFrame|None=None)->dict[str,Any]:
    empty=pd.DataFrame()
    out={"status":"skipped","skip_reason":"BACI directory not found","prior":empty,"national_trade":empty,"trade_qa":empty,"trade_validation":empty,"trade_validation_metrics":empty,"bilateral_validation":empty,"bilateral_validation_metrics":empty,"bilateral_validation_diag":empty,"trade_2024_benchmark":empty,"trade_2024_benchmark_metrics":empty,"targets":empty,"flows":empty,"ras_diag":empty,"cu":_load_cu_estimates_v68(cu_csv),"cu_exposure":empty,"coords":_load_coordinates_v68(coord_path),"prior_years":[]}
    if baci_dir is None:
        # National Yearbook-first trade can still be exported without BACI.
        if master is not None:
            yrs=sorted(set(pd.to_numeric(master.year,errors="coerce").dropna().astype(int)))
            out["national_trade"]=_build_yearbook_first_national_trade_v70(master,None,yrs)
            out["trade_qa"]=_trade_data_qa_v70(out["national_trade"],empty,rolling_country,hist_end)
        return out
    prior,years=_recent_baci_prior_v68(baci_dir,hist_end)
    out["prior"]=prior; out["prior_years"]=years
    if hist_end==2024 and (list(years)!=list(range(2020,2025)) or any(_load_baci_hs7204_year_v68(baci_dir,y).empty for y in range(2020,2025))):
        raise RuntimeError("The publication trade prior requires actual BACI HS7204 for all years 2020 to 2024")
    if master is not None:
        yrs=sorted(set(pd.to_numeric(master.year,errors="coerce").dropna().astype(int)))
        out["national_trade"]=_build_yearbook_first_national_trade_v70(master,baci_dir,yrs)
        out["trade_qa"]=_trade_data_qa_v70(out["national_trade"],prior,rolling_country,hist_end)
    if prior.empty:
        out["skip_reason"]="No BACI HS7204 prior could be loaded"; return out
    tv,tm=_trade_validation_v68(gap_oos,rolling_country,baci_dir)
    bv,bm,bd=_bilateral_trade_backtest_v73(gap_oos,rolling_country,baci_dir)
    bench24,bench24m=_trade_2024_persistence_benchmark_v75(baci_dir,rolling_country,bv)
    p20=_future_trade_targets_v68(future,rolling_country,"validated_20pct","primary20")
    targets=p20.copy() if len(p20) else empty
    flows,diag=_build_future_netbalance_kl_v72(targets,prior)
    flows_cu,exposure=_add_cu_to_trade_v68(flows,out["cu"])
    out.update({"status":"ok","skip_reason":"","trade_validation":tv,"trade_validation_metrics":tm,"bilateral_validation":bv,"bilateral_validation_metrics":bm,"bilateral_validation_diag":bd,"trade_2024_benchmark":bench24,"trade_2024_benchmark_metrics":bench24m,"targets":targets,"flows":flows_cu,"ras_diag":diag,"cu_exposure":exposure})
    return out


def _self_test_v68_trade()->None:
    """Synthetic exact-recovery and scale/order checks for the net-balance KL layer."""
    rng=np.random.default_rng(20260923)
    P=rng.lognormal(mean=2.0,sigma=1.0,size=(7,7)); np.fill_diagonal(P,0.0)
    lam_true=rng.normal(0.0,1.2,size=7); lam_true-=float(np.mean(lam_true))
    Xtrue=_kl_matrix_from_lambda_v72(P,lam_true)
    g=Xtrue.sum(axis=0)-Xtrue.sum(axis=1)
    X,_,a=_solve_netbalance_kl_coordinate_v72(P,g,abs_tol=1e-10,rel_tol=1e-12,max_sweeps=10000)
    Xr,_,b=_solve_netbalance_kl_coordinate_v72(P,g,order="reverse",abs_tol=1e-10,rel_tol=1e-12,max_sweeps=10000)
    Xs,_,c=_solve_netbalance_kl_scipy_v72(P,g,abs_tol=1e-10,rel_tol=1e-12,max_iter=5000)
    exact=_matrix_relative_l1_v72(X,Xtrue); reverse=_matrix_relative_l1_v72(X,Xr); scipy_diff=_matrix_relative_l1_v72(X,Xs)
    scale=1e6
    Xscale,_,d=_solve_netbalance_kl_coordinate_v72(P*scale,g*scale,abs_tol=1e-5,rel_tol=1e-12,max_sweeps=10000)
    scale_diff=_matrix_relative_l1_v72(Xscale/scale,X)
    if not all([a["converged"],b["converged"],c["converged"],d["converged"]]):
        raise AssertionError("Required net-balance KL self-test solver did not converge")
    if max(exact,reverse,scipy_diff,scale_diff)>1e-8:
        raise AssertionError(f"Net-balance KL self-test mismatch: exact={exact:.3e}, reverse={reverse:.3e}, scipy={scipy_diff:.3e}, scale={scale_diff:.3e}")
    # Partial 24-only quadratic modified RAS: modeled constraints exact;
    # external-to-external flows unchanged, even when modeled aggregate != 0.
    p2=rng.lognormal(2.,.65,size=(9,9));np.fill_diagonal(p2,0.)
    g2=np.array([18.,-12.,8.],float)  # sum=+14, deliberately nonzero
    y2,lam2,info2=_solve_partial_ras_coordinate_v149(p2,g2,3,abs_tol=1e-9,rel_tol=1e-12)
    y2r,_,info2r=_solve_partial_ras_coordinate_v149(p2,g2,3,order="reverse",abs_tol=1e-9,rel_tol=1e-12)
    y2s,_,info2s=_solve_partial_ras_scipy_v149(p2,g2,3,abs_tol=1e-9,rel_tol=1e-12)
    assert info2["converged"] and info2r["converged"] and info2s["converged"]
    assert np.max(np.abs(y2.sum(axis=0)[:3]-y2.sum(axis=1)[:3]-g2))<1e-7
    assert np.max(np.abs(y2[3:,3:]-p2[3:,3:]))<1e-8
    assert abs(float((y2.sum(axis=0)-y2.sum(axis=1)).sum()))<1e-9
    assert np.max(np.abs(lam2[3:]))==0.
    assert _matrix_relative_l1_v72(y2,y2r)<1e-8 and _matrix_relative_l1_v72(y2,y2s)<1e-8
    # Cu aggregation contract remains unchanged.
    f=pd.DataFrame({"scope":["x","x"],"year":[2035,2035],"exporter":["Japan","Unknown"],"importer":["A","A"],"flow_kt":[2.,3.],"is_rest_of_world_edge":[False,False]})
    cu=_load_cu_estimates_v68(None); _,e=_add_cu_to_trade_v68(f,cu)
    assert len(e)==1 and abs(float(e.iloc[0].known_cu_flow_share)-0.4)<1e-9
    print(f"[KL SELF-TEST] passed | exact={exact:.2e}, reverse={reverse:.2e}, SciPy={scipy_diff:.2e}, scale={scale_diff:.2e}")

# =============================================================================
# V152: authoritative GEM capacity + preserved legacy historical production
# =============================================================================
GEM_CAPACITY_FILENAME_V152 = "01_steel_prod_capacity_by_year_GEM_June_2026_worldsteel_aligned.csv"
LEGACY_PANEL_REL_V152 = "results_shared3_centered5_absolute/tables/01_country_panel_used.csv"
CAPACITY_FIELDS_V152 = ["eaf_capacity", "bof_capacity"]


def _resolve_gem_capacity_v152(explicit):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    roots = list(dict.fromkeys([SCRIPT_DIR.resolve(), Path.cwd().resolve(),
                                (SCRIPT_DIR.parent / "save2" / "steel").resolve(),
                                SCRIPT_DIR.parent.resolve()]))
    # Prefer the known extractor output, then the file beside this script.
    for root in roots:
        for p in (root / "capacity_comparison_output" / GEM_CAPACITY_FILENAME_V152,
                  root / GEM_CAPACITY_FILENAME_V152):
            if p.is_file():
                return p.resolve()
    steel = SCRIPT_DIR.parent / "save2" / "steel"
    found = sorted(set(p.resolve() for p in steel.rglob(GEM_CAPACITY_FILENAME_V152))) if steel.is_dir() else []
    if found and len({sha256_file(p) for p in found}) == 1:
        return found[0]
    raise FileNotFoundError(f"Place {GEM_CAPACITY_FILENAME_V152} beside this script or pass --gem-capacity-csv PATH. Conflicting candidates: {found}")


def _read_gem_capacity_v152(path, forecast_end):
    raw = pd.read_csv(path, encoding="utf-8-sig")
    cols = {"Country":"country", "Year":"year", "EAF steel capacity (ttpa)":"eaf_capacity",
            "BOF/Other steel capacity (ttpa)":"bof_capacity", "Total steel capacity (ttpa)":"total_capacity"}
    if not set(cols).issubset(raw.columns):
        raise ValueError(f"Unexpected GEM CSV schema: {list(raw.columns)}")
    d = raw[list(cols)].rename(columns=cols).copy()
    d["country"] = _canonical_country_v60(d.country)
    for col in ["year", *CAPACITY_FIELDS_V152, "total_capacity"]:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if d.country.isna().any() or d.country.str.strip().eq("").any() or not np.isfinite(d[["year", *CAPACITY_FIELDS_V152, "total_capacity"]].to_numpy(float)).all():
        raise ValueError("Missing/nonfinite GEM data")
    if (d.year % 1 != 0).any() or (d[[*CAPACITY_FIELDS_V152,"total_capacity"]] < 0).any().any():
        raise ValueError("Invalid GEM year or negative capacity")
    d.year = d.year.astype(int)
    if d.duplicated(["country","year"]).any():
        raise ValueError("Duplicate GEM country/year after harmonization")
    if not np.allclose(d.eaf_capacity + d.bof_capacity, d.total_capacity, rtol=0, atol=1e-6):
        raise ValueError("GEM route capacity sum does not match total capacity")
    expected = pd.MultiIndex.from_product([sorted(d.country.unique()), range(2000, forecast_end+1)], names=["country","year"])
    missing = expected.difference(pd.MultiIndex.from_frame(d[["country","year"]]))
    if len(missing):
        raise ValueError(f"Incomplete GEM panel through {forecast_end}: {list(missing[:10])}")
    return d[["country","year",*CAPACITY_FIELDS_V152]].sort_values(["country","year"]).reset_index(drop=True)


def _merge_gem_capacity_v152(legacy, gem, hist_end, forecast_end):
    # Keep historical production/other legacy data; never treat old future
    # production projections as historical observations. GEM owns all capacity
    # from 2000 onward, including genuine zero values.
    keys = ["country","year"]
    old = legacy.copy()
    old["country"] = _canonical_country_v60(old.country)
    if old.duplicated(keys).any():
        raise ValueError("Duplicate legacy country/year")
    historical_other = old.drop(columns=CAPACITY_FIELDS_V152)
    historical_other = historical_other[historical_other.year <= hist_end].copy()
    cap = pd.concat([old.loc[old.year < 2000, keys+CAPACITY_FIELDS_V152],
                     gem.loc[gem.year.between(2000,forecast_end),keys+CAPACITY_FIELDS_V152]],ignore_index=True)
    merged = cap.merge(historical_other,on=keys,how="outer",validate="one_to_one")
    merged = merged.sort_values(keys).reset_index(drop=True)
    # All historical route-production values must survive exactly.
    for col in ["eaf_production","bof_production"]:
        if col in historical_other:
            h=historical_other.set_index(keys)[col].sort_index()
            got=merged.set_index(keys)[col].reindex(h.index)
            if not np.allclose(h.to_numpy(float),got.to_numpy(float),equal_nan=True,rtol=0,atol=0):
                raise AssertionError(f"Historical production changed: {col}")
    # Compare overlapping capacity values against the actual legacy input.
    # Missing old observations remain missing, not artificial zeros.
    audit = gem.loc[gem.year.between(2000,forecast_end)].merge(old[keys+CAPACITY_FIELDS_V152],on=keys,how="outer",suffixes=("_gem","_legacy"),validate="one_to_one")
    audit = audit[audit.year.between(2000,forecast_end)].copy()
    for c in CAPACITY_FIELDS_V152:
        audit[c+"_difference_ktpa"] = audit[c+"_gem"] - audit[c+"_legacy"]
    legacy_only = sorted(set(old.country.dropna())-set(gem.country.dropna()))
    print(f"[GEM CAPACITY] authoritative 2000-{forecast_end}; countries={gem.country.nunique()}; legacy-only countries without new capacity={legacy_only}")
    return merged,audit


def _capacity_horizon_QA_v152(master, model_map, hist_end, forecast_end,
                              prod_methods, tsu_methods, window, sensitivity,
                              demand_model, future, rolling_country, build):
    # Counterfactual: use exactly the same new-history calibration, domain,
    # kernels and policy, but freeze both capacity routes at 2030 thereafter.
    # This isolates horizon truncation, not differences between GEM vintages.
    if forecast_end <= 2030:
        return
    frozen = master.copy()
    cap2030 = frozen.loc[frozen.year.eq(2030)].set_index("country")
    m = frozen.year.gt(2030)
    for col in CAPACITY_FIELDS_V152:
        frozen.loc[m,col] = frozen.loc[m,"country"].map(cap2030[col])
    up = _forecast_future_upstream_v62(frozen,list(model_map),hist_end,forecast_end,prod_methods,tsu_methods,window)
    base = _add_future_scrap_gap_v60(_forecast_scrap_from_models_v60(model_map,up,hist_end,sensitivity),demand_model)
    fields = ["Q_forecast_kt","TSU_forecast_kt","eaf_production_forecast_kt","bof_production_forecast_kt",
              "scrap_generation_forecast_kt","scrap_use_requirement_forecast_kt","domestic_scrap_gap_forecast_kt"]
    keys=["country","year"]
    z = future[keys+fields].merge(base[keys+fields],on=keys,how="outer",suffixes=("_full","_freeze2030"),validate="one_to_one",indicator=True)
    if not z["_merge"].eq("both").all():
        raise AssertionError("Capacity-horizon QA scenarios have different country-year support")
    z=z.drop(columns="_merge")
    for c in fields:
        z[c+"_change"] = z[c+"_full"]-z[c+"_freeze2030"]
        if not np.allclose(z.loc[z.year.le(2030),c+"_change"],0,rtol=0,atol=1e-6,equal_nan=False):
            raise AssertionError(f"Horizon-only change before 2031: {c}")
    keep=set(rolling_country.loc[rolling_country.validated_20pct,"country"].astype(str))
    z["retained_domain"] = z.country.isin(keep)
    z.to_csv(build/"QA_capacity_horizon_country_year.csv",index=False)
    e=z[z.year.eq(forecast_end)].copy()
    e.to_csv(build/"QA_capacity_horizon_final_year.csv",index=False)
    summary=[]
    for scope,sub in [("all_modeled",e),("retained",e[e.retained_domain])]:
        row={"scope":scope,"year":forecast_end,"n_countries":sub.country.nunique()}
        for c in fields:
            for k in ("full","freeze2030","change"):
                row[c.replace("_kt","")+"_"+k+"_Mt"] = float(sub[c+"_"+k].sum(min_count=1)/1000)
        summary.append(row)
    pd.DataFrame(summary).to_csv(build/"QA_capacity_horizon_summary.csv",index=False)
    print("[CAPACITY HORIZON QA] same model and history, full minus frozen 2030, Mt:")
    print(pd.DataFrame(summary)[["scope","Q_forecast_change_Mt","scrap_generation_forecast_change_Mt","scrap_use_requirement_forecast_change_Mt","domestic_scrap_gap_forecast_change_Mt"]].to_string(index=False))


def _write_v157_QA(validation,rolling_country,prod_bt,future_upstream,future,build):
    folds=list(validation["fold_objects"].values())+[validation["final_tsu_fold"]]
    candidates=pd.concat([f["tsu_diag"] for f in folds],ignore_index=True)
    modeled=set(rolling_country.country.astype(str))
    retained=set(rolling_country.loc[rolling_country.validated_20pct.astype(bool),"country"].astype(str))
    candidates=candidates[candidates.country.isin(modeled)].copy()
    candidates["retained_final_domain"]=candidates.country.isin(retained)
    candidates["functional_form"]=np.where(candidates.method.eq("loglinear"),"exponential","linear")
    candidates["a_Mt"]=candidates.a_kt/1000.
    candidates["b_Mt_per_year_or_per_year"]=np.where(candidates.method.eq("loglinear"),candidates.b,candidates.b/1000.)
    candidates.to_csv(build/"QA_TSU_extrapolation_candidates.csv",index=False)
    selected=candidates[candidates.selected].copy()
    selected.to_csv(build/"QA_TSU_extrapolation_coefficients.csv",index=False)
    history=pd.concat([f["history_df"] for f in folds],ignore_index=True)
    history=history[history.country.isin(modeled)]
    history.to_csv(build/"QA_TSU_reconstructed_history_by_origin.csv",index=False)
    # Assert selected coefficients reproduce every extrapolated value.
    pre=history[history.year<history.first_usable_tsu_year]
    for (c,o),h in pre.groupby(["country","as_of_year"]):
        z=selected[(selected.country==c)&(selected.as_of_year==o)]
        if len(z)!=1: raise AssertionError(f"Missing/duplicate TSU coefficients: {c} {o}")
        r=z.iloc[0]; x=h.year.to_numpy(float)-float(r.t0_year)
        pred=float(r.a_kt)*np.exp(float(r.b)*x) if r.method=="loglinear" else float(r.a_kt)+float(r.b)*x
        if not np.allclose(pred,h.tsu_model_input_kt.to_numpy(float),rtol=1e-11,atol=1e-6):
            raise AssertionError(f"TSU coefficients do not reproduce prehistory: {c} {o}")
    back=prod_bt[prod_bt.model.eq("capacity_delta_anchored")].copy().rename(columns={"predicted_Q_kt":"Q_forecast_kt"})
    back["stage"]="backtest"
    fut=future_upstream.copy();fut["stage"]="projection"
    cols=["stage","country","origin","year","Q_anchor_kt","Q_anchor_year","Q_forecast_kt","eaf_production_forecast_kt","bof_production_forecast_kt","other_production_forecast_kt","route_anchor_eaf_raw_kt","route_anchor_bof_raw_kt","route_anchor_eaf_year","route_anchor_bof_year","route_anchor_scale","route_anchor_eaf_kt","route_anchor_bof_kt","route_anchor_other_kt","route_anchor_raw_sum_minus_Q_kt","legacy_unclipped_total_forecast_kt","route_nonnegativity_correction_kt","route_consistency_residual_kt"]
    qa=pd.concat([back.reindex(columns=cols),fut.reindex(columns=cols)],ignore_index=True)
    qa["Q_change_vs_legacy_kt"]=qa.Q_forecast_kt-qa.legacy_unclipped_total_forecast_kt
    qcols=["eaf_production_forecast_kt","bof_production_forecast_kt","other_production_forecast_kt"]
    if not np.isfinite(qa[["Q_forecast_kt",*qcols]].to_numpy(float)).all() or (qa[qcols]<0).any().any():
        raise AssertionError("Nonfinite or negative operational route forecast")
    if not np.allclose(qa.Q_forecast_kt,qa[qcols].sum(axis=1),rtol=1e-12,atol=1e-6):
        raise AssertionError("Operational production route identity failed")
    qa.to_csv(build/"QA_production_route_consistency.csv",index=False)
    print(f"[V157 QA] {len(selected)} TSU selections; {len(qa)} route forecasts; maximum route residual {qa.route_consistency_residual_kt.abs().max():.3g} kt")
    # Optional old-run comparison: exact previous result path; no effect on model.
    old=PIPELINE_OUTPUT_DIR.parent/"steel_scrap_forward_pipeline_v154_direct_validation_anchored_projection_GEM2026_full_capacity_results"
    old_by=old/"43_rolling_origin_validation_by_country.csv"; old_future=old/"22_future_scrap_generation_and_gap_2025_2035.csv"
    if old_by.is_file() and old_future.is_file():
        by=pd.read_csv(old_by); f=pd.read_csv(old_future)
        keys=["country","final_2020_2024_conditional_scrap_wape","final_2020_2024_end_to_end_scrap_wape","validated_20pct"]
        diff=by[keys].merge(rolling_country[keys],on="country",how="outer",suffixes=("_v154","_v157"))
        for k in keys[1:3]: diff[k+"_delta"]=diff[k+"_v157"]-diff[k+"_v154"]
        diff.to_csv(build/"QA_V154_vs_V157_validation.csv",index=False)
        cols=["country","year","scrap_generation_forecast_kt","scrap_use_requirement_forecast_kt"]
        diff=f[cols].merge(future[cols],on=["country","year"],how="outer",suffixes=("_v154","_v157"))
        for k in cols[2:]: diff[k+"_delta"]=diff[k+"_v157"]-diff[k+"_v154"]
        diff.to_csv(build/"QA_V154_vs_V157_projection.csv",index=False)
    else:
        print("[V157 QA] Prior V154 result directory absent; optional cross-version CSVs skipped.")


def main()->int:
    global FIT_YEAR_MAX, FINAL_TEST_END, OUTPUT_DIR
    args=parse_args_v60()
    _self_test_v40(); _self_test_v47(); _self_test_v48(); _self_test_v50(); _self_test_v51(); _self_test_v512_runtimefix(); _self_test_v60(); _self_test_v62(); _self_test_v68_trade()

    input_pickle=Path(args.input_pickle).expanduser().resolve() if args.input_pickle else resolve_input_pickle()
    if not input_pickle.is_file(): raise FileNotFoundError(input_pickle)
    legacy_default = SCRIPT_DIR / LEGACY_PANEL_REL_V152
    capacity_path=_resolve_capacity_panel_v62(args.capacity_panel or (str(legacy_default) if legacy_default.is_file() else None))
    gem_capacity_path=_resolve_gem_capacity_v152(args.gem_capacity_csv)
    baci_dir=None if bool(args.skip_trade) else _resolve_baci_dir_v68(args.baci_dir)
    coord_path=_resolve_coordinate_path_v68(args.coordinates)
    core,upstream_meta,qcol,gcol,tsucol,asucol=load_panel(input_pickle)
    legacy_cap=_read_capacity_panel_v60(capacity_path)
    hist_end=_infer_history_end_v60(core)
    FIT_YEAR_MAX=max(hist_end,VALIDATION_FINAL_END); FINAL_TEST_END=VALIDATION_FINAL_END
    forecast_end=int(args.forecast_end)
    if forecast_end < hist_end+1: raise RuntimeError(f"forecast_end={forecast_end} must be after historical end {hist_end}")
    if forecast_end != DEFAULT_FORECAST_END_V62: print(f"[NOTE] User override forecast end = {forecast_end}; V63 default is {DEFAULT_FORECAST_END_V62}.")
    gem_cap=_read_gem_capacity_v152(gem_capacity_path,forecast_end)
    cap, capacity_audit = _merge_gem_capacity_v152(legacy_cap,gem_cap,hist_end,forecast_end)
    print(f"[GEM SOURCE] {gem_capacity_path}")

    OUTPUT_DIR=Path(args.output_dir).expanduser().resolve() if args.output_dir else PIPELINE_OUTPUT_DIR
    use_cache=not args.no_fit_cache
    if use_cache: FIT_CACHE_DIR.mkdir(parents=True,exist_ok=True)
    master=_build_master_panel_v60(core,cap)
    # Paper-facing regional convention: Türkiye is grouped with Europe.
    if "continent" in master.columns:
        master.loc[master["country"].astype(str).eq("Türkiye"), "continent"] = "Europe"
    input_sha=sha256_file(input_pickle); window=max(3,int(args.recent_window))
    print(f"[PATH] core={input_pickle}\n[PATH] capacity={capacity_path}\n[PATH] output={OUTPUT_DIR}")
    print(f"[PATH] BACI HS7204={baci_dir if baci_dir is not None else 'not found / skipped'}")
    print(f"[PATH] trade-map coordinates={coord_path if coord_path is not None else 'not found; tables will still run'}")
    print(f"[HISTORY] through {hist_end}; [FINAL OOS] 2020-2024; [FORECAST] {hist_end+1}-{forecast_end}")

    build=create_local_build_dir("steel_scrap_forward_v157_tsu_B_unbounded_route_consistent_")
    try:
        # 1) Structural scrap validation is unchanged from V51/V61.
        validation=_fit_scrap_validation_v60(core,input_sha,args.workers,bool(args.quick),use_cache,bool(args.rebuild_fits),bool(args.exclude_tsu_identity_fail))
        errors=validation["raw_errors"]
        if errors.empty:
            errors=pd.DataFrame(columns=["country","cutoff","K","error","traceback"])
        errors.to_csv(build/"QA_kernel_fit_errors.csv",index=False)
        expected=set()
        for origin, annual in validation["annual_by_cutoff"].items():
            eligible=_country_eligibility_v47(annual,{})
            expected.update((str(c),int(origin)) for c in eligible.loc[eligible.eligible_for_fit,"country"])
        scores=validation["pruned_scores"]
        found=set(zip(scores.country.astype(str),scores.cutoff.astype(int)))
        missing_folds=sorted(expected-found)
        pd.DataFrame(missing_folds,columns=["country","origin"]).to_csv(build/"QA_missing_eligible_kernel_folds.csv",index=False)
        if missing_folds:
            raise RuntimeError(f"Eligible country/origin lost all kernel candidates: {missing_folds}. See QA_kernel_fit_errors.csv; refusing silent country loss.")
        if not errors.empty:
            print(f"[V157 QA WARNING] {len(errors)} candidate fit failures; see QA_kernel_fit_errors.csv")
        countries=validation["selection"].country.astype(str).tolist()
        missing_gem = sorted(set(countries)-set(gem_cap.country.astype(str)))
        if missing_gem:
            raise RuntimeError(f"Modeled countries lack GEM capacity coverage: {missing_gem}. Verify country aliases/source; no silent carry-forward.")

        # 2) V63 operational policy is fixed across countries. Candidate backtests remain diagnostic only.
        prod_bt,prod_scores=_build_production_backtests_v62(master,countries,window)
        prod_methods=_select_production_methods_v62(prod_bt,master,countries)

        # 3) TSU is also fixed globally to an observed-level anchor plus response to forecast ΔQ.
        tsu_bt,tsu_scores=_build_tsu_backtests_v62(master,countries,prod_methods,window)
        tsu_methods=_select_tsu_methods_v62(tsu_bt,master,countries)

        # 4) Untouched final 2020-24 upstream + scrap OOS.
        q_oos,t_oos=_selected_upstream_paths_v62(master,countries,VALIDATION_FINAL_ORIGIN,VALIDATION_FINAL_START,VALIDATION_FINAL_END,prod_methods,tsu_methods,window)
        conditional=_selected_conditional_oos_v60(validation)
        e2e=_build_end_to_end_scrap_oos_v60(master,validation,q_oos,t_oos)
        persistence=_scrap_persistence_benchmark_v62(master,countries)

        # 4b) V64 leakage-safe rolling-origin validation across three historical 5-year windows.
        rolling_structural_selection=_rolling_structural_selection_v64(validation)
        rolling_annual=_rolling_scrap_predictions_v64(master,validation,prod_bt,tsu_bt,rolling_structural_selection)
        rolling_folds,rolling_country,rolling_coverage=_rolling_validation_summaries_v64(rolling_annual,master,hist_end)

        # 5) Scrap-use/gap validation follows the selected production path.
        use_bt,use_scores=_scrap_use_backtests_v62(master,countries,prod_methods,window)
        gap_oos,gap_metrics=_gap_oos_v62(use_bt,e2e)

        # 6) Freeze validation, then refit structural scrap model through 2024 and project to 2035.
        full_fit,full_components,full_curves,model_map=_fit_full_history_selected_models_v60(validation,hist_end,bool(args.quick),bool(args.exclude_tsu_identity_fail))
        future_upstream=_forecast_future_upstream_v62(master,list(model_map),hist_end,forecast_end,prod_methods,tsu_methods,window)
        future_scrap=_forecast_scrap_from_models_v60(model_map,future_upstream,hist_end,float(args.tsu_sensitivity))

        # Hard guard: the operational forecast must begin immediately after the
        # final historical year.  With the current core this means 2025, after a
        # full refit through 2024.
        expected_first_forecast_year = hist_end + 1
        if future_upstream.empty or future_scrap.empty:
            raise RuntimeError("Future forecast is empty after final historical refit")
        if int(future_upstream.year.min()) != expected_first_forecast_year:
            raise AssertionError(
                f"Upstream forecast starts at {int(future_upstream.year.min())}, "
                f"expected {expected_first_forecast_year}"
            )
        if int(future_scrap.year.min()) != expected_first_forecast_year:
            raise AssertionError(
                f"Scrap forecast starts at {int(future_scrap.year.min())}, "
                f"expected {expected_first_forecast_year}"
            )
        expected_countries=set(map(str,model_map))
        first_up=set(future_upstream.loc[future_upstream.year==expected_first_forecast_year,"country"].astype(str))
        first_sc=set(future_scrap.loc[future_scrap.year==expected_first_forecast_year,"country"].astype(str))
        missing_up=sorted(expected_countries-first_up)
        missing_sc=sorted(expected_countries-first_sc)
        if missing_up or missing_sc:
            raise AssertionError(
                f"Missing first-year forecast rows: upstream={missing_up}, scrap={missing_sc}"
            )
        print(
            f"[FORECAST CHECK] refit through {hist_end}; first forecast year "
            f"{expected_first_forecast_year}; countries={len(expected_countries)}; "
            f"last forecast year={int(future_scrap.year.max())}"
        )

        demand_model=_fit_scrap_demand_intensity_final_v621(master,hist_end,window)
        future=_add_future_scrap_gap_v60(future_scrap,demand_model)
        # preserve upstream provenance columns that _forecast_scrap_from_models_v60 does not copy
        provenance_cols=[c for c in future_upstream.columns if c not in future.columns or c in {"production_method","production_method_note","tsu_method","latest_capacity_source_year","years_since_latest_capacity_observation","eaf_capacity_source_year","bof_capacity_source_year","eaf_capacity_carried_forward","bof_capacity_carried_forward"}]
        prov=future_upstream[["country","year",*sorted(set(provenance_cols)-{"country","year"})]].drop_duplicates(["country","year"])
        future=future.merge(prov,on=["country","year"],how="left",suffixes=("","_upstream"))

        cap_audit=_capacity_quality_audit_v62(master,countries,hist_end)
        summary=_country_validation_summary_v62(master,validation,conditional,e2e,persistence,prod_methods,tsu_methods,prod_bt,tsu_bt,cap_audit)
        summary=summary.merge(full_fit[["country","final_refit_effective_K","alpha_production","beta_sum","full_history_fit_wape"]],on="country",how="left")
        summary["historical_end_year"]=hist_end
        if len(rolling_country):
            rc=rolling_country.drop(columns=[c for c in ["latest_G_kt"] if c in rolling_country.columns])
            summary=summary.merge(rc,on="country",how="left")
        summary=_structural_upstream_classes_v62(summary,master)
        relationship_by_country,relationship_global=_capacity_relationship_statistics_v63(master,countries,hist_end,summary)
        if len(relationship_by_country):
            addcols=[c for c in ["country","corr_capacity_Q_level","corr_dcapacity_dQ","corr_Q_TSU_level","corr_dQ_dTSU","median_Q_capacity_utilization","median_TSU_Q_ratio","capacity_to_Q_predictability","Q_to_TSU_predictability"] if c in relationship_by_country.columns]
            summary=summary.merge(relationship_by_country[addcols],on="country",how="left")
        coverage=_coverage_summary_v62(summary,master,hist_end)
        sanity=_future_sanity_audit_v62(master,future,summary,hist_end)

        # Save exact inputs and a controlled horizon-only comparison before trade.
        cap.to_csv(build/"QA_capacity_panel_used_GEM2026.csv",index=False)
        capacity_audit.to_csv(build/"QA_capacity_legacy_vs_GEM2026.csv",index=False)
        _capacity_horizon_QA_v152(master,model_map,hist_end,forecast_end,prod_methods,tsu_methods,
                                   window,float(args.tsu_sensitivity),demand_model,future,rolling_country,build)

        # 6b) V65 downstream trade/Cu module.  This never changes country fits,
        # upstream forecasts, or applicability classification.
        trade_v68=_run_trade_cu_v68(future,rolling_country,gap_oos,hist_end,baci_dir,args.cu_csv,coord_path,master=master)
        if trade_v68["status"]=="ok":
            print(f"[TRADE] recent BACI prior years={trade_v68['prior_years']}; net-balance KL flow rows={len(trade_v68['flows'])}")
            if len(trade_v68.get("ras_diag",pd.DataFrame())):
                qd=trade_v68["ras_diag"]
                print(f"[TRADE KL QA] max balance residual={pd.to_numeric(qd.max_abs_balance_residual_kt,errors='coerce').max():.3e} kt; max coord/SciPy={pd.to_numeric(qd.coordinate_scipy_matrix_l1_diff,errors='coerce').max():.3e}; max reverse={pd.to_numeric(qd.forward_reverse_matrix_l1_diff,errors='coerce').max():.3e}")
        else:
            print(f"[TRADE SKIP] {trade_v68['skip_reason']}")
        if len(trade_v68.get("trade_qa", pd.DataFrame())):
            q=trade_v68["trade_qa"]
            bad=q[q["qa_issue"].astype(str).ne("ok")]
            if len(bad):
                print("[TRADE QA WARNING] national trade / BACI coverage issues:\n" + bad[["country","qa_issue"]].to_string(index=False))
            primary_bad=q[q.get("validated_20pct",pd.Series(False,index=q.index)).fillna(False).astype(bool) & q["latest_trade_missing"].fillna(True)]
            if len(primary_bad):
                raise RuntimeError("Latest Yearbook-first/BACI-fallback national trade is missing for primary validated countries: " + ", ".join(primary_bad.country.astype(str)))

        # 7) Stable paper-facing outputs.
        _write_v157_QA(validation,rolling_country,prod_bt,future_upstream,future,build)
        _hybrid_publication_QA_v154(rolling_annual,rolling_country,conditional,e2e,future,build)
        validation["pruned_scores"].to_csv(build/"QA_hybrid_candidate_scores.csv",index=False)
        master.to_csv(build/"01_country_year_raw_drivers.csv",index=False)
        validation["selection"].to_csv(build/"02_scrap_model_selection.csv",index=False)
        validation["cv"].to_csv(build/"03_scrap_primary_CV_by_K.csv",index=False)
        prod_bt.to_csv(build/"04_production_backtest_predictions.csv",index=False)
        prod_scores.to_csv(build/"05_production_backtest_scores.csv",index=False)
        prod_methods.to_csv(build/"06_production_method_selection.csv",index=False)
        tsu_bt.to_csv(build/"07_TSU_backtest_predictions.csv",index=False)
        tsu_scores.to_csv(build/"08_TSU_backtest_scores.csv",index=False)
        tsu_methods.to_csv(build/"09_TSU_method_selection.csv",index=False)
        conditional.to_csv(build/"10_conditional_scrap_OOS_2020_2024.csv",index=False)
        e2e.to_csv(build/"11_end_to_end_scrap_OOS_2020_2024.csv",index=False)
        persistence.to_csv(build/"12_scrap_persistence_benchmark_2020_2024.csv",index=False)
        use_bt.to_csv(build/"13_scrap_use_backtest_predictions.csv",index=False)
        use_scores.to_csv(build/"14_scrap_use_backtest_scores.csv",index=False)
        gap_oos.to_csv(build/"15_national_gap_OOS_2020_2024.csv",index=False)
        gap_metrics.to_csv(build/"16_national_gap_OOS_metrics.csv",index=False)
        historical_fit_series=_export_historical_fit_series_v68(master,model_map,hist_end,1990)

        full_fit.to_csv(build/"17_final_full_history_scrap_refit.csv",index=False)
        full_components.to_csv(build/"18_final_kernel_components.csv",index=False)
        full_curves.to_csv(build/"19_final_effective_release_curves.csv",index=False)
        historical_fit_series.to_csv(build/"19a_historical_scrap_fit_series_1990_2024.csv",index=False)
        cap_audit.to_csv(build/"20_capacity_quality_audit.csv",index=False)
        future_upstream.to_csv(build/"21_future_production_and_TSU_2025_2035.csv",index=False)
        future.to_csv(build/"22_future_scrap_generation_and_gap_2025_2035.csv",index=False)
        summary.to_csv(build/"23_country_paper_summary.csv",index=False)
        coverage.to_csv(build/"24_model_applicability_coverage.csv",index=False)
        sanity.to_csv(build/"25_future_forecast_sanity_audit.csv",index=False)

        demand_meta={"available":bool(demand_model.get("available",False)),"coefficients":demand_model.get("coefficients",{}),"fit_through_year":demand_model.get("fit_through_year"),"n_fit_rows":demand_model.get("n_fit_rows"),"definition":"scrap use requirement from EAF+BOF route production; foundry/other persistent use absorbed by country recent-level scaling"}
        (build/"26_scrap_use_requirement_model.json").write_text(json.dumps(demand_meta,indent=2,ensure_ascii=False),encoding="utf-8")

        pfin,tfin=_selected_final_upstream_scores_v62(prod_bt,tsu_bt,prod_methods,tsu_methods)
        pooled={
            "selected_production_final_OOS_wape":_pooled_metric_v60(pfin,"actual_Q_kt","predicted_Q_kt"),
            "selected_TSU_final_OOS_wape":_pooled_metric_v60(tfin,"actual_TSU_kt","predicted_TSU_kt"),
            "conditional_scrap_final_OOS_wape":_pooled_metric_v60(conditional,"actual_G_kt","conditional_G_forecast_kt"),
            "end_to_end_scrap_final_OOS_wape":_pooled_metric_v60(e2e,"actual_G_kt","end_to_end_G_forecast_kt"),
            "scrap_persistence_final_OOS_wape":_pooled_metric_v60(persistence,"actual_G_kt","scrap_persistence_forecast_kt"),
        }
        if len(use_bt):
            uf=use_bt[use_bt.fold_role=="final"]; pooled["scrap_use_requirement_final_OOS_wape"]=_pooled_metric_v60(uf,"actual_scrap_use_kt","predicted_scrap_use_kt")
        if len(gap_metrics):
            pooled["gap_error_normalized_by_total_scrap_use"]=numeric(gap_metrics.iloc[0].gap_error_normalized_by_total_scrap_use)
            pooled["gap_deficit_surplus_sign_accuracy"]=numeric(gap_metrics.iloc[0].deficit_surplus_sign_accuracy)
        (build/"27_pooled_validation_metrics.json").write_text(json.dumps(pooled,indent=2),encoding="utf-8")
        relationship_by_country.to_csv(build/"28_capacity_production_TSU_relationships_by_country.csv",index=False)
        relationship_global.to_csv(build/"29_capacity_production_TSU_relationships_global_summary.csv",index=False)
        rolling_structural_selection.to_csv(build/"40_rolling_origin_structural_selection.csv",index=False)
        rolling_annual.to_csv(build/"41_rolling_origin_validation_annual.csv",index=False)
        rolling_folds.to_csv(build/"42_rolling_origin_validation_by_fold.csv",index=False)
        rolling_country.to_csv(build/"43_rolling_origin_validation_by_country.csv",index=False)
        rolling_coverage.to_csv(build/"44_error_threshold_coverage.csv",index=False)
        trade_v68["prior"].to_csv(build/"45_BACI_HS7204_recent_prior.csv",index=False)
        trade_v68.get("national_trade",pd.DataFrame()).to_csv(build/"45b_national_scrap_trade_yearbook_first_1995_2024.csv",index=False)
        trade_v68.get("trade_qa",pd.DataFrame()).to_csv(build/"45c_trade_data_QA.csv",index=False)
        trade_v68["trade_validation"].to_csv(build/"46_gap_vs_BACI_trade_validation_2020_2024.csv",index=False)
        trade_v68["trade_validation_metrics"].to_csv(build/"47_gap_vs_BACI_trade_validation_metrics.csv",index=False)
        trade_v68.get("bilateral_validation",pd.DataFrame()).to_csv(build/"46b_bilateral_KL_trade_validation_2020_2024.csv",index=False)
        trade_v68.get("bilateral_validation_metrics",pd.DataFrame()).to_csv(build/"47b_bilateral_KL_trade_validation_metrics.csv",index=False)
        trade_v68.get("bilateral_validation_diag",pd.DataFrame()).to_csv(build/"47c_bilateral_KL_trade_validation_diagnostics.csv",index=False)
        trade_v68.get("trade_2024_benchmark",pd.DataFrame()).to_csv(build/"47d_trade_2024_persistence_vs_KL_edges.csv",index=False)
        trade_v68.get("trade_2024_benchmark_metrics",pd.DataFrame()).to_csv(build/"47e_trade_2024_persistence_vs_KL_metrics.csv",index=False)
        # Legacy RAS-named files are retained as compatibility aliases for the current
        # publication-figure script. Their CONTENT now uses the net-balance minimum-KL method.
        trade_v68["targets"].to_csv(build/"48_future_RAS_trade_balance_targets.csv",index=False)
        trade_v68["flows"].to_csv(build/"49_future_RAS_trade_flows.csv",index=False)
        trade_v68["ras_diag"].to_csv(build/"52_future_RAS_trade_diagnostics.csv",index=False)
        # Explicit method-named copies for provenance and future code.
        trade_v68["targets"].to_csv(build/"48_future_netbalance_KL_targets.csv",index=False)
        trade_v68["flows"].to_csv(build/"49_future_netbalance_KL_trade_flows.csv",index=False)
        trade_v68["ras_diag"].to_csv(build/"52_future_netbalance_KL_diagnostics.csv",index=False)
        trade_v68["cu"].to_csv(build/"53_explicit_Cu_estimates_used.csv",index=False)
        trade_v68["cu_exposure"].to_csv(build/"54_Cu_import_exposure.csv",index=False)

        metadata={
            "code_version":PIPELINE_CODE_VERSION,"input_pickle":str(input_pickle),"input_sha256":input_sha,"capacity_panel":str(capacity_path),"GEM_capacity_csv":str(gem_capacity_path),"GEM_capacity_sha256":sha256_file(gem_capacity_path),"legacy_capacity_panel_sha256":sha256_file(capacity_path),
            "upstream_schema_version":upstream_meta.get("schema_version",""),"historical_refit_end":hist_end,"validation_final_OOS":[2020,2024],"future_forecast":[hist_end+1,forecast_end],
            "scrap_generation_policy":"direct_validation_anchored_projection",
            "production_policy":"fixed: reconcile route anchor to observed Q if required; clip each route at zero before summing with fixed nonnegative origin residual",
            "TSU_prehistory_policy":TSU_PREHISTORY_POLICY,
            "TSU_prehistory_candidates":["constant","linear","loglinear"],
            "TSU_prehistory_slope_bounds":None,
            "TSU_prehistory_output_constraint":"finite, nonnegative, <= max(1.75 * fitting maximum, 2 * max(fitting median, 1 kt))",
            "TSU_prehistory_cache_schema":OPTIMIZATION_CACHE_SCHEMA,
            "TSU_policy":"fixed for every country: observed TSU anchor + recent TSU/Q ratio x forecast Q change",
            "candidate_benchmarks":"persistence, level-utilization, hybrid, TSU-last and TSU/Q are retained for diagnostics only and never alter deployment",
            "capacity_resolution":"GEM June 2026 CSV is authoritative for 2000 onward; legacy panel retains historical production only (and pre-2000 capacity if available); complete explicit GEM country-year grid required through forecast end",
            "rolling_validation":"2010-14 cold-start; 2015-19 and 2020-24 retrospective rolling-origin tests; direct scrap release output in both validation settings and candidate holdout selection; final projections alone use exact-origin residual correction",
            "applicability_primary":"BOTH 2020-2024 final-OOS conditional scrap WAPE <=20% AND end-to-end scrap WAPE <=20%; earlier-fold metrics are diagnostics",
            "applicability_sensitivity":"legacy 15% end-to-end / 20% conditional / <=30% worst-fold rule retained only as a diagnostic comparator",
            "national_trade_hierarchy":"national scrap import/export totals: model-ready core (Worldsteel Yearbook first, BACI only as upstream fallback) -> downstream BACI HS7204 fallback only when still missing -> otherwise NaN; missing is never zero-filled",
            "bilateral_trade_validation":"Main validation reports 2020-2024 national gross import/export reconstruction on the end-to-end <=20% paper domain using a fixed 2015-2019 BACI prior. A separate 2024 bilateral benchmark compares pure 2019 trade persistence against net-balance KL, with both methods starting from the identical 2019 BACI matrix; R2 is computed on log1p flows.",
            "future_trade":"Full-country BACI HS7204 network, 2020-2024 prior; modified RAS reciprocal row/column adjustments constrain ONLY selected countries with BOTH conditional and E2E final-OOS WAPE <=20%, target net imports-exports = projected use - generation, other countries free, no ROW",
            "future_trade_external_countries":"All non-modeled BACI countries remain individually represented; their net imports are UNCONSTRAINED. Only the selected modeled countries are updated by reciprocal row/column quadratic modified RAS; external-to-external flows remain equal to the effective BACI prior. No ROW node or external balance adjustment.",
            "Cu_policy":"Panasiuk et al. (2022) SI Table S2 median anchors for Japan, China, Vietnam, Ukraine and the five-country Western-Europe cluster; explicit CSV values may override; no interpolation/network propagation; unknown exporter Cu remains unknown/grey",
            "BACI_dir":str(baci_dir) if baci_dir is not None else None,
            "BACI_prior_years":trade_v68.get("prior_years",[]),
            "trade_status":trade_v68.get("status"),
            "trade_skip_reason":trade_v68.get("skip_reason",""),
        }
        (build/"00_run_metadata.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")

        # 8) More legible publication/diagnostic figures.
        _plot_validation_ladder_v62(build,prod_bt,tsu_bt,prod_methods,tsu_methods,conditional,e2e,persistence)
        _plot_country_validation_rank_v62(build,summary)
        _plot_historical_tsu_coverage_v60(build,future,summary)
        _plot_global_future_balance_v62(build,future,master,hist_end)
        _plot_upstream_selection_v62(build,prod_methods,tsu_methods,summary)
        _plot_coverage_v62(build,coverage)
        _plot_capacity_relationships_v63(build,relationship_by_country,master,countries,hist_end)
        _plot_rolling_validation_v64(build,rolling_folds,rolling_country)
        _plot_threshold_coverage_v64(build,rolling_coverage)
        _plot_representative_fits_v68(build/"66_main_representative_country_fits.png",master,model_map,rolling_country,e2e,hist_end)
        if trade_v68["status"]=="ok":
            _plot_trade_validation_v68(build/"60_gap_vs_BACI_trade_validation.png",trade_v68["trade_validation"],trade_v68["trade_validation_metrics"])
            _plot_three_stage_validation_v75(build/"65_main_validation_summary.png",rolling_annual,rolling_country,trade_v68.get("bilateral_validation",pd.DataFrame()))
            _plot_trade_2024_benchmark_v75(build/"67_trade_2024_persistence_vs_KL.png",trade_v68.get("trade_2024_benchmark",pd.DataFrame()),trade_v68.get("trade_2024_benchmark_metrics",pd.DataFrame()))
            coords_v65=trade_v68["coords"]
            for scope,year,fname in [
                ("primary20",2030,"61_future_trade_Cu_map_primary20_2030.png"),
                ("primary20",forecast_end,"62_future_trade_Cu_map_primary20_2035.png"),
                ("legacy15",forecast_end,"63_future_trade_Cu_map_legacy15_2035.png"),
            ]:
                b=trade_v68["targets"][(trade_v68["targets"].scope==scope)&(trade_v68["targets"].year==int(year))] if len(trade_v68["targets"]) else pd.DataFrame()
                f=trade_v68["flows"][(trade_v68["flows"].scope==scope)&(trade_v68["flows"].year==int(year))] if len(trade_v68["flows"]) else pd.DataFrame()
                _plot_trade_map_v68(build/fname,b,f,coords_v65,trade_v68["cu"],f"Projected HS7204 scrap trade in {year} ({scope})")
            _plot_cu_exposure_v68(build/"64_Cu_import_exposure_primary20_2035.png",trade_v68["cu_exposure"],"primary20",forecast_end)
        if len(gap_oos):
            fig,ax=plt.subplots(figsize=(7.4,4.8)); ax.scatter(gap_oos.actual_gap_kt/1000,gap_oos.predicted_gap_kt/1000,s=18,alpha=.65); lim=np.nanmax(np.abs(np.r_[gap_oos.actual_gap_kt.to_numpy(float),gap_oos.predicted_gap_kt.to_numpy(float)]))/1000 if len(gap_oos) else 1; ax.plot([-lim,lim],[-lim,lim],linestyle="--",linewidth=1); ax.axhline(0,linewidth=.7); ax.axvline(0,linewidth=.7); ax.set_xlabel("Actual national gap (Mt)"); ax.set_ylabel("Predicted national gap (Mt)"); ax.set_title("2020-2024 national scrap-gap validation"); ax.grid(alpha=.15); fig.tight_layout(); fig.savefig(build/"37_gap_validation.png",dpi=240,bbox_inches="tight"); plt.close(fig)
        order=summary.country.astype(str).tolist(); _write_country_pdf_v62(build/"30_all_country_integrated_forecast_report.pdf",order,master,summary,validation,conditional,e2e,full_fit,full_components,full_curves,model_map,future)

        readme=f"""# Integrated steel-scrap forward pipeline V157

## Fixed upstream policy

V63 deliberately removes country-by-country upstream method switching.  The structural scrap-release model is unchanged.

### Production
Every country uses one operational equation:

`Q_hat(t) = max(0,Q_E(origin)+u_E*deltaC_E) + max(0,Q_B(origin)+u_B*deltaC_B) + Q_other(origin)`. Route anchors are proportionally reconciled only if their sum exceeds observed Q; otherwise the nonnegative residual is held fixed.

Thus capacity is used only for changes; the observed production level remains the anchor.  Persistence, absolute capacity x utilization and route-hybrid forecasts are still backtested and exported, but they are diagnostic benchmarks only.  If the fixed capacity-change model performs poorly for a country, that country is reported as poorly predictable from capacity rather than switched to another formula.

### TSU
Every country uses one operational equation:

`TSU_hat(t) = TSU(origin) + r_recent * [Q_hat(t)-Q(origin)]`,

where `r_recent` is the ratio of sums of recent TSU and Q over jointly valid observations.  Last-TSU and absolute TSU/Q forecasts remain diagnostic benchmarks only.

### Early TSU reconstruction
The B policy uses constant, linear and loglinear candidates with unpenalized pseudo-holdout WAPE. Only candidates admissible over the complete early extrapolation interval are eligible. No quadratic, complexity penalty, tolerance, linear slope bounds or exponential growth bounds. Linear and loglinear slopes are estimated by ordinary least squares in the original and logarithmic spaces, respectively, without clipping. The existing output plausibility checks are retained. QA_TSU_extrapolation_candidates.csv and QA_TSU_extrapolation_coefficients.csv document the actual fitted parameters and rejection reasons.

### Rolling-origin validation
The retrospective rolling-origin evaluation and candidate holdout selection use direct release model output. Final operational projections alone condition modeled changes on the final reconstructed generation level (constant origin residual, clipped at zero); the direct projection and same-model hypothetical anchored backtests are exported as sensitivity diagnostics. The direct validation WAPE does not validate the anchored scenario. Production and TSU retain their separate observed-level forecast rules. `40_rolling_origin_structural_selection.csv` records how K was selected using only information available before each test fold. `41_rolling_origin_validation_annual.csv`, `42_rolling_origin_validation_by_fold.csv`, and `43_rolling_origin_validation_by_country.csv` report production, TSU, conditional scrap, end-to-end scrap and persistence errors. The 2010-14 fold is a cold-start stress test and 2015-19 remains a historical confirmatory diagnostic, while the 2020-24 retrospective final OOS fold alone defines the primary publication domain. `43_rolling_origin_validation_by_country.csv` preserves the old pooled 2015-19 + 2020-24 values under explicit `pooled_confirmatory_*` columns, while the backward-compatible `confirmatory_*` columns now equal the 2020-24 final-OOS values. `44_error_threshold_coverage.csv` and figures 50-51 therefore use the 2020-24 final-OOS criterion. The primary reporting tier requires 2020-24 conditional WAPE <=20% AND 2020-24 end-to-end WAPE <=20%; worst-fold and pooled-confirmatory metrics are diagnostic only.

### Capacity / production / TSU descriptive statistics
`28_capacity_production_TSU_relationships_by_country.csv` reports level and annual-change correlations, utilization, TSU/Q stability, change-response slopes and fixed-policy OOS predictability classes. `29_capacity_production_TSU_relationships_global_summary.csv` provides aggregate and median-country statistics. `39_capacity_production_TSU_relationships.png` visualizes these relationships.

### National trade hierarchy, net-balance minimum-KL trade and Cu quality
National import/export totals retain the model-ready core hierarchy: validated Worldsteel Yearbook first, BACI only as a missing-value fallback. The downstream pipeline never overwrites an available core/Yearbook value with BACI and never converts missing trade to zero. `45b_national_scrap_trade_yearbook_first_1995_2024.csv` exports both selected totals and provenance, while `45c_trade_data_QA.csv` audits latest-year completeness and recent BACI prior coverage.

For bilateral validation, each target year 2020-2024 is reconstructed strictly out of sample: the BACI HS7204 prior uses only the five available years ending at t-1, while the national net-import constraints use the already-generated end-to-end predicted scrap gaps for year t. The exact same minimum-generalized-KL solver used for the future network is then compared against the observed BACI bilateral matrix. `46b_bilateral_KL_trade_validation_2020_2024.csv` contains edge-level observed/predicted flows, `47b_bilateral_KL_trade_validation_metrics.csv` reports yearly and pooled CPC/WAPE/log-flow correlations, and `47c_bilateral_KL_trade_validation_diagnostics.csv` records solver QA. The `all_modeled` scope is the broad leakage-free evaluation; `primary20` and `legacy15` are applicability-conditioned subsets.

Recent five-year mean BACI HS7204 bilateral flows provide the trade prior. For each year from {hist_end+1} through {forecast_end}, the model constrains only the national net balance `imports - exports = scrap use requirement - domestic scrap generation`. Gross imports and exports are not fixed separately: the bilateral matrix is the unique minimum-generalized-KL (minimum relative-entropy) adjustment of the recent network subject to those net-balance constraints, so a country may import and export simultaneously. The primary trade universe is the common 20%/20% applicability set (`validated_20pct`: 2020-2024 final-OOS conditional WAPE <=20% and 2020-2024 final-OOS end-to-end WAPE <=20%). The former stricter `validated_15pct` rule is retained only as a legacy diagnostic comparator. All other BACI countries are preserved as separate unconstrained nodes. The algorithm applies the reciprocal row/column quadratic update only to modeled countries. External net balances adjust endogenously, external-to-external trade remains unchanged, and no artificial Rest-of-world node is introduced. A tiny positive prior floor is used only on otherwise-zero feasible off-diagonal links to avoid structural infeasibility, and its realized flow share is exported as a diagnostic. `48_future_RAS_trade_balance_targets.csv`, `49_future_RAS_trade_flows.csv`, and `52_future_RAS_trade_diagnostics.csv` are retained as compatibility aliases; explicit KL-named copies are also exported.

Cu is descriptive quality metadata rather than a fitted model input. Only explicit country Cu estimates are used. Unknown exporter Cu remains unknown and is drawn grey. Known exporter Cu colors trade links and is summarized into importer-level flow-weighted Cu exposure together with the fraction of imports for which Cu is actually known.

Trade outputs are conditional reallocations of projected physical balances, not price-based forecasts.

### Validation and forecast
2020-2024 remains the retrospective final OOS and is the sole window used for primary forecasting-domain inclusion. The primary forecasting domain requires BOTH 2020-2024 conditional WAPE <=20% and 2020-2024 end-to-end WAPE <=20%. The pooled 2015-2019 + 2020-2024 confirmatory metrics are retained only as diagnostics, and the older 15% end-to-end rule remains a legacy comparator. After validation is frozen, the structural scrap model is re-fitted through {hist_end}; the operational forecast is {hist_end+1}-{forecast_end}. The default end year is 2035.

The run automatically creates `{PIPELINE_RESULT_ZIP}`.
"""
        (build/"README.md").write_text(readme,encoding="utf-8")

        create_result_zip(build,PIPELINE_RESULT_ZIP)
        published=publish_all_files(build,OUTPUT_DIR,{"schema_version":PIPELINE_CODE_VERSION,"country_count":len(summary),"forecast_end":forecast_end})
        print("\n========== POOLED VALIDATION ==========")
        for k,v in pooled.items(): print(f"{k}: {100*v:.2f}%" if math.isfinite(v) else f"{k}: NA")
        if len(rolling_country):
            print("\n========== ROLLING-ORIGIN APPLICABILITY ==========")
            for label,col in [("validated_20pct_primary","validated_20pct"),("validated_15pct_legacy","validated_15pct")]:
                m=rolling_country[col].fillna(False).astype(bool)
                den=float(pd.to_numeric(rolling_country.latest_G_kt,errors="coerce").fillna(0).sum())
                num=float(pd.to_numeric(rolling_country.loc[m,"latest_G_kt"],errors="coerce").fillna(0).sum())
                core_now=master[master.year==hist_end]
                core_den=float(pd.to_numeric(core_now.G,errors="coerce").dropna().abs().sum()) if "G" in core_now.columns else math.nan
                print(f"{label}: countries={int(m.sum())}/{len(rolling_country)}, modeled_2024_scrap_share={(100*num/den if den>0 else math.nan):.2f}%, observed_core_share={(100*num/core_den if math.isfinite(core_den) and core_den>0 else math.nan):.2f}%")
        print("\n========== FIXED UPSTREAM POLICY (TOP COUNTRIES) ==========")
        cols=["country","selected_production_method","selected_tsu_method","selected_production_OOS_wape","selected_TSU_OOS_wape","conditional_scrap_OOS_wape","end_to_end_scrap_OOS_wape","diagnostic_class"]
        print(summary.head(15)[cols].to_string(index=False))
        print(f"\n[DONE] {published}\n[ZIP] {published/PIPELINE_RESULT_ZIP}")
        return 0
    except Exception:
        print(f"[FAIL] build retained: {build}")
        raise


if __name__=="__main__":
    raise SystemExit(main())
