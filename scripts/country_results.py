#!/usr/bin/env python3
"""Export a published country's 2025-2035 forecast, release kernel and diagnostics.

No restricted historical observations or model refitting are performed.
"""
from __future__ import annotations
import argparse
from difflib import get_close_matches
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'model'
TABLES = {
    'forecast_2025_2035': ('country_scrap_forecasts_2025_2035.csv', 'year'),
    'release_kernel_lag_0_35': ('scrap_release_curves.csv', 'lag'),
    'model_parameters': ('scrap_response_parameters.csv', None),
    'kernel_components': ('scrap_kernel_components.csv', 'effective_mode'),
    'validation': ('country_validation_wape.csv', None),
    'rolling_validation': ('rolling_validation_wape.csv', 'fold'),
    'tsu_extrapolation': ('tsu_extrapolation_parameters.csv', 'as_of_year'),
}

def resolve_country(requested: str, valid_names: list[str]) -> str:
    matches = [name for name in valid_names if name.casefold() == requested.strip().casefold()]
    if len(matches) == 1:
        return matches[0]
    suggested = get_close_matches(requested,valid_names,n=5,cutoff=.45)
    raise ValueError(f'Country {requested!r} has no fitted forecast. Closest available: {suggested}. '
                     'Country names must match model labels (31 countries).')

def export_country(country: str, out_dir: Path, plot=True):
    params = pd.read_csv(DATA / 'scrap_response_parameters.csv')
    country = resolve_country(country,params.country.dropna().tolist())
    out_dir.mkdir(parents=True,exist_ok=True)
    datasets = {}
    stem = re.sub(r'[^A-Za-z0-9_-]+','_',country).strip('_')
    for label,(fname,order) in TABLES.items():
        frame = pd.read_csv(DATA/fname)
        frame = frame.loc[frame.country.eq(country)].copy()
        if frame.empty and not (label == 'kernel_components' and int(params.loc[params.country.eq(country), 'final_refit_effective_K'].iloc[0]) == 0):
            raise RuntimeError(f'{fname} lacks records for {country}')
        if order is not None:
            frame=frame.sort_values(order)
        out=out_dir/f'{stem}_{label}.csv'
        frame.to_csv(out,index=False,float_format='%.12g')
        datasets[label]=frame
        print(f'[COUNTRY] {label}: {len(frame)} rows -> {out}')
    f = datasets['forecast_2025_2035']
    k = datasets['release_kernel_lag_0_35']
    p = datasets['model_parameters'].iloc[0]
    v = datasets['validation'].iloc[0]
    if plot:
        fig,(ax,ay)=plt.subplots(2,1,figsize=(9.2,6.8),constrained_layout=True,
                                 gridspec_kw={'height_ratios':[1.08,.92]})
        ax.plot(f.year,f.scrap_generation_forecast_kt/1000,label='Scrap generation',lw=2)
        ax.plot(f.year,f.scrap_use_requirement_forecast_kt/1000,label='Scrap use requirement',lw=2)
        ax.axhline(0,color='0.5',lw=.8)
        ax.set(xlabel='Forecast year',ylabel='Mt/year')
        ax.grid(axis='y',alpha=.2)
        ax.legend(frameon=False)
        scope = 'retained' if str(v.validated_20pct).lower() == 'true' else 'outside retained domain'
        ax.set_title(f'{country}: 2025–2035 conditional scenario ({scope})',loc='left',fontsize=11)
        ay.bar(k.lag,k.effective_release_weight,width=.8,label='Effective delayed-response weight',color='#3c789b')
        ay.set(xlabel='Delay (years)',ylabel='Kernel weight (fraction)',xlim=(-.5,35.5))
        if float(p.beta_sum) == 0:
            ay.text(.5,.5,'Production-only model; no delayed modes',transform=ay.transAxes,ha='center')
        ay.grid(axis='y',alpha=.2)
        ay.set_title(f'Fitted response: alpha={p.alpha_production:.3f}, beta={p.beta_sum:.3f}; '
                     f'final-OOS E2E WAPE={v.final_2020_2024_end_to_end_scrap_wape:.1%}',loc='left',fontsize=9)
        png=out_dir/f'{stem}_forecast_and_kernel.png'
        fig.savefig(png,dpi=180)
        plt.close(fig)
        print(f'[COUNTRY] Plot: {png}')
    print('[COUNTRY] Coefficients/forecasts are fitted or projected results, NOT observed steel data.')
    print('[COUNTRY] For new predictions from your own Q/TSU history, use scripts/reconstruct_scrap.py.')
    return datasets

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--country',required=True,help='One of the 31 modeled countries (case-insensitive)')
    ap.add_argument('--out-dir',type=Path,default=ROOT/'outputs'/'country')
    ap.add_argument('--no-plot',action='store_true')
    args=ap.parse_args()
    try:
        export_country(args.country,args.out_dir,plot=not args.no_plot)
    except (ValueError,RuntimeError) as exc:
        ap.error(str(exc))

if __name__=='__main__':main()
