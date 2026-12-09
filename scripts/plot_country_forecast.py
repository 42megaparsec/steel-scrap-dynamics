#!/usr/bin/env python3
"""Plot original model's future scrap release, use requirement and net gap."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--country',default='Germany')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/verification/germany_scrap_forecast.png')
    a=p.parse_args()
    f=pd.read_csv(ROOT/'data/model/country_scrap_forecasts_2025_2035.csv')
    val=pd.read_csv(ROOT/'data/model/country_validation_wape.csv')
    f=f.loc[f.country.eq(a.country)].sort_values('year')
    if f.empty:raise SystemExit(f'No modeled scenario for {a.country}')
    valid=set(val.loc[val.validated_20pct.astype(str).str.lower().eq('true'),'country'])
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,constrained_layout=True,
                         gridspec_kw={'height_ratios':[1.15,.85]})
    axes[0].plot(f.year,f.scrap_generation_forecast_kt/1000,label='Projected scrap generation',lw=2)
    axes[0].fill_between(f.year, f.scrap_generation_low_TSU_kt/1000, f.scrap_generation_high_TSU_kt/1000, alpha=.13, label='TSU sensitivity (not a confidence interval)')
    axes[0].plot(f.year,f.scrap_use_requirement_forecast_kt/1000,label='Projected scrap use requirement',lw=2)
    axes[1].bar(f.year,f.domestic_scrap_gap_forecast_kt/1000,width=.7,label='Use minus generation')
    axes[1].axhline(0,color='grey',lw=.8)
    for ax in axes:
        ax.set_ylabel('Mt per year');ax.grid(axis='y',alpha=.2)
    axes[1].set_xlabel('Year')
    axes[0].legend(frameon=False)
    axes[1].set_title('Positive gap: potential net import requirement',loc='left',fontsize=9)
    dom='retained 26-country domain' if a.country in valid else 'outside primary validation domain'
    axes[0].set_title(f'{a.country} | 2025–2035 conditional model scenario ({dom})',fontsize=11)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180);plt.close(fig)
    print('Saved',a.output)

if __name__=='__main__':main()
