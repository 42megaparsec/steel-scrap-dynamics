#!/usr/bin/env python3
"""Plot 24-country aggregate forecasts, explicitly not a global total."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--output',type=Path,default=ROOT/'figures/verification/validated24_forecast_summary.png')
    args=a.parse_args()
    f=pd.read_csv(ROOT/'data/model/country_scrap_forecasts_2025_2035.csv')
    v=pd.read_csv(ROOT/'data/model/country_validation_wape.csv')
    domain=set(v.loc[v.validated_20pct.astype(str).str.lower().eq('true'),'country'])
    assert len(domain)==24
    d=f[f.country.isin(domain)].groupby('year')[['scrap_generation_forecast_kt',
            'scrap_use_requirement_forecast_kt','domestic_scrap_gap_forecast_kt']].sum()/1000
    fig,ax=plt.subplots(figsize=(8.8,4.5),constrained_layout=True)
    ax.plot(d.index,d.scrap_generation_forecast_kt,label='Generation',lw=2)
    ax.plot(d.index,d.scrap_use_requirement_forecast_kt,label='Use requirement',lw=2)
    ax.plot(d.index,d.domestic_scrap_gap_forecast_kt,label='Net gap (use − generation)',lw=1.7,ls='--')
    ax.axhline(0,color='grey',lw=.7)
    ax.set(xlabel='Year',ylabel='Sum over validated 24 countries (Mt/year)',
           title='Conditional steel scrap projections | 24-country primary sample, not world total')
    ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180);plt.close(fig)
    print('Saved',args.output)
if __name__=='__main__':main()
