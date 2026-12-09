#!/usr/bin/env python3
"""Plot 2000-2024 actual BACI HS7204 import/export/net trade for a country.

This displays shipment volumes, not national scrap consumption/production.
No model-forecast values or five-year trade prior are used.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/baci/baci_hs7204_annual_2000_2024.csv'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--country',default='Germany',help='Country/territory label, case-insensitive; e.g. Germany')
    ap.add_argument('--output',type=Path,default=None)
    a=ap.parse_args()
    d=pd.read_csv(DATA)
    names=sorted(set(d.exporter)|set(d.importer))
    names_by_case={s.casefold():s for s in names}
    canonical=names_by_case.get(a.country.strip().casefold())
    if canonical is None:
        from difflib import get_close_matches
        ap.error(f'Country {a.country!r} not found. Close names: {get_close_matches(a.country,names,n=6)}')
    imp=d.loc[d.importer.eq(canonical)].groupby('year').flow_kt.sum()
    exp=d.loc[d.exporter.eq(canonical)].groupby('year').flow_kt.sum()
    years=list(range(2000,2025))
    mi=imp.reindex(years,fill_value=0)/1000
    me=exp.reindex(years,fill_value=0)/1000
    fig,ax=plt.subplots(figsize=(9,4.4),constrained_layout=True)
    ax.plot(years,mi,label='Reported import volume',lw=1.9)
    ax.plot(years,me,label='Reported export volume',lw=1.9)
    ax.plot(years,mi-me,label='Net imports (imports minus exports)',lw=1.8,ls=':')
    ax.axhline(0,color='0.5',lw=.75)
    ax.set(title=f'{canonical} | BACI HS7204, 2000–2024',xlabel='Year',ylabel='Annual shipments (Mt)')
    ax.legend(frameon=False,loc='best',fontsize=8)
    ax.grid(axis='y',alpha=.2)
    if a.output is None:
        stem=re.sub(r'[^A-Za-z0-9]+','_',canonical).strip('_').lower()
        a.output=ROOT/f'outputs/verification/{stem}_baci_trade_trends_2000_2024.png'
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=190)
    plt.close(fig)
    print(f'[BACI] {canonical}: 25 years of trade data; saved {a.output}')
if __name__=='__main__': main()
