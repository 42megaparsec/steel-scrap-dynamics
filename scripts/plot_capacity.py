#!/usr/bin/env python3
"""Plot GEM-based EAF/BOF capacity, including scheduled capacity trajectories."""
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
    p.add_argument('--output',type=Path,default=ROOT/'outputs/verification/germany_capacity.png')
    a=p.parse_args()
    d=pd.read_csv(ROOT/'data/gem/gem_country_route_capacity_2000_2035.csv')
    d=d.loc[d.country.eq(a.country)].sort_values('year')
    if d.empty:raise SystemExit(f'GEM capacity panel does not include {a.country}')
    fig,ax=plt.subplots(figsize=(8.4,4.2),constrained_layout=True)
    ax.plot(d.year,d.eaf_capacity_kt/1000,label='Electric furnace capacity (EAF + IF)',linewidth=2)
    ax.plot(d.year,d.bof_capacity_kt/1000,label='BOF group capacity (BOF + OHF)',linewidth=2)
    ax.axvspan(2024.5,2035.5,alpha=.075,color='grey',label='Scheduled/modelled horizon')
    ax.axvline(2024.5,lw=.9,color='grey',alpha=.65)
    ax.set(xlabel='Year',ylabel='Capacity (Mt/year)',title=f'{a.country} | GIST route capacity, June 2026 V1')
    ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180);plt.close(fig)
    print('Saved',a.output)

if __name__=='__main__':main()
