#!/usr/bin/env python3
"""Compare 2020–2024 conditional/end-to-end errors and 20% selection rule."""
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
    p.add_argument('--output',type=Path,default=ROOT/'figures/verification/country_validation_wape.png')
    a=p.parse_args()
    d=pd.read_csv(ROOT/'data/model/country_validation_wape.csv')
    x=d.final_2020_2024_conditional_scrap_wape*100
    y=d.final_2020_2024_end_to_end_scrap_wape*100
    v=d.validated_20pct.astype(str).str.lower().eq('true')
    fig,ax=plt.subplots(figsize=(7.2,5),constrained_layout=True)
    ax.scatter(x[v],y[v],s=30,label=f'Selected ({int(v.sum())})',alpha=.85)
    ax.scatter(x[~v],y[~v],s=40,marker='x',label=f'Not selected ({int((~v).sum())})')
    ax.axvline(20,color='gray',lw=1,ls='--')
    ax.axhline(20,color='gray',lw=1,ls='--')
    ax.set(xlabel='Conditional WAPE, 2020–2024 (%)',
           ylabel='End-to-end WAPE, 2020–2024 (%)',
           title='Country-specific final-OOS validation and 20%/20% applicability rule')
    ax.legend(frameon=False);ax.grid(alpha=.18)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180);plt.close(fig)
    print('Saved',a.output)
if __name__=='__main__':main()
