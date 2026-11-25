#!/usr/bin/env python3
"""Plot largest directed shipments in any observed annual BACI HS7204 network."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--year',type=int,choices=range(2000,2025),default=2024)
    p.add_argument('--top-edges',type=int,default=22)
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args()
    d=pd.read_csv(ROOT/'data/baci/baci_hs7204_annual_2000_2024.csv')
    if args.output is None:
        args.output=ROOT/f'figures/verification/baci_trade_network_{args.year}.png'
    d=d.loc[d.year.eq(args.year)].nlargest(args.top_edges,'flow_kt')
    if d.empty:raise SystemExit('Requested observation absent')
    left=sorted(d.exporter.unique(),key=lambda s:-float(d.loc[d.exporter.eq(s),'flow_kt'].sum()))
    right=sorted(d.importer.unique(),key=lambda s:-float(d.loc[d.importer.eq(s),'flow_kt'].sum()))
    ly={s:1-(i+.5)/len(left) for i,s in enumerate(left)}
    ry={s:1-(i+.5)/len(right) for i,s in enumerate(right)}
    fig,ax=plt.subplots(figsize=(11,max(6,0.34*max(len(left),len(right)))),constrained_layout=True)
    maxi=float(d.flow_kt.max())
    for row in d.itertuples(index=False):
        width=.5+3.7*float(row.flow_kt)/maxi
        ax.add_patch(FancyArrowPatch((.24,ly[row.exporter]),(.76,ry[row.importer]),
             arrowstyle='-|>',mutation_scale=6+width,
             linewidth=width,color='#407b9b',alpha=.17+.40*float(row.flow_kt)/maxi,
             shrinkA=2,shrinkB=2,connectionstyle='arc3,rad=0.035'))
    for s,y in ly.items():
        ax.scatter([.24],[y],color='#326aa2',s=23,zorder=4)
        ax.text(.225,y,s,ha='right',va='center',fontsize=7.5)
    for s,y in ry.items():
        ax.scatter([.76],[y],color='#c0795c',s=23,zorder=4)
        ax.text(.775,y,s,ha='left',va='center',fontsize=7.5)
    ax.text(.24,1.028,'Exporters',ha='center',weight='bold')
    ax.text(.76,1.028,'Importers',ha='center',weight='bold')
    ax.text(.5,-.047,'Direction: exporter to importer. Width represents observed shipment volume.',
            ha='center',fontsize=8,color='#666666')
    ax.set(title=f'CEPII BACI HS7204 | Top {len(d)} observed shipments ({args.year})',
           xlim=(-.08,1.08),ylim=(-.06,1.08));ax.axis('off')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180);plt.close(fig)
    print('Saved',args.output)

if __name__=='__main__':main()
