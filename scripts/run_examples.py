#!/usr/bin/env python3
"""Generate representative verification PNGs from the shipped public CSVs."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',type=Path,default=ROOT/'outputs/verification')
    a=ap.parse_args()
    a.out_dir.mkdir(parents=True,exist_ok=True)
    tasks=[
        ('plot_trade_network.py',['--year','2024'], 'baci_trade_network_2024.png'),
        ('plot_trade_trends.py',['--country','Germany'],'germany_baci_trade_trends_2000_2024.png'),
        ('plot_capacity.py',['--country','Germany'], 'germany_capacity.png'),
        ('plot_country_forecast.py',['--country','Germany'], 'germany_scrap_forecast.png'),
        ('plot_forecast_summary.py',[], 'validated26_forecast_summary.png'),
        ('plot_validation.py',[],'country_validation_wape.png'),
    ]
    for name,opts,png in tasks:
        cmd=[sys.executable,str(ROOT/'scripts'/name),*opts,'--output',str(a.out_dir/png)]
        subprocess.run(cmd,cwd=ROOT,check=True)
    print(f'[EXAMPLES] {len(tasks)} plots created in {a.out_dir}')
if __name__=='__main__':main()
