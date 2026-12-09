#!/usr/bin/env python3
"""Replay published *fixed* scrap response on user-provided model-ready Q and TSU.

This does not reproduce Worldsteel extraction, TSU reconstruction or model fitting.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def predict(panel: pd.DataFrame,params:pd.DataFrame,curves:pd.DataFrame) -> pd.DataFrame:
    required={'country','year','Q_input_kt','TSU_model_input_kt'}
    if not required.issubset(panel):
        raise ValueError('Input columns required: '+', '.join(sorted(required)))
    panel=panel.copy()
    if panel.country.isna().any(): raise ValueError('Missing country label')
    years=pd.to_numeric(panel.year,errors='raise')
    if not np.isfinite(years).all() or not (years%1==0).all(): raise ValueError('Years must be finite integers')
    panel['year']=years.astype(int)
    for col in ['Q_input_kt','TSU_model_input_kt']:
        panel[col]=pd.to_numeric(panel[col],errors='raise')
        if np.isinf(panel[col]).any() or (panel[col].dropna()<0).any(): raise ValueError(f'Negative or infinite input in {col}')
    if panel.duplicated(['country','year']).any():raise ValueError('Duplicate country/year input rows')
    if params.country.duplicated().any(): raise ValueError('Duplicate fitted country parameters')
    out=[]
    pp=params.set_index('country')
    for country,g in panel.groupby('country',sort=True):
        if country not in pp.index:
            raise ValueError(f'No published model coefficients for {country!r}')
        gg=g.sort_values('year').set_index('year')
        if not gg.index.is_unique:raise ValueError(f'Duplicate year in {country}')
        c=curves.loc[curves.country.eq(country)].sort_values('lag')
        lags=c.lag.to_numpy(dtype=int)
        if len(lags)!=36 or set(lags)!=set(range(36)):
            raise ValueError(f'Expected exactly lags 0..35 for {country}')
        weights=c.effective_release_weight.to_numpy(dtype=float)
        alpha=float(pp.at[country,'alpha_production'])
        if not np.isfinite(weights).all() or (weights<0).any() or not 0<=alpha<=.5 or weights.sum()>1+1e-10:
            raise ValueError(f'Invalid fitted response for {country}')
        for year,r in gg.iterrows():
            y=int(year)
            if not np.isfinite(float(r['Q_input_kt'])):
                continue
            needed=np.array([y-int(lag) for lag in lags],dtype=int)
            if not set(needed).issubset(gg.index):continue
            tsu=pd.to_numeric(gg.loc[needed,'TSU_model_input_kt'],errors='coerce').to_numpy(dtype=float)
            if not np.isfinite(tsu).all():continue
            prompt=alpha*float(r['Q_input_kt'])
            delayed=float(np.dot(weights,tsu))
            out.append({'country':country,'year':y,'prompt_response_kt':prompt,
                        'delayed_response_kt':delayed,
                        'model_scrap_generation_kt':prompt+delayed,
                        'data_kind':'fixed_model_scenario_not_observed'})
    return pd.DataFrame(out,columns=['country','year','prompt_response_kt',
           'delayed_response_kt','model_scrap_generation_kt','data_kind'])

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input',type=Path,required=True)
    a.add_argument('--params',type=Path,default=ROOT/'data/model/scrap_response_parameters.csv')
    a.add_argument('--curves',type=Path,default=ROOT/'data/model/scrap_release_curves.csv')
    a.add_argument('--output',type=Path,default=ROOT/'outputs/scrap_replay.csv')
    args=a.parse_args()
    panel=pd.read_csv(args.input)
    params=pd.read_csv(args.params)
    curves=pd.read_csv(args.curves)
    result=predict(panel,params,curves)
    if result.empty:raise SystemExit('No output: supply at least 36 consecutive years of complete model-ready TSU')
    if not np.isfinite(result.model_scrap_generation_kt).all():
        raise SystemExit('Non-finite model output')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.output,index=False,float_format='%.12g')
    print(f'[RECONSTRUCT] {len(result)} fixed-model rows saved to {args.output}')

if __name__=='__main__':main()
