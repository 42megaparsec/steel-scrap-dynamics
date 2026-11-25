#!/usr/bin/env python3
"""Numerical and scope checks for the public BACI/GEM/model-output release."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    'observed': 'data/baci/baci_hs7204_observed_snapshots.csv',
    'annual': 'data/baci/baci_hs7204_annual_2000_2024.csv',
    'prior': 'data/baci/baci_hs7204_mean_2020_2024.csv',
    'subset': 'data/baci/baci_hs7204_validation_subset_2020_2024.csv',
    'capacity': 'data/gem/gem_country_route_capacity_2000_2030.csv',
    'forecast': 'data/model/country_scrap_forecasts_2025_2035.csv',
    'flows': 'data/model/forecast_bilateral_trade_2025_2035.csv',
    'validation': 'data/model/country_validation_wape.csv',
    'params': 'data/model/scrap_response_parameters.csv',
    'components': 'data/model/scrap_kernel_components.csv',
    'curves': 'data/model/scrap_release_curves.csv',
    'metadata': 'data/country_metadata.csv',
    'synthetic': 'data/examples/synthetic_model_input.csv',
}


def run_checks(root: Path):
    checks = []
    warnings = []
    def check(name, condition, details=''):
        checks.append({'check': name, 'passed': bool(condition), 'detail': str(details)})
    def table(key):
        path=root/FILES[key]
        if not path.is_file():
            check(f'file exists: {key}', False, FILES[key]);return pd.DataFrame()
        d=pd.read_csv(path,low_memory=False,dtype={'hs4':'string'})
        check(f'file non-empty: {key}',not d.empty, f'rows={len(d)}')
        return d
    def unique(d,name,cols):
        check(f'unique keys: {name}',all(x in d for x in cols) and not d.duplicated(cols).any(),', '.join(cols))
    def numeric_nonnegative(d,name,col):
        v=pd.to_numeric(d[col],errors='coerce')
        check(f'finite nonnegative {name}.{col}',v.notna().all() and np.isfinite(v).all() and (v>=0).all())

    ds={k:table(k) for k in FILES}
    if any(d.empty for d in ds.values()):
        return {'status':'FAIL','checks':checks,'warnings':warnings,'n_passed':sum(x['passed'] for x in checks),'n_failed':sum(not x['passed'] for x in checks)}
    obs=ds['observed']; annual=ds['annual']; prior=ds['prior']; sub=ds['subset']
    for name, d, keys, qty in [
        ('observed',obs,['year','hs4','exporter','importer'],'flow_kt'),
        ('annual',annual,['year','hs4','exporter','importer'],'flow_kt'),
        ('prior',prior,['start_year','end_year','hs4','exporter','importer'],'mean_annual_flow_kt'),
        ('subset',sub,['year','hs4','exporter','importer'],'flow_kt'),
        ('flows',ds['flows'],['year','hs4','exporter','importer'],'flow_kt'),
    ]:
        unique(d,name,keys)
        numeric_nonnegative(d,name,qty)
        check(f'HS7204 only: {name}',d['hs4'].astype(str).eq('7204').all())
        check(f'no self trade: {name}',d.exporter.ne(d.importer).all())
    check('observed exact snapshots',set(obs.year)=={2000,2024},sorted(obs.year.unique()))
    check('BACI complete 25 observed years',set(annual.year)==set(range(2000,2025)),sorted(annual.year.unique()))
    check('annual observed BACI labels',annual.data_type.eq('observed_BACI_HS7204').all())
    check('annual positive directed flow volumes',annual.flow_kt.gt(0).all())
    expected_snap=annual.loc[annual.year.isin([2000,2024]),['year','hs4','exporter','importer','flow_kt']].sort_values(['year','hs4','exporter','importer']).reset_index(drop=True)
    actual_snap=obs[['year','hs4','exporter','importer','flow_kt']].sort_values(['year','hs4','exporter','importer']).reset_index(drop=True)
    same_snap=expected_snap.equals(actual_snap)
    check('two old BACI snapshots exactly match full annual dataset',same_snap,f'annual_rows={len(expected_snap)},snapshot_rows={len(actual_snap)}')
    check('BACI 25-year annual dataset has 74580 directed records',len(annual)==74580,f'rows={len(annual)}')
    check('historical prior mean window',set(prior.start_year)=={2020} and set(prior.end_year)=={2024})
    check('validation-support observed years',set(sub.year)==set(range(2020,2025)))
    check('BACI observed labelled correctly',obs.data_type.eq('observed_BACI_HS7204').all())
    check('BACI five-year mean labelled correctly',prior.data_type.eq('historical_five_year_mean_BACI_prior').all())
    check('BACI subset labelled correctly',sub.data_type.eq('observed_BACI_validation_support_subset').all())
    # Legacy model prior and validation-support subset were frozen with the published pipeline.
    # They need not equal annual observations in a newly supplied BACI extract.
    # The differences are recorded transparently instead of silently overwriting the original model inputs.
    warnings.append('Frozen BACI 2020-2024 model trade prior and validation-support subset differ from the supplied full annual extract. See docs/BACI_RECONCILIATION.md; do not treat them as equivalent vintages.')

    cap=ds['capacity'];unique(cap,'capacity',['country','year'])
    check('capacity years 2000-2030',set(cap.year)==set(range(2000,2031)))
    cvals=cap[['eaf_capacity_kt','bof_capacity_kt','total_capacity_kt']]
    check('nonmissing capacity values nonnegative',(cvals.dropna()>=0).all().all())
    check('capacity missingness consistent across EAF/BOF/total',cvals.isna().nunique(axis=1).eq(1).all(),f'missing_rows={int(cvals.isna().any(axis=1).sum())}')
    if cvals.isna().any().any():
        warnings.append(f'Capacity absent for {int(cvals.isna().any(axis=1).sum())} country-years, including earlier years for some countries; left blank, not zero')
    cap_error=(cap.total_capacity_kt-cap.eaf_capacity_kt-cap.bof_capacity_kt).abs().max()
    check('EAF+BOF=total capacity',cap_error<1e-7,f'max_abs_kt={cap_error:.3g}')
    check('capacity countries 97',cap.country.nunique()==97,f'count={cap.country.nunique()}')
    check('capacity includes projected horizon',cap.year.max()==2030)

    f=ds['forecast'];v=ds['validation']; t=ds['flows']
    unique(f,'forecasts',['country','year'])
    unique(v,'validation',['country'])
    check('forecast years 2025-2035',set(f.year)==set(range(2025,2036)))
    check('31 countries forecast each year',f.country.nunique()==31 and all(f.groupby('year').country.nunique()==31))
    check('forecast supply and use nonnegative',f[['scrap_generation_forecast_kt','scrap_use_requirement_forecast_kt']].notna().all().all() and (f[['scrap_generation_forecast_kt','scrap_use_requirement_forecast_kt']]>=0).all().all())
    gaperr=(f.scrap_use_requirement_forecast_kt-f.scrap_generation_forecast_kt-f.domestic_scrap_gap_forecast_kt).abs().max()
    check('forecast gap = use - generation',gaperr < 1e-6,f'max_abs_kt={gaperr:.3g}')
    check('no anchored Worldsteel predictor or historical observed field in forecast',not (set(f.columns)&{'Q_forecast_kt','TSU_forecast_kt','latest_G_kt','total_crude_reported_kt','asu_finished_kt','true_steel_use_kt'}))

    co=pd.to_numeric(v.final_2020_2024_conditional_scrap_wape,errors='coerce')
    e2e=pd.to_numeric(v.final_2020_2024_end_to_end_scrap_wape,errors='coerce')
    expected=(co<=.20+1e-12)&(e2e<=.20+1e-12)
    flag=v.validated_20pct.astype(str).str.casefold().eq('true')
    selected=set(v.loc[expected,'country'])
    check('validation 31 country rows',len(v)==31)
    check('2020-2024 validation window',set(v.primary_validation_window.astype(str))=={'2020-2024'})
    check('24-country 20%+20% primary selection',len(selected)==24 and 'Slovenia' not in selected)
    check('selection flag matches metrics',flag.eq(expected).all())
    check('no latest historical G observation in validation file','latest_G_kt' not in v)

    unique(t,'projected trade',['year','hs4','exporter','importer'])
    check('future trade years 2025-2035',set(t.year)==set(range(2025,2036)))
    check('trade method partial24',set(t.method.dropna().astype(str))=={'modified_RAS_partial_net_balance_24'})
    check('foreign Cu estimate fields omitted',not (set(t.columns)&{'exporter_cu_pct','exporter_cu_source','cu_known'}))
    maxres=0.0
    for yr in range(2025,2036):
        d=t.loc[t.year.eq(yr)]
        imp=d.groupby('importer').flow_kt.sum();exp=d.groupby('exporter').flow_kt.sum()
        net=imp.sub(exp,fill_value=0.)
        gap=f.loc[f.year.eq(yr)&f.country.isin(selected)].set_index('country').domestic_scrap_gap_forecast_kt
        if set(gap.index)!=selected:
            check(f'validated forecast domain {yr}',False)
            continue
        maxres=max(maxres,float((net.reindex(sorted(selected),fill_value=0)-gap.reindex(sorted(selected))).abs().max()))
    check('trade net imports balance 24 modeled gaps',maxres<1e-3,f'max_abs_kt={maxres:.9g}')
    check('same named trade partners for each forecast year',len(set(tuple(sorted(set(d.exporter)|set(d.importer))) for _,d in t.groupby('year')))==1)

    params=ds['params']; components=ds['components']; curves=ds['curves']
    unique(params,'scrap parameters',['country'])
    unique(components,'kernel components',['country','effective_mode'])
    unique(curves,'release curves',['country','lag'])
    check('31 modeled countries have fitted parameters',set(params.country)==set(f.country))
    check('release curves cover 0-35 lags',all(set(g.lag)==set(range(36)) for _,g in curves.groupby('country')))
    summed=curves.groupby('country').effective_release_weight.sum()
    beta=params.set_index('country').beta_sum
    krerr=float((summed.reindex(beta.index)-beta).abs().max())
    check('kernel weights sum to fitted beta',krerr<1e-10,f'max_abs={krerr:.3g}')
    csum=components.groupby('country').beta.sum()
    cerr=float((csum.reindex(beta.index).fillna(0)-beta).abs().max())
    check('effective mode coefficients sum to beta',cerr<1e-10,f'max_abs={cerr:.3g}')
    check('country calibration fitted through 2024',set(params.fit_through_year)=={2024})

    meta=ds['metadata'];syn=ds['synthetic']
    unique(meta,'metadata',['country'])
    unique(syn,'synthetic input',['country','year'])
    check('metadata includes all active countries',set(annual.exporter)|set(annual.importer)|set(t.exporter)|set(t.importer)|set(cap.country)|set(f.country) <= set(meta.country))
    check('annual BACI metadata flag is accurate',('has_annual_BACI_records_2000_2024' in meta.columns) and (meta.set_index('country')['has_annual_BACI_records_2000_2024'].astype(str).str.lower().eq('true') == meta.set_index('country').index.isin(set(annual.exporter)|set(annual.importer))).all())
    check('synthetic example clearly marked',set(syn.data_kind)=={'synthetic_not_observed'})
    check('synthetic years include lags',syn.year.min()==1955 and syn.year.max()==2024)
    # No restricted raw input files should leak into the distributed repository.
    forbidden_extensions={'.pk','.pkl','.pickle','.xlsx','.xls'}
    forbidden=[str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.suffix.lower() in forbidden_extensions]
    check('no restricted raw binary data shipped',not forbidden,forbidden)
    banned={'country_year_steel.csv','country_year_scrap.csv','country_year_products_long.csv','scrap_stock_core.pkl','01_country_year_raw_drivers.csv','45b_national_scrap_trade_yearbook_first_1995_2024.csv'}
    forbidden_files=[str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name in banned]
    check('no copied source annual steel/scrap tables shipped',not forbidden_files,forbidden_files)

    failed=[c for c in checks if not c['passed']]
    return {'status':'PASS' if not failed else 'FAIL',
            'n_passed':len(checks)-len(failed),'n_failed':len(failed),
            'checks':checks,'warnings':warnings,
            'highlights':{'observed_BACI_years':list(range(2000,2025)),
            'annual_BACI_records':int(len(annual)),
            'frozen_trade_prior_distinct_from_new_annual_extract':True,
            'BACI_validation_subset_not_global':True,
            'GEM_countries':int(cap.country.nunique()),
            'forecast_countries':int(f.country.nunique()),
            'validated_countries':int(len(selected)),
            'future_trade_pairs_rows':int(len(t)),
            'max_trade_balance_error_kt':maxres,
            'max_kernel_beta_error':krerr}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--report',type=Path,default=None)
    args=ap.parse_args()
    report=run_checks(args.root.resolve())
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    out={k:report[k] for k in ('status','n_passed','n_failed','highlights') if k in report}
    if report['n_failed']:
        out['failed_checks']=[x for x in report['checks'] if not x['passed']]
    print(json.dumps(out,indent=2,ensure_ascii=False))
    if report['status']!='PASS': raise SystemExit(1)

if __name__ == '__main__': main()
