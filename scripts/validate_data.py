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
    'capacity': 'data/gem/gem_country_route_capacity_2000_2035.csv',
    'forecast': 'data/model/country_scrap_forecasts_2025_2035.csv',
    'flows': 'data/model/forecast_bilateral_trade_2025_2035.csv',
    'validation': 'data/model/country_validation_wape.csv',
    'params': 'data/model/scrap_response_parameters.csv',
    'components': 'data/model/scrap_kernel_components.csv',
    'curves': 'data/model/scrap_release_curves.csv',
    'metadata': 'data/country_metadata.csv',
    'synthetic': 'data/examples/synthetic_model_input.csv',
    'tsu': 'data/model/tsu_extrapolation_parameters.csv',
    'rolling': 'data/model/rolling_validation_wape.csv',
    'pooled': 'data/model/pooled_validation_wape.csv',
    'tradecheck': 'data/model/national_trade_consistency_2020_2024.csv',
    'recovery': 'data/model/recovery_counterfactual_2035.csv',
    'diagnostics': 'data/model/trade_allocation_diagnostics.csv',
    'regions': 'data/model/regional_forecasts_2025_2035.csv',
    'demand_coeffs': 'data/model/scrap_requirement_coefficients.csv',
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
    canon=annual.copy()
    canon[['exporter','importer']]=canon[['exporter','importer']].replace('Czechia','Czech Republic')
    canon=canon.groupby(['year','hs4','exporter','importer'],as_index=False).flow_kt.sum()
    recent=canon[canon.year.between(2020,2024)]
    reconstructed=recent.groupby(['exporter','importer']).flow_kt.sum()/5
    model_prior=prior.set_index(['exporter','importer']).mean_annual_flow_kt
    prior_err=float((reconstructed-model_prior).abs().max())
    check('BACI prior exactly reproduces annual mean after alias harmonization',set(reconstructed.index)==set(model_prior.index) and prior_err<1e-8, f'pairs={len(model_prior)}, max_abs_kt={prior_err:.3g}')
    warnings.append('Original CEPII release vintage remains unverified; model prior reconciles numerically with this supplied annual extract.')

    cap=ds['capacity'];unique(cap,'capacity',['country','year'])
    check('capacity years 2000-2035',set(cap.year)==set(range(2000,2036)))
    cvals=cap[['eaf_capacity_kt','bof_capacity_kt','total_capacity_kt']]
    check('nonmissing capacity values nonnegative',(cvals.dropna()>=0).all().all())
    check('capacity missingness consistent across EAF/BOF/total',cvals.isna().nunique(axis=1).eq(1).all(),f'missing_rows={int(cvals.isna().any(axis=1).sum())}')
    if cvals.isna().any().any():
        warnings.append(f'Capacity absent for {int(cvals.isna().any(axis=1).sum())} country-years, including earlier years for some countries; left blank, not zero')
    cap_error=(cap.total_capacity_kt-cap.eaf_capacity_kt-cap.bof_capacity_kt).abs().max()
    check('EAF+BOF=total capacity',cap_error<1e-7,f'max_abs_kt={cap_error:.3g}')
    check('capacity countries 97',cap.country.nunique()==97,f'count={cap.country.nunique()}')
    check('capacity includes projected horizon',cap.year.max()==2035)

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
    check('26-country 20%+20% primary selection',len(selected)==26 and set(v.country)-selected=={'Brazil','Finland','Russia','Slovakia','Ukraine'})
    check('selection flag matches metrics',flag.eq(expected).all())
    check('no latest historical G observation in validation file','latest_G_kt' not in v)

    unique(t,'projected trade',['year','hs4','exporter','importer'])
    check('future trade years 2025-2035',set(t.year)==set(range(2025,2036)))
    check('trade method partial net balance',set(t.method.dropna().astype(str))=={'modified_RAS_partial_net_balance'})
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
    check('trade net imports balance 26 retained gaps',maxres<1e-3,f'max_abs_kt={maxres:.9g}')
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

    # Additional cross-checks for the final paper release.
    check('retained forecast flags', f.retained_20pct.astype(str).str.lower().eq('true').eq(f.country.isin(selected)).all())
    check('future sensitivity bounds include central scenario', ((f.scrap_generation_low_TSU_kt<=f.scrap_generation_forecast_kt+1e-8)&(f.scrap_generation_forecast_kt<=f.scrap_generation_high_TSU_kt+1e-8)).all())
    check('full kernel lag coverage', len(curves)==31*36 and set(curves.country)==set(params.country))
    kk=params.set_index('country').final_refit_effective_K
    cc=components.groupby('country').size().reindex(kk.index,fill_value=0)
    check('effective K matches component counts', cc.eq(kk).all())
    cn=curves.merge(params[['country','beta_sum']],on='country',validate='many_to_one')
    zero=cn.beta_sum.eq(0)
    check('production-only kernels have undefined normalized weights', cn.loc[zero,'normalized_release_weight'].isna().all() and cn.loc[zero,'effective_release_weight'].eq(0).all())
    check('positive kernels normalize to one', np.allclose(cn.loc[~zero].groupby('country').normalized_release_weight.sum(),1,atol=1e-10))
    check('physical coefficient bounds',params.alpha_production.between(0,.5).all() and params.beta_sum.between(0,1+1e-12).all() and (curves.effective_release_weight>=0).all() and (components.beta>=0).all())
    check('forecast recovery rates match fitted coefficients',np.allclose(f.effective_recovery_rate,f.country.map(beta),atol=1e-10))
    expected_sub=recent[recent.exporter.isin(v.country)|recent.importer.isin(v.country)].set_index(['year','exporter','importer']).flow_kt
    actual_sub=sub.set_index(['year','exporter','importer']).flow_kt
    check('BACI validation subset equals annual edges touching all 31 modeled countries',set(expected_sub.index)==set(actual_sub.index) and (expected_sub-actual_sub).abs().max()<1e-8)
    tc=ds['tradecheck']; unique(tc,'national trade consistency',['country','year'])
    imports=sub.groupby(['year','importer']).flow_kt.sum(); exports=sub.groupby(['year','exporter']).flow_kt.sum()
    keys=list(zip(tc.year,tc.country));
    check('155 national trade comparisons reproduce observed imports and exports',len(tc)==155 and np.allclose(tc.imports_kt,[imports.get(k,0) for k in keys],atol=1e-8) and np.allclose(tc.exports_kt,[exports.get(k,0) for k in keys],atol=1e-8))
    check('national net trade sign convention',np.allclose(tc.actual_net_import_kt,tc.imports_kt-tc.exports_kt,atol=1e-8))
    tc=tc[tc.country.isin(selected)]; x=tc.predicted_gap_kt;y=tc.actual_net_import_kt
    check('130 retained trade comparisons and paper statistics',len(tc)==130 and round(x.corr(y),3)==.827 and round(x.rank().corr(y.rank()),3)==.879 and round(100*(np.sign(x)==np.sign(y)).mean(),2)==90.77)
    # Existing historical links retain their prior weights; all external-only flows remain unchanged.
    pair_index=pd.MultiIndex.from_frame(t[['exporter','importer']])
    check('trade prior weights match public BACI prior',np.allclose(t.prior_flow_kt,model_prior.reindex(pair_index,fill_value=0).to_numpy(),atol=1e-8))
    ee=t[~t.exporter.isin(selected)&~t.importer.isin(selected)]
    check('external-to-external flows unchanged',np.allclose(ee.flow_kt,ee.prior_flow_kt,atol=1e-8,rtol=0))
    check('trade scope flags',t.is_modeled_to_modeled_edge.eq(t.exporter.isin(selected)&t.importer.isin(selected)).all() and t.is_modeled_external_edge.eq(t.exporter.isin(selected)^t.importer.isin(selected)).all() and t.is_external_to_external_edge.eq(~t.exporter.isin(selected)&~t.importer.isin(selected)).all())
    check('all historic links retained in each forecast year',all(set(model_prior.index)<=set(zip(d.exporter,d.importer)) for _,d in t.groupby('year')))
    check('trade floor support labels', t.used_floor_support.eq(t.prior_flow_kt.eq(0)).all() and (t.effective_prior_kt>0).all())
    td=ds['diagnostics'];check('11 converged years and 26/196 trade domains',len(td)==11 and td.converged.all() and td.n_countries.eq(26).all() and td.n_external_nodes.eq(196).all() and (td.max_abs_balance_residual_kt<=td.tolerance_kt+1e-12).all())
    tsu=ds['tsu'];unique(tsu,'TSU extrapolation parameters',['country','as_of_year'])
    check('TSU 124 country-origin coefficient sets',len(tsu)==124 and set(tsu.country)==set(v.country) and set(tsu.as_of_year)=={2009,2014,2019,2024} and tsu[['a_Mt','b_Mt_per_year_or_per_year','t0_year','pseudo_wape']].notna().all().all())
    tsu24=tsu[(tsu.as_of_year==2024)&tsu.country.isin(selected)]
    check('final TSU function counts',tsu24.method.value_counts().to_dict()=={'constant':16,'loglinear':10})
    check('TSU retained flag matches country selection',tsu.retained_final_domain.eq(tsu.country.isin(selected)).all())
    roll=ds['rolling'];unique(roll,'rolling validation',['country','fold']);check('rolling validation covers 31 countries and 3 folds',len(roll)==93 and set(roll.country)==set(v.country) and set(roll.fold)=={'2010-2014','2015-2019','2020-2024'})
    r24=roll[roll.fold=='2020-2024'].set_index('country').reindex(v.country)
    for col in ['conditional_scrap_wape','end_to_end_scrap_wape','scrap_persistence_wape']:
        check('rolling final fold matches '+col,np.allclose(r24[col],v['final_2020_2024_'+col],atol=1e-10))
    po=ds['pooled'];row=po[(po.scope=='retained')&(po.fold=='2020-2024')].iloc[0]
    check('paper pooled validation values',round(row.conditional_direct_wape_pct,2)==7.96 and round(row.end_to_end_direct_wape_pct,2)==7.82 and round(row.persistence_wape_pct,2)==8.99)
    rr=ds['regions'];total=rr[rr.continent=='Total'].set_index('year'); ff=f[f.country.isin(selected)].groupby('year')[['scrap_generation_forecast_kt','scrap_use_requirement_forecast_kt','domestic_scrap_gap_forecast_kt']].sum()
    check('regional total matches retained forecasts',np.allclose(total.loc[ff.index,['G','use','gap']],ff,atol=1e-7))
    check('paper 2035 generation requirement and shortage', np.allclose(ff.loc[2035],[608907.138546,629141.753035,20234.614489],atol=1e-5,rtol=0))
    rc=ds['recovery'];unique(rc,'recovery scenario',['country','year']); check('recovery table covers all shortage countries',set(rc.country)==set(f.loc[f.country.isin(selected)&f.year.eq(2035)&f.domestic_scrap_gap_forecast_kt.gt(0),'country']))
    check('recovery cap country set',set(rc.loc[rc.hits_recovery_cap,'country'])=={'Sweden','Romania'})
    check('recovery current rates equal model rates',np.allclose(rc.current_recovery_rate,rc.country.map(beta),atol=1e-10))
    base_imp=prior.groupby('importer').mean_annual_flow_kt.sum(); proj_imp=t[t.year==2035].groupby('importer').flow_kt.sum()
    check('gross import comparison matches BACI and scenario',np.allclose(rc.current_import_kt,rc.country.map(base_imp),atol=1e-8) and np.allclose(rc.projected_import_kt,rc.country.map(proj_imp),atol=1e-8))
    check('scrap demand fitted coefficients',np.allclose(ds['demand_coeffs'][['lambda_E','lambda_B']].iloc[0],[.8298613590276754,.21763852519064225],atol=1e-12))

    meta=ds['metadata'];syn=ds['synthetic']
    unique(meta,'metadata',['country'])
    unique(syn,'synthetic input',['country','year'])
    check('metadata includes all active countries',set(annual.exporter)|set(annual.importer)|set(t.exporter)|set(t.importer)|set(cap.country)|set(f.country) <= set(meta.country))
    check('annual BACI metadata flag is accurate',('has_annual_BACI_records_2000_2024' in meta.columns) and (meta.set_index('country')['has_annual_BACI_records_2000_2024'].astype(str).str.lower().eq('true') == meta.set_index('country').index.isin(set(annual.exporter)|set(annual.importer))).all())
    check('metadata retained flags match selection',meta.in_26_country_publication_domain.eq(meta.country.isin(selected)).all())
    check('synthetic example clearly marked',set(syn.data_kind)=={'synthetic_not_observed'})
    check('synthetic years include lags',syn.year.min()==1955 and syn.year.max()==2024)
    # No restricted raw input files should leak into the distributed repository.
    forbidden_extensions={'.pk','.pkl','.pickle','.xlsx','.xls'}
    forbidden=[str(p.relative_to(root)) for p in (root/'data').rglob('*') if p.is_file() and p.suffix.lower() in forbidden_extensions]
    check('no restricted raw binary data shipped',not forbidden,forbidden)
    banned={'country_year_steel.csv','country_year_scrap.csv','country_year_products_long.csv','scrap_stock_core.pkl','01_country_year_raw_drivers.csv','45b_national_scrap_trade_yearbook_first_1995_2024.csv'}
    forbidden_files=[str(p.relative_to(root)) for p in (root/'data').rglob('*') if p.is_file() and p.name in banned]
    check('no copied source annual steel/scrap tables shipped',not forbidden_files,forbidden_files)

    failed=[c for c in checks if not c['passed']]
    return {'status':'PASS' if not failed else 'FAIL',
            'n_passed':len(checks)-len(failed),'n_failed':len(failed),
            'checks':checks,'warnings':warnings,
            'highlights':{'observed_BACI_years':list(range(2000,2025)),
            'annual_BACI_records':int(len(annual)),
            'trade_prior_matches_annual_extract':True,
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
