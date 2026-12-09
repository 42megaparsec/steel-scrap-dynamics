#!/usr/bin/env python3
"""Smoke-test all national exports and synthetic fixed-response calculations."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import io
import numpy as np
import pandas as pd
from country_results import export_country
from reconstruct_scrap import predict

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/model'

def main():
    params=pd.read_csv(DATA/'scrap_response_parameters.csv')
    curves=pd.read_csv(DATA/'scrap_release_curves.csv')
    with TemporaryDirectory() as tmp:
        for country in params.country:
            with redirect_stdout(io.StringIO()):
                d=export_country(country,Path(tmp)/country,plot=False)
            assert len(d['forecast_2025_2035'])==11 and len(d['release_kernel_lag_0_35'])==36
            assert len(d['kernel_components'])==int(d['model_parameters'].iloc[0].final_refit_effective_K)
            assert len(d['rolling_validation'])==3 and len(d['tsu_extrapolation'])==4
        with redirect_stdout(io.StringIO()):
            export_country('India',Path(tmp)/'India_plot',plot=True)
    panel=pd.read_csv(ROOT/'data/examples/synthetic_model_input.csv')
    out=predict(panel,params,curves)
    assert len(out)==70
    assert np.isfinite(out.model_scrap_generation_kt).all()
    assert np.allclose(out.model_scrap_generation_kt,out.prompt_response_kt+out.delayed_response_kt)
    for country in params.country:
        # Constant Q=100 and TSU=200 produce exactly 100*alpha + 200*rho.
        synthetic=pd.DataFrame({'country':country,'year':range(1955,1991),'Q_input_kt':100.,'TSU_model_input_kt':200.})
        result=predict(synthetic,params,curves)
        p=params.loc[params.country.eq(country)].iloc[0]
        assert len(result)==1 and np.isclose(result.model_scrap_generation_kt.iloc[0],100*p.alpha_production+200*p.beta_sum)
    try:
        bad=panel.copy();bad['year']=bad['year'].astype(float);bad.loc[0,'year']=1955.5
        predict(bad,params,curves)
    except ValueError:
        pass
    else:
        raise AssertionError('Fractional year was accepted')
    print('[PUBLIC TOOLS] All 31 country exports, India zero-kernel plot, synthetic and constant-input replays passed')

if __name__=='__main__': main()
