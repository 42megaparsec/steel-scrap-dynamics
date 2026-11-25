#!/usr/bin/env python3
"""Build a complete HS7204 country-pair annual CSV from trusted local BACI year pickles.

Input is the research project's BACI_4digits_YYYY.pk (HS4 -> exporter -> importer -> tonnes).
Do not load third-party/untrusted pickle files: Python pickle execution is unsafe.
BACI annual source records are NOT inferred from a five-year mean or validation subset.
"""
from __future__ import annotations
import argparse
import math
import pickle
import re
from pathlib import Path
import pandas as pd

ALIASES={
 'usa':'United States','united states of america':'United States',
 'rep. of korea':'South Korea','republic of korea':'South Korea',
 'korea, rep.':'South Korea','korea, republic of':'South Korea','korea rep.':'South Korea',
 'korea':'South Korea','russian federation':'Russia','viet nam':'Vietnam',
 'turkey':'Türkiye','turkiye':'Türkiye','türkiye':'Türkiye','tã¼rkiye':'Türkiye',
 'uk':'United Kingdom',
}
def name(raw):
    if raw is None: return None
    s=str(raw).strip()
    if not s or s.casefold() in {'nan','none','null','<na>'}: return None
    if any(mark in s for mark in ('Ã','Â','â')):
        for enc in ('latin1','cp1252'):
            try:
                t=s.encode(enc).decode('utf-8')
                if t:s=t;break
            except (ValueError,UnicodeError):pass
    return ALIASES.get(s.casefold(),s)

def extract_file(path:Path,year:int)->tuple[pd.DataFrame,int]:
    with path.open('rb') as f: obj=pickle.load(f) # TRUSTED LOCAL PICKLES ONLY
    if not isinstance(obj,dict):
        raise ValueError(f'{path.name}: expected HS4 keyed dictionary')
    flows=next((v for k,v in obj.items() if str(k).strip() in ('7204','7204.0')),None)
    if not isinstance(flows,dict):
        raise ValueError(f'{path.name}: no HS7204 exporter/importer dictionary')
    rows=[];bad=0
    for exporter,partners in flows.items():
        if not isinstance(partners,dict):bad+=1;continue
        e=name(exporter)
        for importer,value in partners.items():
            i=name(importer)
            try:tons=float(value)
            except (TypeError,ValueError):tons=math.nan
            if e is None or i is None or e==i or not math.isfinite(tons) or tons<=0:
                bad+=1;continue
            rows.append((year,'7204',e,i,tons/1000.,'observed_BACI_HS7204'))
    d=pd.DataFrame(rows,columns=['year','hs4','exporter','importer','flow_kt','data_type'])
    if d.empty:raise ValueError(f'{path.name}: no valid HS7204 flows')
    d=d.groupby(['year','hs4','exporter','importer','data_type'],as_index=False)['flow_kt'].sum()
    return d,bad

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',required=True,type=Path,
                    help='Directory containing BACI_4digits_YYYY.pk; do not put raw pickles in public repo')
    ap.add_argument('--years',default='2000:2024',help='Inclusive year range e.g. 2000:2024')
    ap.add_argument('--output',type=Path,default=Path('data/baci/baci_hs7204_annual_2000_2024.csv'))
    ap.add_argument('--allow-missing',action='store_true',
                    help='Permit partial coverage; use an output name clearly marked partial')
    args=ap.parse_args()
    match=re.fullmatch(r'(\d{4}):(\d{4})',args.years.strip())
    if not match:ap.error('--years must look like 2000:2024')
    a,b=map(int,match.groups())
    if a>b or b-a>150:ap.error('Invalid year range')
    years=list(range(a,b+1))
    missing=[y for y in years if not (args.input_dir/f'BACI_4digits_{y}.pk').is_file()]
    if missing and not args.allow_missing:
        ap.error('Missing original annual BACI pickles for: '+', '.join(map(str,missing))+
                 '. Cannot reconstruct missing annual observations from 2020–2024 mean. '
                 'Use --allow-missing only for explicitly partial exports.')
    parts=[]
    for y in years:
        p=args.input_dir/f'BACI_4digits_{y}.pk'
        if not p.exists():continue
        d,bad=extract_file(p,y)
        print(f'[BACI] {y}: {len(d)} directed pairs, discarded {bad} invalid/self/zero records')
        parts.append(d)
    if not parts:ap.error('No input year pickles found')
    out=pd.concat(parts,ignore_index=True).sort_values(['year','exporter','importer']).reset_index(drop=True)
    if out.duplicated(['year','hs4','exporter','importer']).any():raise RuntimeError('duplicate keys')
    if missing and args.output.name=='baci_hs7204_annual_2000_2024.csv':
        ap.error('Refusing to label incomplete years as complete; choose an explicit partial output filename')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False,float_format='%.12g')
    print(f'[BACI] Wrote {len(out)} records, {out.year.nunique()} years, to {args.output}')
    if missing:print('[BACI] INCOMPLETE COVERAGE. Missing years:',missing)

if __name__=='__main__':main()
