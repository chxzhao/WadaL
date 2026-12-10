"""Article-specific outputs from the recorded residual-wild/QUIC computation."""
from functools import lru_cache
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

import wild_engine
import global_whitener
import max2_replay
import loading_wild
import residual_boot
import new_calibration as fitted
wild_engine.source_core._whiten=global_whitener.whiten
# Hash source inputs once per process.
_source_hashes=wild_engine.source_hashes()
wild_engine.source_hashes=lambda: _source_hashes.copy()
ROOT=Path(os.environ['WADAL_EMPIRICAL_OUTPUT'])

@lru_cache(maxsize=6)
def panel(name):
    with np.load(ROOT/'data'/(name+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def upper(observed,bank,N,T):
    B=len(bank)
    count=1+np.count_nonzero(bank>=observed,axis=0)
    eps=max(1/(N+T),1/(B+2))
    c=np.mean(np.tan(np.pi*(.5-np.clip(count/(B+1),eps,1-eps))))
    return count,float(np.arctan2(1.,c)/np.pi)

def comparison_window(case):
    return (case['model'] == 'FF5' and case['T'] == 180 and
            'primary_monthly' in case['roles'] and
            case['family'] in ('SizeInv100_EW', 'SizeOP100_EW'))


def save_comparison_bank(path, native, arrays):
    # Save only the evidence used for the paired-window and solver checks.
    keys = ('orders', 'observed_raw', 'observed_white', 'white_observed_sums',
            'white_bank', 'raw_observed_sums', 'raw_bank', 'solver_KKT')
    evidence = {key: arrays[key] for key in keys}
    meta = native['meta']
    for key in ('seed', 'B', 'penalty', 'data_sha256', 'factor_sha256', 'sign_sha256'):
        evidence[key] = meta[key]
    evidence['observed_kkt'] = native['observed_glasso']['KKT']
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez_compressed(tmp, **evidence)
        except BaseException:
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name, path)


def fit(Y,F,B,seed,c=1.5,comparison_bank=None):
    native,a=wild_engine.evaluate(Y,F,B=B,seed=seed,penalty_scale=c,save_arrays=True)
    T,N=Y.shape
    p={k:float(native['pvalues'][k]) for k in ('PY','MAX','COM','max-k')}
    p['MAX2']=float(max2_replay.evaluate_max2(F,Y,np.zeros((1,N)))['pvalues'][0])
    u={}
    for key,side in [('adaL_E','raw'),('WadaL_E','white')]:
        obs=a[side+'_observed_sums'];bank=a[side+'_bank']
        count,p[key]=upper(obs,bank,N,T)
        cutoff=np.sort(bank,axis=0)[B-int(np.ceil(.05*(B+1)))+1] if B>=20 else bank.max(axis=0)
        for ix,k in enumerate(a['orders']):
            row=u.setdefault(int(k),{'k':int(k)})
            row.update({side+'_observed':float(obs[ix]),side+'_cutoff':float(cutoff[ix]),
                        side+'_tail_numerator':int(count[ix]),side+'_component_p':float(count[ix]/(B+1))})
    p['WMAX_GL_wild']=float((1+np.sum(np.max(a['white_coordinates']**2,axis=1)>=np.max(a['observed_white']**2)))/(B+1))
    if comparison_bank is not None:
        save_comparison_bank(comparison_bank, native, a)
    return p,a,list(u.values())

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)

def rows_csv(path,rows):
    rows=list(rows)
    if not rows: raise ValueError('No records for '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    tmp.replace(path)

def report_path(group,case):
    return ROOT/'jobs'/group/(case['id']+'.json')

def compute(job):
    kind,t=job
    path=report_path(kind,t)
    if path.exists(): return
    z=panel(t['family'])
    if kind=='fitted':
        value=fitted_case(z,t)
    else:
        ix=slice(int(t['start']),int(t['end'])+1); suffix=t['model'][-1]
        Y=z['Y'+suffix][ix];F=z['F'+suffix][ix]
        if kind=='diags':
            load=loading_wild.bootstrap(Y,F,int(t['seed']))
            seed=int(np.random.SeedSequence([int(t['seed']),1992026]).generate_state(1,dtype=np.uint64)[0])
            resid=residual_boot.bootstrap(Y,F,seed)
            l={'id':t['id'],'N':Y.shape[1],'B':999,'global_p':float(load['global_p']),'max_adjusted_flagged_assets':int(np.sum(load['max_adjusted_p']<.05))}
            r={'id':t['id'],'N':Y.shape[1],'B_D':199}
            for i,var in enumerate(['lb12','arch6']):
                r[var+'_flagged_assets']=int(np.sum(resid['max_adjusted_p'][i]<.05))
                r[var+'_global_p']=float(resid['global_p'][i])
            value={'l':l,'r':r}
        elif kind=='penalty':
            p0= json.loads(report_path('market',t).read_text())['row']['WadaL_E']
            value={'id':t['id'],'family':t['family'],'model':t['model'],'T':t['T'],'end_date':str(z['dates'][t['end']]),'WadaL_p_c1.5':p0}
            for c in (1,2):
                value['WadaL_p_c'+str(c)]=fit(Y,F,999,t['seed'],c)[0]['WadaL_E']
        else:
            bank = None
            if kind == 'market' and comparison_window(t):
                bank = ROOT / 'comparison_banks' / (t['id'] + '.npz')
            p,a,components=fit(Y,F,t['B'],t['seed'],comparison_bank=bank)
            row={k:t[k] for k in ('id','family','model','T','start','end','seed','B')}
            row.update(N=Y.shape[1],roles=json.dumps(t['roles'],separators=(',',':')),start_date=str(z['dates'][ix][0]),end_date=str(z['dates'][ix][-1]),**p)
            value={'row':row,'components':[dict(id=t['id'],**c) for c in components]}
            if bank is not None:
                value['comparison_bank_sha256'] = hashlib.sha256(bank.read_bytes()).hexdigest()
            if 'primary_monthly' in t['roles']:
                alphas=a['observed_alpha'].reshape(10,10)
                value['spread']={k:row[k] for k in ('id','family','model','T')}
                value['spread']['characteristic_high_minus_low_bps']=float(10000*np.mean(alphas[:,-1]-alphas[:,0]))
    atomic_json(path,value)

@lru_cache(maxsize=6)
def population(family,T):
    data=panel(family)
    return fitted.build_design(data['F5'][-T:],data['Y5'][-T:])

def fitted_case(z,t):
    design=population(t['family'],int(t['T']))
    Y,F,_=fitted.generate_dataset(design,t['law'],t['data_seed'])
    p,a,_=fit(Y,F,t['B'],t['bootstrap_seed'])
    base={k:t[k] for k in ('id','family','T','law','role','replication')}
    rows=[]
    if t['compute_power']:
        n=Y.shape[1];K=a['observed_precision'];ev,V=linalg.eigh(K,driver='evd')
        root=(V*np.sqrt(ev))@V.T
        alts=fitted.build_alternatives(design,t['power_seed'],(2,4,6))
        shifts=np.sqrt(design['information'])*np.stack([x['_alpha'] for x in alts])/np.sqrt(np.diag(a['observed_S']))
        raw=fitted._top_sums(a['observed_raw']+shifts,a['orders'])
        white=fitted._top_sums(a['observed_white']+shifts@root.T,a['orders'])
        for i,alt in enumerate(alts):
            rows.append(dict(direction=alt['direction'],delta=alt['delta'],adaL_E=upper(raw[i],a['raw_bank'],n,len(Y))[1],WadaL_E=upper(white[i],a['white_bank'],n,len(Y))[1]))
    return {'row':dict(base,**p),'power':rows}
