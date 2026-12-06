"""Published calendar, integer seeds and fitted-design replications."""
import numpy as np
FAMILIES=['SizeOP100_EW','SizeInv100_EW','SizeOP100_VW','SizeInv100_VW','Industry49_VW','Characteristic100_VW']
PRIMARY=FAMILIES[:2]
LENGTHS=[120,180,240]
def tasks(ROOT):
    out={}
    def add(family,model,T,end,role,dates,fi):
        start=end-T+1;date=str(dates[end]).replace('-','')
        ident=f'{family}_{model}_T{T}_{date}'
        if ident not in out:
            out[ident]=dict(id=ident,family=family,model=model,T=T,start=start,end=end,
                seed=261119000000+fi*10000000+(0 if model=='FF3' else 1)*1000000+T*1000+end,
                B=999,audit=False,roles=[],panel_file=f'data/{family}.npz')
        if role not in out[ident]['roles']:out[ident]['roles'].append(role)
        return ident
    for fi,family in enumerate(FAMILIES):
        with np.load(ROOT/'data'/f'{family}.npz') as z:dates=z['dates'].astype(str)
        first_common=int(np.flatnonzero(dates=='1993-01')[0])
        for model in ['FF3','FF5']:
            for T in LENGTHS:
                if family in PRIMARY:
                    ids=[add(family,model,T,e,'primary_monthly',dates,fi) for e in range(first_common+T-1,len(dates))]
                    out[ids[0]]['audit']=out[ids[-1]]['audit']=True
                annual=[]
                for e in range(T-1,len(dates)):
                    if not dates[e].endswith('-12'):continue
                    ident=add(family,model,T,e,'annual_full_history',dates,fi);annual.append(ident)
                    role='annual_common_1993' if e-T+1>=first_common else 'annual_pre1993_start'
                    if role not in out[ident]['roles']:out[ident]['roles'].append(role)
                out[annual[0]]['audit']=out[annual[-1]]['audit']=True
    market=list(out.values())
    assert len(market)==3546 and sum('primary_monthly' in t['roles'] for t in market)==2604
    assert sum('annual_common_1993' in t['roles'] for t in market)==684
    assert len({t['seed'] for t in market})==len(market)
    cal=[]
    for fi,family in enumerate(PRIMARY):
        for T in LENGTHS:
            laws=['t5']+(['normal','chisq10'] if T==240 else [])
            for law in laws:
                li=['t5','normal','chisq10'].index(law)
                repetitions=399 if law=='t5' and T==240 else 200
                for rep in range(repetitions):
                    role='evaluation' if rep<200 else 'null_reference'
                    offset=fi*100000000+T*100000+li*10000+rep
                    cal.append(dict(id=f'{family}_FF5_T{T}_{law}_r{rep:03d}',family=family,model='FF5',T=T,
                        law=law,replication=rep,role=role,B=999,data_seed=361119000000+offset,
                        bootstrap_seed=461119000000+offset,power_seed=561119000000+offset,
                        compute_power=law=='t5' and T==240 and role=='evaluation',
                        audit=rep in [0,199] or (role=='null_reference' and rep in [200,398]),
                        panel_file=f'data/{family}.npz'))
    assert len(cal)==2398 and sum(t['role']=='evaluation' for t in cal)==2000
    assert sum(t['compute_power'] for t in cal)==400
    return market,cal

