"""Reconstruct all six panels using only the nine published French Library ZIPs."""
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen
import zipfile
import numpy as np
from . import french

def prepare(out, raw_dir=None, allow_revised=False):
    manifest=json.loads((Path(__file__).parent/'sources.json').read_text())
    raw=out/'raw'; raw.mkdir(exist_ok=True)
    sources={}
    for stem,entry in manifest['files'].items():
        archive=(raw_dir or raw)/(stem+'_CSV.zip')
        if not archive.exists():
            if raw_dir: raise FileNotFoundError(f'Missing user-supplied archive {archive}')
            with urlopen(Request(entry['url'],headers={'User-Agent':'Academic research replication'}),timeout=120) as r:
                tmp=archive.with_suffix('.part')
                with tmp.open('wb') as f: shutil.copyfileobj(r,f)
                tmp.replace(archive)
        with zipfile.ZipFile(archive) as z:
            members=[n for n in z.namelist() if n.lower().endswith('.csv')]
            if len(members)!=1: raise ValueError(f'Expected one CSV in {archive.name}')
            csvfile=raw/(stem+'.csv')
            with z.open(members[0]) as a, csvfile.open('wb') as f: shutil.copyfileobj(a,f)
        sources[stem]={'local_csv':str(csvfile),'entry':entry}
    factors={k:french.read_block(sources[stem]) for k,stem in [('3','F-F_Research_Data_Factors'),('5','F-F_Research_Data_5_Factors_2x3')]}
    if factors['3']['labels']!=['Mkt-RF','SMB','HML','RF'] or factors['5']['labels']!=['Mkt-RF','SMB','HML','RMW','CMA','RF']:
        raise ValueError('Factor names or order changed')
    data=out/'data'; data.mkdir(exist_ok=True); checks={}
    for cfg in french.CONFIG:
        dates=french.months(cfg['start'],cfg['end'])
        parts=[]; labels=[]
        stems=[('',cfg['stem'])] if cfg['stem'] else french.COMPONENTS
        for family,stem in stems:
            b=french.read_block(sources[stem],cfg['weight'])
            returns,_=french.slice_block(b,dates);parts.append(returns)
            labels.extend([(family+'::' if family else '')+s for s in b['labels']])
        R=np.column_stack(parts)
        assert R.shape==(len(dates),cfg['N']) and len(set(labels))==cfg['N']
        a={'dates':dates,'assets':np.array(labels),'returns':R}
        for k in factors:
            values,_=french.slice_block(factors[k],dates)
            a['F'+k]=values[:,:-1]; a['RF'+k]=values[:,-1]; a['Y'+k]=R-values[:,-1,None]
        expected=manifest['analysis_arrays_sha256'][cfg['id']]
        actual={k:french.ah(a[k]) for k in french.KEYS}
        changed=[k for k in expected if actual[k]!=expected[k]]
        if changed and not allow_revised:
            raise ValueError(f"French Library vintage differs in {cfg['id']} {changed}. Supply the original vintage, or use --allow-revised-data in a separate directory.")
        checks[cfg['id']]=actual
        path=data/(cfg['id']+'.npz')
        with path.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,**{k:a[k] for k in french.KEYS})
        path.with_suffix('.tmp').replace(path)
    (out/'data_fingerprints.json').write_text(json.dumps(checks,indent=2))
    return checks
