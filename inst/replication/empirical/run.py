"""Replicate the market application and fitted-portfolio experiments into an external directory."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
SOURCE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'

def worker_setup(out):
    os.environ['WADAL_EMPIRICAL_OUTPUT']=str(out)
    sys.path[:0]=[str(out/'engine'),str(out/'engine/vendor')]
    os.environ['MPLCONFIGDIR']=str(out/'.matplotlib')
    os.environ['XDG_CACHE_HOME']=str(out/'.cache')

def stage_engine(out):
    dest=out/'engine'
    for src in (SOURCE/'engine').rglob('*'):
        if not src.is_file() or '__pycache__' in src.parts or src.suffix in ('.so','.dylib','.pyc'): continue
        target=dest/src.relative_to(SOURCE/'engine')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=src.read_bytes():
            raise ValueError('The working engine differs from the package. Choose a new output directory: '+str(target))
        if not target.exists(): shutil.copyfile(src,target)
    worker_setup(out)
    import baseengine
    baseengine._load_quic()

def perform(jobs,workers,out):
    from paper import compute,report_path
    jobs=[(kind,c) for kind,c in jobs if not report_path(kind,c).exists()]
    if workers==1:
        for job in jobs: compute(job)
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=worker_setup,initargs=(out,)) as executor:
            for _ in executor.map(compute,jobs,chunksize=1): pass

def records(out,kind,cases):
    for c in cases:
        p=out/'jobs'/kind/(c['id']+'.json')
        if not p.exists(): raise FileNotFoundError(f'Missing {kind} case {c["id"]}. Run the corresponding stage.')
        yield json.loads(p.read_text())

def market(out,cases,workers):
    from paper import panel,rows_csv
    annual=[dict(c,B=1999) for c in cases if 'primary_monthly' in c['roles'] and str(panel(c['family'])['dates'][c['end']]).endswith('-12')]
    assert len(annual)==228
    perform([('market',c) for c in cases]+[('annual',c) for c in annual],workers,out)
    published=out/'results'/'combined'
    rows_csv(published/'market_pvalues.csv',(d['row'] for d in records(out,'market',cases)))
    rows_csv(published/'annual_refine_pvalues.csv',(d['row'] for d in records(out,'annual',annual)))
    rows_csv(out/'mechanism'/'component_accounting.csv',(r for d in records(out,'market',cases) for r in d['components']))
    rows_csv(out/'mechanism'/'window_economic_spreads.csv',(d['spread'] for d in records(out,'market',cases) if 'spread' in d))

def diagnostics(out,cases,workers):
    from paper import rows_csv
    primary=[t for t in cases if 'primary_monthly' in t['roles']]
    matched=[t for t in primary if t['model']=='FF5' and t['T']==180]
    groups={}
    for t in primary: groups.setdefault((t['family'],t['model'],t['T']),[]).append(t)
    sensitivity=[g[i] for g in groups.values() for i in (0,len(g)//2,len(g)-1)]
    assert len(matched)==434 and len(sensitivity)==36
    perform([('diags',t) for t in matched]+[('penalty',t) for t in sensitivity],workers,out)
    rows_csv(out/'diagnostics'/'loading_wild_windows.csv',(v['l'] for v in records(out,'diags',matched)))
    rows_csv(out/'diagnostics'/'residual_boot_windows.csv',(v['r'] for v in records(out,'diags',matched)))
    rows_csv(out/'sensitivity'/'comparison_matrix.csv',records(out,'penalty',sensitivity))
    (out/'dependent_multiplier').mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(out/'engine/block_signs.py'),'--workers',str(workers)],check=True)

def fitted(out,cases,workers):
    from paper import rows_csv
    perform([('fitted',t) for t in cases],workers,out)
    saved=list(records(out,'fitted',cases))
    dest=out/'fitted'
    rows_csv(dest/'fitted_null_draws.csv',(d['row'] for d in saved))
    rows_csv(dest/'fitted_power_draws.csv',(dict(id=d['row']['id'],family=d['row']['family'],**r) for d in saved for r in d['power']))
    subprocess.run([sys.executable,str(SOURCE/'format/fitted.py')],check=True)

def tables(out):
    for name in ('figures','tables','mechanism'): (out/name).mkdir(exist_ok=True)
    for script in sorted((SOURCE/'format').glob('*.py')):
        subprocess.run([sys.executable,str(script)],check=True)

def ff5_cases(cases, include_value_weighted=False):
    from paper import comparison_window
    matched = [c for c in cases if comparison_window(c)]
    if len(matched) != 434:
        raise ValueError("Expected 217 monthly FF5 windows for each equal-weighted sort")
    if include_value_weighted:
        annual = [c for c in cases if c['family'] == 'SizeInv100_VW' and c['model'] == 'FF5'
                  and c['T'] == 180 and 'annual_common_1993' in c['roles']]
        if len(annual) != 19:
            raise ValueError("Expected 19 value-weighted year-end windows")
        matched.extend(annual)
    return sorted(matched, key=lambda c: (c['family'], c['end']))


def comparisons(out, cases, workers, *, solver=False, compute=True):
    sys.path.insert(0, str(SOURCE / 'comparisons'))
    selected = ff5_cases(cases, include_value_weighted=not solver)
    if compute:
        perform([('market', c) for c in selected], workers, out)
    completed = list(records(out, 'market', selected))
    if solver:
        from solver import run
        run(out, completed, workers)
    else:
        from financial import run
        run(out, completed)


def label_run(out):
    files=[SOURCE/'run.py',*sorted((SOURCE/'engine').rglob('*.py')),*sorted((SOURCE/'design').rglob('*.py')),SOURCE/'design/sources.json',out/'data_fingerprints.json']
    h=hashlib.sha256()
    for p in files: h.update(p.read_bytes())
    key=out/'run_fingerprint.txt'
    if key.exists() and key.read_text().strip()!=h.hexdigest():
        raise ValueError('Input vintage or computation source changed; use a separate output directory.')
    key.write_text(h.hexdigest()+'\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['all','prepare','market','fitted','diagnostics','tables','comparisons','solver','smoke'])
    ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--raw-dir',type=Path)
    ap.add_argument('--workers',type=int,default=1);ap.add_argument('--allow-revised-data',action='store_true')
    ap.add_argument('--case',help='Run one named market or fitted case at its published budget')
    args=ap.parse_args();out=args.output_dir.resolve()
    if args.case and args.stage not in ('market','fitted'): ap.error('--case requires market or fitted')
    if out==SOURCE or SOURCE in out.parents: ap.error('Use an output directory outside the installed replication scripts.')
    if args.workers<=0: ap.error('--workers must be positive')
    out.mkdir(parents=True,exist_ok=True);worker_setup(out)
    if args.stage in ('prepare','all'):
        from design.prepare import prepare
        prepare(out,args.raw_dir,args.allow_revised_data)
        print('Six panel datasets prepared',flush=True)
        if args.stage=='prepare': return
    if args.stage == 'tables':
        tables(out)
        if (out / 'comparison_banks').is_dir():
            stage_engine(out)
            from design.calendar import tasks
            comparisons(out, tasks(out)[0], args.workers, compute=False)
        else:
            print("To add Tables 5 and S18, run the comparisons stage with prepared French inputs.")
        return
    stage_engine(out)
    if args.stage=='smoke':
        import numpy as np
        from paper import fit
        rng=np.random.default_rng(20261119);F=rng.normal(size=(60,3));Y=rng.normal(size=(60,45))
        p,a,_=fit(Y,F,11,73)
        print(json.dumps({'kind':'synthetic','orders':a['orders'].tolist(),'pvalues':p},indent=2)); return
    from design.calendar import tasks
    m,c=tasks(out);label_run(out)
    if args.case:
        cases = m if args.stage == 'market' else c
        chosen = next((job for job in cases if job['id'] == args.case), None)
        if chosen is None: ap.error('Unrecognized published case: ' + args.case)
        perform([(args.stage,chosen)],1,out)
        print(out/'jobs'/args.stage/(args.case+'.json'))
        return
    if args.stage in ('all','market'): market(out,m,args.workers)
    if args.stage in ('all','comparisons'): comparisons(out,m,args.workers)
    if args.stage in ('all','solver'): comparisons(out,m,args.workers,solver=True)
    if args.stage in ('all','fitted'): fitted(out,c,args.workers)
    if args.stage in ('all','diagnostics'):
        if not (out/'results/combined/market_pvalues.csv').exists():
            ap.error('Run the market stage in the same output directory before diagnostics.')
        diagnostics(out,m,args.workers)
    if args.stage == 'all': tables(out)

if __name__=='__main__': main()
