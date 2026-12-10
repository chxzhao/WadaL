#!/usr/bin/env python3
"""Reproduce the Monte Carlo experiments in Section 3 and Appendix G.1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'engine'))
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

def configurations():
    import design
    designs = design.configurations()
    for design in designs:
        design.update(B=199, evaluation_replications=1000 if design['power_grid'] else 500,
                      reference_replications=999 if design['power_grid'] else 499)
    return designs

def freeze_run(out):
    """Bind resumable outputs to the design, numerical code and runtime."""
    import platform
    import numpy, scipy, threadpoolctl
    files=sorted(p for p in (ROOT/'engine').rglob('*') if p.suffix in ('.py','.C','.h'))
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    from design import MASTER_SEED
    record = dict(master_seed=MASTER_SEED,configurations=configurations(),sources=sources,
                  numpy=numpy.__version__,scipy=scipy.__version__,python=platform.python_version(),
                  system=platform.system(),architecture=platform.machine(),
                  blas=[{key:item.get(key) for key in ('internal_api','version','architecture','threading_layer')}
                        for item in threadpoolctl.threadpool_info()])
    manifest=out/'run_specification.json'
    if not manifest.exists():
        with tempfile.NamedTemporaryFile(mode='w',dir=out,delete=False) as f:
            json.dump(record,f,sort_keys=True,indent=2)
            name=f.name
        try:
            os.link(name,manifest)
        except FileExistsError:
            pass
        finally:
            os.unlink(name)
    if json.loads(manifest.read_text())!=record:
        raise ValueError('Existing outputs use another design or numerical runtime; choose a new output directory.')


def calculate_batch(job, out):
    import numpy as np
    import design
    from simulation_core import evaluate
    cfg,role,start,stop = job
    target = out/'batches'/cfg['id']/role/f'batch_{start:06d}_{stop:06d}.npz'
    if target.exists():
        # Atomic completion markers contain their whole seed range.
        with np.load(target,allow_pickle=False) as check:
            if (str(check['config_id'])!=cfg['id'] or str(check['role'])!=role or
                int(check['B'])!=cfg['B'] or not np.array_equal(check['rep_ids'],np.arange(start,stop))):
                raise ValueError(f'Checkpoint mismatch at {target}')
            _ = check['scores'],check['sensitivity_scores'],check['maxk_native_addone_numerator']
        return str(target)
    rows, sensitivities, numerators, seeds = [], [], [], []
    for rep in range(start,stop):
        panel = design.generate(cfg,rep,role)
        result = evaluate(panel['F'],panel['E'],panel['alphas'],cfg['B'],panel['bootstrap_seed'],
                          penalty_scale=cfg['penalty_scale'],maxk_K=cfg['maxk_K'])
        rows.append(result['scores'])
        sensitivities.append(result['sensitivity_scores'])
        numerators.append(np.rint(result['pvalues'][:,4]*(cfg['B']+1)).astype(np.uint16))
        seeds.append(panel['bootstrap_seed'])
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        name=tmp.name
        try:
            np.savez_compressed(tmp,config_id=cfg['id'],role=role,B=cfg['B'],
                                rep_ids=np.arange(start,stop),seeds=np.array(seeds,dtype=np.uint64),
                                scores=np.stack(rows),sensitivity_scores=np.stack(sensitivities),
                                maxk_native_addone_numerator=np.stack(numerators))
        except BaseException:
            os.unlink(name)
            raise
    os.replace(name,target)
    return str(target)

def verify_checksums(folder, expected):
    for filename,digest in expected.items():
        if hashlib.sha256((folder/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Invalid published aggregate {filename}')

def subprocess_python(script, *args):
    subprocess.run([sys.executable,str(ROOT/'tools'/script), *map(str,args)],check=True)

def write_signal_energy(out, n=200):
    import csv
    import numpy as np
    from design import covariance
    with (out / "signal_energy.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "N", "support", "whitened", "marginal", "ratio"])
        for model in (1, 3):
            # These two covariance designs are deterministic.
            parts = covariance(None, n, model, return_parts=True)
            precision = parts["precision"]
            diagonal = np.trace(precision)
            off_diagonal = np.sum(precision) - diagonal
            marginal = np.mean(1 / parts["d"])
            for m in range(1, n + 1):
                whitened = diagonal / n + (m - 1) * off_diagonal / (n * (n - 1))
                writer.writerow([model, n, m, whitened, marginal, whitened / marginal])


def render(source, out):
    write_signal_energy(out)
    subprocess_python('render.py',source,out)
    subprocess_python('plot_figures.py',out)
    subprocess_python('check_outputs.py',out)

def collect(out):
    from summary import collect as aggregate
    import pandas as pd
    # Two calibrations use the same observed and refitted component p-values.
    for tag,machine in [('summary',False),('summary_machine_epsilon',True)]:
        aggregate(configurations(),out,out/tag,machine)
    same={}
    for name in ['rates','paired','calibration_cutoffs','calibration_sensitivity_differences']:
        primary=pd.read_csv(out/'summary'/f'{name}.csv.gz')
        alt=pd.read_csv(out/'summary_machine_epsilon'/f'{name}.csv.gz')
        same[name]=bool(primary.equals(alt))
    (out/'clipping_sensitivity.json').write_text(json.dumps(same,indent=2)+'\n')
    render(out/'summary',out)

def smoke(out):
    """Use actual production seeds and all B=199 refits; compare original checkpoints."""
    import numpy as np
    from summary import native_probabilities
    design={c['id']:c for c in configurations()}
    expected=json.loads((ROOT/'published'/'seed_checks.json').read_text())
    records=[]
    for item in expected:
        cfg=design[item['id']]
        file=calculate_batch((cfg,item['role'],item['rep'],item['rep']+1),out/'smoke')
        with np.load(file,allow_pickle=False) as bank:
            if int(bank['seeds'][0])!=item['seed']:
                raise ValueError('Bootstrap seed mismatch')
            scores=bank['scores'][0,item['support']]
            p=native_probabilities(scores,bank['maxk_native_addone_numerator'][0,item['support']],cfg['B'])
            if not np.allclose(p,item['probabilities'],rtol=2e-7,atol=2e-7):
                raise ValueError('Upper tails differ from published seed fixture: '+item['id']+' '+str(p))
            records.append(dict(config=cfg['id'],role=item['role'],rep=item['rep'],
                                support=item['support'],B=cfg['B'],probabilities=p.tolist()))
    (out/'smoke_checks.json').write_text(json.dumps(records,indent=2)+'\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['published','smoke','full','collect'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--config',help='one paper configuration, e.g. M1_normal_N100_T100')
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    out=args.output.expanduser().resolve()
    if args.workers<1: parser.error('--workers must be positive')
    if args.config and args.mode!='full': parser.error('use --config with full')
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('WADAL_QUIC_CACHE',str(out/'cache'/'quic'))
    os.environ.setdefault('MPLCONFIGDIR',str(out/'cache'/'matplotlib'))
    os.environ.setdefault('XDG_CACHE_HOME',str(out/'cache'/'fonts'))
    if args.mode in ('full','collect'):
        freeze_run(out)
    if args.mode=='published':
        meta=json.loads((ROOT/'published'/'provenance.json').read_text())
        verify_checksums(ROOT/'published',meta['aggregate_sha256'])
        archived_comparison = {
            name.removesuffix('.csv.gz'): digest==meta['machine_epsilon_aggregate_sha256'][name]
            for name,digest in meta['aggregate_sha256'].items()}
        (out/'clipping_sensitivity.json').write_text(json.dumps(archived_comparison,indent=2)+'\n')
        render(ROOT/'published',out)
    elif args.mode=='smoke':
        smoke(out)
    elif args.mode=='collect':
        collect(out)
    else:
        configs=configurations()
        if args.config:
            configs=[c for c in configs if c['id']==args.config]
            if not configs: parser.error('unknown configuration')
        jobs=[(c,role,b,min(b+10,c[role+'_replications'])) for c in configs
              for role in ('reference','evaluation') for b in range(0,c[role+'_replications'],10)]
        if args.workers==1:
            for job in jobs: calculate_batch(job,out)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for _ in pool.map(calculate_batch,jobs,repeat(out)): pass
        if not args.config: collect(out)
    print(f'{args.mode} complete: {out}')

if __name__=='__main__': main()
