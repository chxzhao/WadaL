"""Original residual-wild numerical engine used to produce refitted score banks.

paper.fit reads the observed top sums and all refitted top sums from this
engine. It calculates the published adaL and WadaL probabilities using the
inclusive add-one empirical upper tail at every order. Older calibrations
returned alongside the banks are retained for source compatibility.
"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import sys,time,json,hashlib,traceback
import numpy as np
from scipy import linalg,stats
from threadpoolctl import threadpool_limits

VENDOR=Path(__file__).resolve().parent/'vendor'
if str(VENDOR) not in sys.path:sys.path.insert(0,str(VENDOR))
import baseengine
import simulation_core as source_core
from glasso_components import solve_glasso,principal_score

VERSION='native-residual-wild-real-data-glasso-v1'
METHODS=tuple(source_core.METHODS)
DIAGNOSTIC_FIELDS=('KKT','iterations','precision_density','min_precision_eigenvalue',
                   'max_precision_eigenvalue','maximum_component_size','component_count',
                   'inverse_max_error','quic_block_count','pair_count')


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_hash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def _dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temp,path)
def _npz(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(temp,path)
def source_hashes():
    manifest=json.loads((VENDOR/'SOURCE_MANIFEST.json').read_text())
    hashes={}
    for name,entry in manifest['unchanged_vendor_files'].items():
        actual=file_hash(VENDOR/name)
        if actual!=entry['sha256']:raise RuntimeError('Changed frozen vendor source: '+name)
        hashes[name]=actual
    hashes['wild_engine.py']=file_hash(__file__)
    hashes['SOURCE_MANIFEST.json']=file_hash(VENDOR/'SOURCE_MANIFEST.json')
    return hashes

def _diagnostics():
    return dict(solve_calls=0,role_counts={},maximum_KKT=0.,maximum_inverse_error=0.,
        maximum_iterations=0,maximum_component_size=0,minimum_precision_eigenvalue=float('inf'),
        maximum_precision_eigenvalue=0.,sum_precision_density=0.,quic_blocks=0,
        closed_form_pairs=0,failed_draws=0,full_global_KKT_checked=True)
def _add_diagnostics(target,other):
    for key in ('solve_calls','sum_precision_density','quic_blocks','closed_form_pairs','failed_draws'):target[key]+=other[key]
    for role,count in other['role_counts'].items():target['role_counts'][role]=target['role_counts'].get(role,0)+count
    for key in ('maximum_KKT','maximum_inverse_error','maximum_iterations','maximum_component_size','maximum_precision_eigenvalue'):target[key]=max(target[key],other[key])
    target['minimum_precision_eigenvalue']=min(target['minimum_precision_eigenvalue'],other['minimum_precision_eigenvalue'])

def alltail_combine(observed,bank,N,T):
    """Published empirical-style sensitivity, distinct from simulation main rule."""
    observed=np.asarray(observed,float);bank=np.asarray(bank,float)
    component=(1+np.sum(bank>=observed[None,:],axis=0))/(len(bank)+1)
    eps=1/(N+T);clipped=np.clip(component,eps,1-eps)
    scalar=float(np.mean(1/np.tan(np.pi*clipped)))
    probability=float(stats.cauchy.sf(scalar))
    return dict(component_pvalues=component,clipped_component_pvalues=clipped,
                score=scalar,pvalue=probability,epsilon=eps,
                rule='Every k inclusive add-one empirical tail; clip1/(N+T); analytic Cauchy')

def _maxk(a,penalty,gaussian,maxk_K,diagnostics):
    """Literal simulation-core native max-k equations plus saved audit arrays."""
    T,N,v=a['T'],a['N'],a['v'];norm=np.sqrt(a['information']);numerator=a['numerator'];S=a['S']
    alpha=numerator/norm;delta=np.log(np.log(T))*np.sqrt(np.log(N))
    screen=np.abs(numerator)/np.sqrt(np.diag(S))*np.sqrt(T/v)>delta
    missed=alpha*(~screen);covariance=(v/T)*S+np.outer(missed,missed)
    sd=np.sqrt(np.diag(covariance));R=covariance/sd[:,None]/sd[None,:];R=(R+R.T)/2;np.fill_diagonal(R,1.)
    _,K,meta=solve_glasso(R,penalty);source_core._merge_diagnostics(diagnostics,meta,'maxk_observed')
    theta=K/sd[:,None]/sd[None,:];denom=np.sqrt(np.diag(theta));innovated=(theta@numerator)/denom
    upper=min(int(maxk_K),N);orders=np.arange(1,upper+1)
    observed=baseengine.top_sums(innovated,orders)*(T/(norm*norm))
    trans=a['residuals']@theta/denom[None,:]/norm
    bank=baseengine.top_sums(gaussian@trans,orders);mean=bank.mean(axis=0);sd_boot=bank.std(axis=0,ddof=0)
    if np.any(sd_boot<=0):raise ArithmeticError('Degenerate max-k Gaussian scale')
    zobs=(observed-mean)/sd_boot;zboot=(bank-mean)/sd_boot;scores={};pvalues={}
    for k in sorted({min(5,upper),min(10,upper),upper}):
        scores[k]=float(np.max(zobs[:k]));pvalues[k]=float((1+np.sum(np.max(zboot[:,:k],axis=1)>=scores[k]))/(len(bank)+1))
    return dict(scores=scores,pvalues=pvalues,screen_count=int(screen.sum()),solver=meta,
                theta=theta,screen=screen,observed=observed,bank=bank,mean=mean,sd=sd_boot,
                selected_k=int(np.argmax(zobs)+1))

def evaluate(Y,F,B=999,seed=20261117,penalty_scale=1.5,maxk_K=30,
             chunk_size=128,cache_dir=None,save_arrays=True,progress=None,save_full_debug=False):
    """Return (result, arrays), or result if save_arrays=False.

    cache_dir stores immutable source/data/seed-bound wild chunks. B specifies
    both residual-wild and native max-k Gaussian bank size; bootstrap banks
    exclude the observed sample. No failed draw is dropped. `save_full_debug`
    additionally returns full Gaussian multipliers and bootstrap numerators;
    minimal arrays retain their hashes and exact seeds instead.
    """
    started=time.perf_counter()
    if int(B)!=B or B<2 or int(chunk_size)!=chunk_size or chunk_size<1:raise ValueError('Need integer B>=2 and positive chunk_size')
    if int(maxk_K)!=maxk_K or maxk_K<1:raise ValueError('maxk_K must be a positive integer')
    B=int(B);seed=int(seed);Y=np.asarray(Y,float);F=np.asarray(F,float)
    if F.ndim==1:F=F[:,None]
    if Y.ndim!=2 or F.ndim!=2 or len(Y)!=len(F) or not np.isfinite(Y).all() or not np.isfinite(F).all():raise ValueError('Need finite Y(T,N),F(T,p)')
    hashes=source_hashes();cache=Path(cache_dir) if cache_dir is not None else None
    with threadpool_limits(limits=1):
        a=baseengine.fit(Y,F);T,N,v=a['T'],a['N'],a['v'];grid=baseengine.candidate_grid(N)
        penalty=float(penalty_scale*np.sqrt(np.log(N)/T))
        if not np.isfinite(penalty) or penalty<=0:raise ValueError('Need finite positive penalty')
        configuration=dict(version=VERSION,source_hashes=hashes,T=T,N=N,p=a['p'],B=B,seed=seed,
            penalty_scale=float(penalty_scale),penalty=penalty,maxk_K=min(int(maxk_K),N),
            data_sha256=array_hash(Y),factor_sha256=array_hash(F),chunk_size=int(chunk_size))
        signature=hashlib.sha256(json.dumps(configuration,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if cache is not None:
            cache.mkdir(parents=True,exist_ok=True);config_path=cache/'configuration.json'
            if config_path.exists():
                if json.loads(config_path.read_text())!=configuration:raise RuntimeError('Incompatible wild cache configuration')
            else:_dump(config_path,configuration)
        diagnostics=_diagnostics()
        observed_raw=a['raw'];raw_sums=baseengine.top_sums(observed_raw,grid)
        white,K,cov,observed_meta=source_core._whiten(a['S'],a['numerator'],penalty,diagnostics,'WadaL_observed')
        white_sums=baseengine.top_sums(white,grid)
        rng=np.random.default_rng(seed)
        signs=rng.choice(np.array([-1.,1.]),size=(B,T))
        numerators=(signs*a['h'])@a['residuals']
        qx=linalg.qr(a['X'],mode='economic',check_finite=False)[0]
        gram=a['residuals'].T@a['residuals']
        raw_bank=np.empty((B,len(grid)));white_bank=np.empty_like(raw_bank)
        white_coordinates=np.empty((B,N));audit_indices=[];audit_precision=[];audit_covariance=[]
        solver={key:np.empty(B) for key in DIAGNOSTIC_FIELDS};covariance_hash=np.empty(B,dtype='U64')
        chunks_reused=0;chunks_computed=0
        for start in range(0,B,int(chunk_size)):
            end=min(start+int(chunk_size),B);stem=f'wild_{start:06d}_{end:06d}'
            npzpath=cache/(stem+'.npz') if cache is not None else None;jsonpath=cache/(stem+'.json') if cache is not None else None
            if npzpath is not None and npzpath.exists() and jsonpath.exists():
                record=json.loads(jsonpath.read_text())
                if record['configuration_signature']!=signature or record['start']!=start or record['end']!=end or record['array_sha256']!=file_hash(npzpath):raise RuntimeError('Changed/stale wild chunk')
                with np.load(npzpath,allow_pickle=False) as z:data={key:z[key].copy() for key in z.files}
                if not np.array_equal(data['draw_indices'],np.arange(start,end)):raise RuntimeError('Wrong cached draw indices')
                chunk_diag=record['diagnostics'];chunks_reused+=1
            else:
                try:
                    part=signs[start:end]
                    projections=np.array([(part*qx[:,j])@a['residuals'] for j in range(qx.shape[1])])
                    audit_ids=np.array([j for j in (0,B-1) if start<=j<end],dtype=int)
                    data=dict(draw_indices=np.arange(start,end),raw_bank=np.empty((end-start,len(grid))),white_bank=np.empty((end-start,len(grid))),covariance_sha256=np.empty(end-start,dtype='U64'),
                        white_coordinates=np.empty((end-start,N)),audit_draw_indices=audit_ids,
                        audit_draw_precision=np.empty((len(audit_ids),N,N)),audit_draw_glasso_covariance=np.empty((len(audit_ids),N,N)))
                    for key in DIAGNOSTIC_FIELDS:data['solver_'+key]=np.empty(end-start)
                    chunk_diag=_diagnostics()
                    for local,b in enumerate(range(start,end)):
                        S_b=(gram-projections[:,local].T@projections[:,local])/v;S_b=(S_b+S_b.T)/2
                        sd_b=np.sqrt(np.diag(S_b))
                        if np.any(sd_b<=0) or not np.isfinite(sd_b).all():raise ArithmeticError(f'Bootstrap variance failure at draw{b}')
                        data['raw_bank'][local]=baseengine.top_sums(numerators[b]/sd_b,grid)
                        white_b,K_b,C_b,meta=source_core._whiten(S_b,numerators[b],penalty,chunk_diag,'WadaL_bootstrap')
                        data['white_bank'][local]=baseengine.top_sums(white_b,grid)
                        data['white_coordinates'][local]=white_b
                        if b in audit_ids:
                            audit_position=int(np.flatnonzero(audit_ids==b)[0])
                            data['audit_draw_precision'][audit_position]=K_b
                            data['audit_draw_glasso_covariance'][audit_position]=C_b
                        data['covariance_sha256'][local]=array_hash(S_b)
                        for key in DIAGNOSTIC_FIELDS:data['solver_'+key][local]=meta.get(key,0.)
                    if npzpath is not None:
                        _npz(npzpath,data);_dump(jsonpath,dict(configuration_signature=signature,start=start,end=end,array_sha256=file_hash(npzpath),diagnostics=chunk_diag))
                    chunks_computed+=1
                except Exception as error:
                    if cache is not None:_dump(cache/'failures'/f'{stem}_{time.time_ns()}.json',dict(configuration_signature=signature,start=start,end=end,error=repr(error),traceback=traceback.format_exc()))
                    raise
            _add_diagnostics(diagnostics,chunk_diag)
            raw_bank[start:end]=data['raw_bank'];white_bank[start:end]=data['white_bank'];covariance_hash[start:end]=data['covariance_sha256']
            white_coordinates[start:end]=data['white_coordinates']
            audit_indices.extend(data['audit_draw_indices'].tolist());audit_precision.extend(data['audit_draw_precision']);audit_covariance.extend(data['audit_draw_glasso_covariance'])
            for key in DIAGNOSTIC_FIELDS:solver[key][start:end]=data['solver_'+key]
            if progress is not None:progress(dict(stage='wild',completed=end,total=B,chunks_reused=chunks_reused,chunks_computed=chunks_computed,seconds=time.perf_counter()-started))
        raw_ad=source_core.adaptive_combine(raw_sums,raw_bank,grid);white_ad=source_core.adaptive_combine(white_sums,white_bank,grid)
        raw_all=alltail_combine(raw_sums,raw_bank,N,T);white_all=alltail_combine(white_sums,white_bank,N,T)
        # Same RNG stream and call order as the authoritative simulation core.
        gaussian=rng.standard_normal((B,T));maxk=_maxk(a,penalty,gaussian,maxk_K,diagnostics)
        scores,native,rho2=baseengine.native_py_max(observed_raw,a['S'],v,T)
        pvalues=dict(native);pvalues.update({'max-k':maxk['pvalues'][min(int(maxk_K),N)],'adaL':float(raw_ad['pvalues'][0]),'WadaL':float(white_ad['pvalues'][0])})
        scores.update({'max-k':maxk['scores'][min(int(maxk_K),N)],'adaL':float(raw_ad['scores'][0]),'WadaL':float(white_ad['scores'][0])})
        if not all(np.isfinite(pvalues[m]) and 0<=pvalues[m]<=1 for m in METHODS):raise ArithmeticError('Invalid method probability')
        diagnostics['mean_precision_density']=diagnostics.pop('sum_precision_density')/diagnostics['solve_calls'];diagnostics['wall_seconds']=time.perf_counter()-started
        metadata=dict(configuration,configuration_signature=signature,residual_df=v,candidate_orders=grid.tolist(),information=a['information'],
            calibration='Native method-specific: analytic PY/MAX/COM; Rademacher residual-wild adaL/WadaL; Gaussian-multiplier max-k',
            combination='k5 empirical inclusive add-one; remaining orders bootstrap mean/sample-SD normal tail; machine-eps clip; equal-weight analytic Cauchy',
            covariance_input='Ordinary unrestricted OLS residual covariance, refitted in every wild draw',
            bootstrap_null='Y*=F beta_hat + diag(xi) unrestricted OLS residuals; common date sign across assets',
            glasso_solver='Exact connected-component decomposition of unchanged global offdiagonal glasso objective',
            maxk_calibration='Frozen screened precision, Gaussian multipliers; K30 main, K5/K10 supplemental',
            no_G_calibration=True,no_Hard_or_LW_estimator_comparison=True,bootstrap_refits=B,chunks_reused=chunks_reused,chunks_computed=chunks_computed,
            sign_sha256=array_hash(signs),gaussian_multiplier_sha256=array_hash(gaussian),observed_alpha_sha256=array_hash(a['alpha']),
            saved_white_coordinates='Every bootstrap row, float64',audit_draw_indices=[0,B-1],
            matrix_audit_scope='Observed plus fixed first/last bootstrap precision and fitted covariance matrices; all per-draw ordered sums and diagnostics are retained')
        result=dict(meta=metadata,methods=list(METHODS),pvalues=pvalues,observed_statistics={k:float(z) for k,z in scores.items()},
            adaL_candidate_pvalues=raw_ad['component_pvalues'][0].tolist(),WadaL_candidate_pvalues=white_ad['component_pvalues'][0].tolist(),
            supplemental_pvalues={'adaL_alltail':raw_all['pvalue'],'WadaL_alltail':white_all['pvalue'],**{f'max-k_K{k}':p for k,p in maxk['pvalues'].items()}},
            alltail_candidate_pvalues={'adaL':raw_all['component_pvalues'].tolist(),'WadaL':white_all['component_pvalues'].tolist()},
            observed_glasso=observed_meta,observed_maxk_glasso=maxk['solver'],maxk_selected_k=maxk['selected_k'],maxk_screen_count=maxk['screen_count'],observed_PY_rho2=rho2,diagnostics=diagnostics)
        if not save_arrays:return result
        arrays=dict(Y=Y,F=F,orders=grid,signs=signs.astype(np.int8),observed_alpha=a['alpha'],observed_S=a['S'],residuals=a['residuals'],h=a['h'],
            observed_raw=observed_raw,observed_white=white,observed_precision=K,observed_glasso_covariance=cov,
            raw_bank=raw_bank,white_bank=white_bank,raw_observed_sums=raw_sums,white_observed_sums=white_sums,
            white_coordinates=white_coordinates,audit_draw_indices=np.asarray(audit_indices,dtype=int),
            audit_draw_precision=np.asarray(audit_precision),audit_draw_glasso_covariance=np.asarray(audit_covariance),
            raw_component_pvalues=raw_ad['component_pvalues'][0],white_component_pvalues=white_ad['component_pvalues'][0],
            raw_bank_mean=raw_ad['bank_mean'],raw_bank_sample_sd=raw_ad['bank_sample_sd'],white_bank_mean=white_ad['bank_mean'],white_bank_sample_sd=white_ad['bank_sample_sd'],
            raw_clipped_component_pvalues=raw_ad['clipped_component_pvalues'][0],white_clipped_component_pvalues=white_ad['clipped_component_pvalues'][0],
            raw_alltail_component_pvalues=raw_all['component_pvalues'],white_alltail_component_pvalues=white_all['component_pvalues'],
            observed_Theta_maxk=maxk['theta'],maxk_screen=maxk['screen'],maxk_observed_sums=maxk['observed'],maxk_bootstrap_sums=maxk['bank'],maxk_bootstrap_mean=maxk['mean'],maxk_bootstrap_sd=maxk['sd'],
            bootstrap_covariance_sha256=covariance_hash)
        for key in DIAGNOSTIC_FIELDS:arrays['solver_'+key]=solver[key]
        if save_full_debug:arrays.update(gaussian_multipliers=gaussian,bootstrap_numerators=numerators)
        return result,arrays
