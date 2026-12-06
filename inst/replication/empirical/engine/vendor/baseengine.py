"""Graphical-Lasso whitened L tests and matched Gaussian group calibration.

This implementation is standalone apart from NumPy/SciPy/threadpoolctl and the
bundled, GPL-3.0 QUIC source. A finite random group orbit includes the identity.
Every row reruns the same estimator, and all adaptive standardizations/ranks are
symmetric in the complete table. The exact randomization interpretation requires
date-independent Gaussian errors with a common covariance, conditional on F.

The native analytic PY/MAX/COM and native residual-wild adaL/max-k functions are
also supplied; they are separate calibrations and never substituted for group p.
"""
from __future__ import annotations
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import numpy as np
from scipy import linalg, stats
from threadpoolctl import threadpool_limits

VERSION = "glasso-correlation-principal-root-common-G-v1"
METHODS = ("PY", "MAX", "COM", "max-k", "adaL", "WadaL")
_QUIC = None


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def candidate_grid(N):
    """Original sparse/dyadic candidate grid, with the same fixed endpoint 5."""
    if N < 40:
        raise ValueError("Original candidate grid requires N>=40")
    last = int(np.floor(np.log2(N / 20.0)))
    return np.array(sorted({5, *(int(np.ceil(N / 2**j))
                                for j in range(1, last + 1))}), dtype=int)


def top_sums(scores, orders):
    squares = np.asarray(scores, float)**2
    return np.cumsum(np.sort(squares, axis=-1)[..., ::-1], axis=-1)[..., np.asarray(orders)-1]


def fit(Y, F):
    Y = np.asarray(Y, float)
    F = np.asarray(F, float)
    if F.ndim == 1:
        F = F[:, None]
    T, N = Y.shape
    if F.shape[0] != T or not np.all(np.isfinite(Y)) or not np.all(np.isfinite(F)):
        raise ValueError("Y/F must be finite and share dates")
    X = np.column_stack((np.ones(T), F))
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("Singular intercept/factor design")
    coef = linalg.lstsq(X, Y, check_finite=False)[0]
    residuals = Y - X @ coef
    v = T-X.shape[1]
    if v <= 4:
        raise ValueError("Residual degrees of freedom must exceed four")
    S = residuals.T @ residuals / v
    sd = np.sqrt(np.diag(S))
    if np.any(sd <= 0):
        raise ValueError("Nonpositive residual variance")
    if F.shape[1]:
        qf = linalg.qr(F, mode="economic", check_finite=False)[0]
        one = np.ones(T)-qf@(qf.T@np.ones(T))
    else:
        one = np.ones(T)
    information = float(one@one)
    h = one/np.sqrt(information)
    numerator = h@Y
    return dict(T=T,N=N,p=F.shape[1],v=v,F=F,X=X,coef=coef,
                alpha=coef[0],residuals=residuals,S=S,sd=sd,
                information=information,h=h,numerator=numerator,
                raw=numerator/sd)


def contrast_basis(F):
    """Orthogonal factor contrasts making intercept coordinates all 1/sqrt(m)."""
    F = np.asarray(F, float)
    if F.ndim == 1:
        F = F[:, None]
    T,p = F.shape
    if p:
        q,r = linalg.qr(F,mode="full",check_finite=False)
        if np.linalg.matrix_rank(r[:p]) != p:
            raise ValueError("F is not full rank")
        Q=q[:,p:]
        one=np.ones(T)-q[:,:p]@(q[:,:p].T@np.ones(T))
    else:
        Q=np.eye(T);one=np.ones(T)
    norm=float(linalg.norm(one))
    if norm < 1e-10:
        raise ValueError("Intercept belongs to the factor span")
    h=one/norm
    c=np.full(T-p,1/np.sqrt(T-p))
    d=Q.T@h-c
    if linalg.norm(d)>1e-12:
        d=d/linalg.norm(d)
        Q=Q-2*np.outer(Q@d,d)
    return Q,h,c,norm


def _load_quic():
    global _QUIC
    if _QUIC is not None:
        return _QUIC
    folder=Path(__file__).resolve().parent/"engine_quic"
    system=platform.system()
    library=folder/(f"libquic-{platform.machine()}.dylib" if system=="Darwin" else "libquic.so")
    if not library.exists():
        compiler=shutil.which(os.environ.get("CXX","c++"))
        if compiler is None:
            raise RuntimeError("QUIC needs a C++ compiler and LAPACK/BLAS")
        flags=(["-arch",platform.machine(),"-dynamiclib","-framework","Accelerate"] if system=="Darwin"
               else ["-shared","-fPIC","-llapack","-lblas"])
        command=[compiler,"-O3",str(folder/"QUIC.C"),"-o",str(library)]+flags
        completed=subprocess.run(command,capture_output=True,text=True)
        if completed.returncode:
            raise RuntimeError("QUIC compilation failed: "+completed.stderr)
    handle=ct.CDLL(str(library))
    f=handle.QUIC
    double=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    uint=np.ctypeslib.ndpointer(dtype=np.uint32,flags="C_CONTIGUOUS")
    f.argtypes=[ct.c_char,ct.POINTER(ct.c_uint32),double,double,
                ct.POINTER(ct.c_uint32),double,ct.POINTER(ct.c_double),
                ct.POINTER(ct.c_int32),ct.POINTER(ct.c_uint32),double,
                double,double,double,uint,double]
    f.restype=None
    _QUIC=(f,handle)
    return _QUIC


def glasso(R, penalty, tol=1e-8, max_iter=300):
    """Off-diagonal glasso, identity initialization, deterministic coordinate RNG.

    Returns (covariance, precision, diagnostics). No p-based tuning, warm start,
    spectral clipping, silently omitted failed draw, or alternate estimator.
    """
    f,_ = _load_quic()
    R=np.ascontiguousarray((np.asarray(R,float)+np.asarray(R,float).T)/2)
    N=R.shape[0]
    if penalty<=0 or not np.all(np.isfinite(R)) or np.any(np.diag(R)<=0):
        raise ValueError("Invalid glasso input")
    weights=np.full((N,N),float(penalty));np.fill_diagonal(weights,0.)
    precision=np.eye(N);covariance=np.eye(N)
    objective=np.zeros(1);cpu=np.zeros(1);gap=np.zeros(1)
    iterations=np.zeros(1,dtype=np.uint32)
    n=ct.c_uint32(N);path=ct.c_uint32(1)
    tolerance=ct.c_double(tol);message=ct.c_int32(0);maximum=ct.c_uint32(max_iter)
    # QUIC shuffles active coordinates using C rand; resetting it makes the
    # numerical map identical for every input, independent of orbit row order.
    ct.CDLL(None).srand(1)
    f(b"d",ct.byref(n),R,weights,ct.byref(path),np.ones(1),
      ct.byref(tolerance),ct.byref(message),ct.byref(maximum),precision,
      covariance,objective,cpu,iterations,gap)
    precision=(precision+precision.T)/2
    covariance=(covariance+covariance.T)/2
    off=~np.eye(N,dtype=bool);nz=np.abs(precision)>1e-9
    gradient=R-covariance
    error=np.zeros_like(R)
    error[nz&off]=np.abs((gradient+weights*np.sign(precision))[nz&off])
    error[~nz&off]=np.maximum(np.abs(gradient[~nz&off])-penalty,0.)
    error[np.diag_indices(N)]=np.abs(np.diag(gradient))
    kkt=float(error.max())
    if iterations[0]>=max_iter or not np.all(np.isfinite(precision)) or kkt>1e-4:
        raise RuntimeError(f"QUIC failure: iter={iterations[0]}, gap={gap[0]}, KKT={kkt}")
    return covariance,precision,dict(solver="QUIC 1.2",iterations=int(iterations[0]),
        dual_gap=float(gap[0]),KKT=kkt,objective=float(objective[0]),
        precision_density=float(np.mean(np.abs(precision[off])>1e-9)),
        correlation_diagonal_error=float(np.max(np.abs(np.diag(covariance)-1))))


def glasso_score(S, numerator, penalty):
    sd=np.sqrt(np.diag(S))
    if np.any(sd<=0):
        raise ArithmeticError("Nonpositive covariance diagonal")
    R=S/sd[:,None]/sd[None,:]
    np.fill_diagonal(R,1.)
    covariance,precision,meta=glasso(R,penalty)
    eigen,vectors=linalg.eigh(precision,check_finite=False,driver="evr")
    if eigen[0]<=0:
        raise ArithmeticError("QUIC returned nonpositive precision eigenvalue")
    score=vectors@(np.sqrt(eigen)*(vectors.T@(numerator/sd)))
    meta.update(min_precision_eigenvalue=float(eigen[0]),
                max_precision_eigenvalue=float(eigen[-1]))
    return score,meta,precision,covariance


def native_py_max(raw,S,v,T):
    N=len(raw)
    sd=np.sqrt(np.diag(S));R=S/sd[:,None]/sd[None,:]
    off=R[np.triu_indices(N,1)]
    threshold=float(stats.norm.isf(.1/(2*(N-1)))**2)
    rho2=float(np.mean(off**2*(v*off**2>=threshold)))
    center=v/(v-2)
    denominator=center*np.sqrt(2*(v-1)/(v-4)*(1+(N-1)*rho2))
    py=float((np.sum(raw**2)-N*center)/np.sqrt(N)/denominator)
    py_p=float(stats.norm.sf(py))
    mx=float((np.max(raw**2)-2*np.log(N)+np.log(np.log(N)))/
             (1+1/np.log(T*np.sqrt(N))))
    with np.errstate(over="ignore"):
        max_p=float(-np.expm1(-np.exp(-mx/2)/np.sqrt(np.pi)))
    com_p=min(1.,2*min(py_p,max_p))
    return dict(PY=py,MAX=mx,COM=-com_p),dict(PY=py_p,MAX=max_p,COM=com_p),rho2


def _maxk_score(S,numerator,norm,T,v,penalty,screen=True):
    """Innovated mean top-k coordinates; screening follows legacy Xia baseline."""
    alpha=numerator/norm
    if screen:
        delta=np.log(np.log(T))*np.sqrt(np.log(len(alpha)))
        screening=np.abs(numerator)/np.sqrt(np.diag(S))*np.sqrt(T/v)>delta
        missed=alpha*(~screening)
        covariance=(v/T)*S+np.outer(missed,missed)
    else:
        screening=np.zeros(len(alpha),dtype=bool)
        covariance=S
    sd=np.sqrt(np.diag(covariance))
    correlation=covariance/sd[:,None]/sd[None,:]
    np.fill_diagonal(correlation,1.)
    cv,K,meta=glasso(correlation,penalty)
    Theta=K/sd[:,None]/sd[None,:]
    transformed=(Theta@numerator)/np.sqrt(np.diag(Theta))
    meta["screen_count"]=int(screening.sum())
    return transformed,meta,Theta


def adaptive_scores(table,orders,grid,N,T):
    R=len(table)
    columns=[list(orders).index(k) for k in grid]
    p=np.column_stack([stats.rankdata(-table[:,j],method="max")/R for j in columns])
    epsilon=1/(N+T)
    clipped=np.clip(p,epsilon,1-epsilon)
    terms=np.empty_like(clipped)
    left=clipped<=.5
    terms[left]=1/np.tan(np.pi*clipped[left])
    terms[~left]=-1/np.tan(np.pi*(1-clipped[~left]))
    return terms.mean(axis=1),p


def calibrate_tables(tables, orders, grid, N, T):
    """Symmetric six-method calibration of a complete arbitrary group table.

    `tables` contains `raw`, `glasso` top-order sums, `maxk` cumulative sums
    for orders 1..K, and one-dimensional evidence statistics `PY`, `MAX`,
    `COM` (larger evidence for each). Identity MUST be row zero. This pure
    calibration function also supports independently justified alternative
    group actions; it does not itself validate a supplied randomization law.
    """
    raw=np.asarray(tables["raw"],float)
    white=np.asarray(tables["glasso"],float)
    maxk=np.asarray(tables["maxk"],float)
    R=len(raw)
    if white.shape!=raw.shape or len(maxk)!=R or R<2:
        raise ValueError("Incompatible group tables")
    if any(not np.all(np.isfinite(x)) for x in (raw,white,maxk)):
        raise ValueError("Nonfinite group statistic")
    adascore,adaranks=adaptive_scores(raw,orders,grid,N,T)
    wadascore,wadaranks=adaptive_scores(white,orders,grid,N,T)
    mean=maxk.mean(axis=0);sd=maxk.std(axis=0,ddof=1)
    if np.any(sd<=0):raise ArithmeticError("Degenerate max-k orbit scale")
    maxk_z=(maxk-mean)/sd
    scalar={key:np.asarray(tables[key],float) for key in ("PY","MAX","COM")}
    scalar.update({"max-k":maxk_z.max(axis=1),"adaL":adascore,"WadaL":wadascore})
    py_rank=stats.rankdata(-scalar["PY"],method="max")/R
    max_rank=stats.rankdata(-scalar["MAX"],method="max")/R
    scalar["COM"]=-np.minimum(1.,2*np.minimum(py_rank,max_rank))
    for key,value in scalar.items():
        if value.shape!=(R,) or not np.all(np.isfinite(value)):
            raise ValueError("Invalid scalar table "+key)
    fullp={key:stats.rankdata(-value,method="max")/R for key,value in scalar.items()}
    extra={}
    for cutoff in (5,10):
        evidence=maxk_z[:,:min(cutoff,maxk_z.shape[1])].max(axis=1)
        extra[f"max-k_G_K{cutoff}"]=float(stats.rankdata(-evidence,method="max")[0]/R)
    return dict(pvalues={key+"_G":float(fullp[key][0]) for key in METHODS},
        scalar=scalar,full_pvalues=fullp,adaL_component_ranks=adaranks,
        WadaL_component_ranks=wadaranks,maxk_selected_k=int(np.argmax(maxk_z[0])+1),
        supplemental_pvalues=extra)


# Descriptive alias requested by the block-robustness authoring code.
evaluate_tables=calibrate_tables


def evaluate(Y,F,B=199,seed=20261117,penalty_scale=1.,maxk_K=30,
             signs=None,save_arrays=True,maxk_screen=True,progress=None):
    """Evaluate six methods on one shared Gaussian contrast-sign orbit.

    Probability keys are PY_G, MAX_G, COM_G, max-k_G, adaL_G, WadaL_G.
    Native PY/MAX/COM p-values are separately under `native_pvalues`.
    Number of random signs is B, so implemented resolution is 1/(B+1).
    """
    started=time.time()
    Y=np.asarray(Y,float);F=np.asarray(F,float)
    if F.ndim==1:F=F[:,None]
    T,N=Y.shape;p=F.shape[1];m=T-p;v=m-1
    if v<=4 or N<40 or not np.all(np.isfinite(Y)) or not np.all(np.isfinite(F)):
        raise ValueError("Require finite panel, N>=40, residual df>4")
    if penalty_scale<=0:raise ValueError("penalty_scale must be positive")
    if signs is None:
        rng=np.random.default_rng(seed)
        signs=(2*rng.integers(0,2,size=(B,m))-1).astype(np.int8)
    signs=np.asarray(signs,dtype=np.int8)
    if signs.shape!=(B,m) or not np.all(np.abs(signs)==1):
        raise ValueError("Signs must be B by (T-p) Rademacher draws")
    eta=np.vstack((np.ones((1,m),dtype=np.int8),signs))
    grid=candidate_grid(N)
    orders=np.array(sorted(set([1,N,*grid])),dtype=int)
    K=min(int(maxk_K),N)
    if K<1:raise ValueError("maxk_K must be positive")
    penalty=float(penalty_scale*np.sqrt(np.log(N)/T))
    native={};solver=[];mxsolver=[]
    rawtable=np.empty((B+1,len(orders)))
    whitetable=np.empty_like(rawtable)
    maxktable=np.empty((B+1,K))
    scalar={k:np.empty(B+1) for k in ("PY","MAX","COM")}
    with threadpool_limits(limits=1):
        Q,h,c,norm=contrast_basis(F)
        contrast_error=float(max(np.max(np.abs(Q.T@Q-np.eye(m))),
                                 np.max(np.abs(Q.T@h-c))))
        Z=Q.T@Y
        gram=Z.T@Z
        numerators=(eta*c)@Z
        variances=(np.diag(gram)[None,:]-numerators**2)/v
        if np.any(variances<=0):raise ArithmeticError("Nonpositive orbit variance")
        for b in range(B+1):
            numerator=numerators[b]
            S=(gram-np.outer(numerator,numerator))/v
            S=(S+S.T)/2
            raw=numerator/np.sqrt(np.diag(S))
            rawtable[b]=top_sums(raw,orders)
            native_stats,native_p,rho2=native_py_max(raw,S,v,T)
            for method in scalar:scalar[method][b]=native_stats[method]
            if b==0:
                native=native_p
                observed_S=S.copy();observed_raw=raw.copy()
            white,meta,precision,cv=glasso_score(S,numerator,penalty)
            whitetable[b]=top_sums(white,orders);solver.append(meta)
            innovated,mmeta,Theta=_maxk_score(S,numerator,norm,T,v,penalty,maxk_screen)
            maxktable[b]=top_sums(innovated,np.arange(1,K+1));mxsolver.append(mmeta)
            if b==0:
                observed_white=white.copy();observed_precision=precision.copy()
                observed_Theta_maxk=Theta.copy();observed_rho2=rho2
            if progress is not None and (b%100==0 or b==B):
                progress(dict(completed=b,total=B,seconds=time.time()-started))
        adascore,adaranks=adaptive_scores(rawtable,orders,grid,N,T)
        wadascore,wadaranks=adaptive_scores(whitetable,orders,grid,N,T)
        mxmean=maxktable.mean(axis=0)
        mxsd=maxktable.std(axis=0,ddof=1)
        if np.any(mxsd<=0):raise ArithmeticError("Degenerate max-k orbit scale")
        mxz=(maxktable-mxmean)/mxsd
        scalar["max-k"]=mxz.max(axis=1)
        scalar["adaL"]=adascore;scalar["WadaL"]=wadascore
        py_rank=stats.rankdata(-scalar["PY"],method="max")/(B+1)
        max_rank=stats.rankdata(-scalar["MAX"],method="max")/(B+1)
        scalar["COM"]=-np.minimum(1.,2*np.minimum(py_rank,max_rank))
        fullp={key:stats.rankdata(-value,method="max")/(B+1)
               for key,value in scalar.items()}
        supplemental={}
        for cutoff in (5,10):
            evidence=mxz[:,:min(cutoff,K)].max(axis=1)
            supplemental[f"max-k_G_K{cutoff}"]=float(
                stats.rankdata(-evidence,method="max")[0]/(B+1))
    answer={method+"_G":float(fullp[method][0]) for method in METHODS}
    regular=dict(T=T,N=N,p=p,v=v,m=m,B=B,seed=int(seed),
        penalty_scale=float(penalty_scale),penalty=penalty,maxk_K=K,
        maxk_screen=bool(maxk_screen),candidate_orders=grid.tolist(),orders=orders.tolist(),
        information=float(norm**2),contrast_error=contrast_error,version=VERSION,
        solver_calls=2*(B+1),seconds=float(time.time()-started),
        maximum_KKT=float(max(x["KKT"] for x in solver+mxsolver)),
        maximum_dual_gap=float(max(abs(x["dual_gap"]) for x in solver+mxsolver)),
        maximum_iterations=int(max(x["iterations"] for x in solver+mxsolver)),
        observed_glasso=solver[0],observed_maxk_glasso=mxsolver[0],
        observed_PY_rho2=observed_rho2,
        pvalue_resolution=1/(B+1),
        calibration="Gaussian factor-orthogonal contrast signs; full symmetric rank",
        COM_definition="Bonferroni minimum of symmetric PY/MAX ranks, then outer rank",
        scope="Gaussian common-covariance independent dates, conditional on F")
    result=dict(meta=regular,pvalues=answer,native_pvalues=native,
        supplemental_pvalues=supplemental,
        observed_statistics={key:float(value[0]) for key,value in scalar.items()},
        WadaL_candidate_pvalues=wadaranks[0].tolist(),
        adaL_candidate_pvalues=adaranks[0].tolist(),
        maxk_selected_k=int(np.argmax(mxz[0])+1),
        data_sha256=array_hash(Y),factor_sha256=array_hash(F),sign_sha256=array_hash(signs))
    if not save_arrays:return result
    arrays=dict(signs=signs,orders=orders,candidate_orders=grid,numerators=numerators,
        variances=variances,raw_statistics=rawtable,glasso_statistics=whitetable,
        maxk_statistics=maxktable,adaL_component_ranks=adaranks,
        WadaL_component_ranks=wadaranks,observed_S=observed_S,
        observed_raw=observed_raw,observed_white=observed_white,
        observed_precision=observed_precision,observed_Theta_maxk=observed_Theta_maxk,
        solver_KKT=np.array([x["KKT"] for x in solver]),
        solver_density=np.array([x["precision_density"] for x in solver]),
        maxk_solver_KKT=np.array([x["KKT"] for x in mxsolver]))
    for key in scalar:
        label=key.replace("-","_")
        arrays[label+"_scalar"]=scalar[key]
        arrays[label+"_G_pvalues"]=fullp[key]
    return result,arrays


def native_benchmarks(Y,F,B=999,seed=20261117,penalty_scale=1.,maxk_K=30):
    """Literature-style native calibrations, explicitly distinct from `_G`.

    adaL all-tail replicates the published empirical-style implementation;
    adaL mixed uses the archived simulation-style k5-tail/other-normal recipe.
    max-k uses frozen fitted precision and independent Gaussian multipliers.
    """
    with threadpool_limits(limits=1):
        a=fit(Y,F);T=a["T"];N=a["N"];v=a["v"]
        rng=np.random.default_rng(seed)
        grid=candidate_grid(N);rawobs=top_sums(a["raw"],grid)
        xi=rng.choice(np.array([-1.,1.]),size=(B,T))
        nums=(xi*a["h"])@a["residuals"]
        qx=linalg.qr(a["X"],mode="economic",check_finite=False)[0]
        removed=np.zeros((B,N))
        for j in range(qx.shape[1]):removed+=((xi*qx[:,j])@a["residuals"])**2
        variance=(np.sum(a["residuals"]**2,axis=0)[None,:]-removed)/v
        if np.any(variance<=0):raise ArithmeticError("Invalid native bootstrap variance")
        boot=top_sums(nums/np.sqrt(variance),grid)
        empirical=(1+np.sum(boot>=rawobs,axis=0))/(B+1)
        eps=1/(N+T)
        alltail=float(stats.cauchy.sf(np.mean(1/np.tan(np.pi*np.clip(empirical,eps,1-eps)))))
        mixed=empirical.copy()
        for j,k in enumerate(grid):
            if k!=5:mixed[j]=stats.norm.sf((rawobs[j]-boot[:,j].mean())/boot[:,j].std(ddof=1))
        meps=np.finfo(float).eps
        mixedp=float(stats.cauchy.sf(np.mean(1/np.tan(np.pi*np.clip(mixed,meps,1-meps)))))
        penalty=float(penalty_scale*np.sqrt(np.log(N)/T))
        innovated,meta,Theta=_maxk_score(a["S"],a["numerator"],
            np.sqrt(a["information"]),T,v,penalty,True)
        K=min(maxk_K,N);ks=np.arange(1,K+1)
        obs=top_sums(innovated,ks)*(T/a["information"])
        trans=a["residuals"]@Theta/np.sqrt(np.diag(Theta))[None,:]/np.sqrt(a["information"])
        gaussian=rng.standard_normal((B,T))@trans
        bs=top_sums(gaussian,ks)
        mean=bs.mean(axis=0);sd=bs.std(axis=0,ddof=0)
        obsstat=float(np.max((obs-mean)/sd))
        bstat=np.max((bs-mean)/sd,axis=1)
        maxkp=float((1+np.sum(bstat>=obsstat))/(B+1))
        _,native,_=native_py_max(a["raw"],a["S"],v,T)
    return dict(PY=native["PY"],MAX=native["MAX"],COM=native["COM"],
        max_k_native=maxkp,adaL_native_alltail=alltail,adaL_native_mixed=mixedp,
        maxk_K=K,maxk_solver=meta,B=B,
        calibration="Native analytic PY/MAX/COM; residual-wild adaL; Gaussian-multiplier max-k")


def evaluate_blocks(Y,F,J=8,penalty_scale=1.,maxk_K=30,save_arrays=True,progress=None):
    """Enumerate the exact sign quotient on J prespecified consecutive blocks.

    The nuisance model allows factor loadings to differ across the J blocks.
    Its rank is J*p, residual df is T-J*p-1, and the intercept is common.
    Validity requires independent, centrally symmetric error blocks conditional
    on F. Arbitrary serial dependence is permitted within a block, not across
    block boundaries. This is a different, explicitly labelled nuisance model
    and symmetry assumption from the main Gaussian contrast calibration.
    """
    from itertools import product
    started=time.time()
    Y=np.asarray(Y,float);F=np.asarray(F,float)
    if F.ndim==1:F=F[:,None]
    T,N=Y.shape;p=F.shape[1]
    if J<2 or J>12 or N<40 or T-J*p-1<=4:
        raise ValueError("Invalid exact block configuration")
    blocks=np.array_split(np.arange(T),J)
    A=np.zeros((T,J*p))
    labels=np.empty(T,dtype=int)
    for j,dates in enumerate(blocks):
        if len(dates)<=p:raise ValueError("Insufficient dates per local factor block")
        A[dates,j*p:(j+1)*p]=F[dates]
        labels[dates]=j
    if p:
        if np.linalg.matrix_rank(A)!=J*p:raise ValueError("Singular local factor nuisance")
        q=linalg.qr(A,mode="economic",check_finite=False)[0]
        U=Y-q@(q.T@Y)
        one=np.ones(T)-q@(q.T@np.ones(T))
    else:
        U=Y.copy();one=np.ones(T)
    norm=float(linalg.norm(one))
    if norm<1e-10:raise ValueError("Intercept belongs to block factor space")
    h=one/norm;v=T-J*p-1
    patterns=np.array([(1,*tail) for tail in product((1,-1),repeat=J-1)],dtype=np.int8)
    date_signs=patterns[:,labels]
    rows=len(patterns)
    numerators=(date_signs*h)@U
    gram=U.T@U
    grid=candidate_grid(N);orders=np.array(sorted(set([1,N,*grid])),dtype=int)
    K=min(maxk_K,N)
    penalty=float(penalty_scale*np.sqrt(np.log(N)/T))
    tables={key:np.empty(rows) for key in ("PY","MAX","COM")}
    tables.update(raw=np.empty((rows,len(orders))),glasso=np.empty((rows,len(orders))),
                  maxk=np.empty((rows,K)))
    diagnostics=[];mxdiagnostics=[]
    with threadpool_limits(limits=1):
        for b,num in enumerate(numerators):
            S=(gram-np.outer(num,num))/v
            S=(S+S.T)/2
            if np.any(np.diag(S)<=0):raise ArithmeticError("Invalid block residual variance")
            raw=num/np.sqrt(np.diag(S))
            tables["raw"][b]=top_sums(raw,orders)
            scalar,native,_=native_py_max(raw,S,v,T)
            for method in ("PY","MAX","COM"):tables[method][b]=scalar[method]
            white,meta,Khat,_=glasso_score(S,num,penalty)
            tables["glasso"][b]=top_sums(white,orders);diagnostics.append(meta)
            innovated,mmeta,Theta=_maxk_score(S,num,norm,T,v,penalty,True)
            tables["maxk"][b]=top_sums(innovated,np.arange(1,K+1));mxdiagnostics.append(mmeta)
            if b==0:
                observed_raw=raw.copy();observed_white=white.copy();observed_S=S.copy()
                observed_precision=Khat.copy();observed_native=native.copy()
            if progress is not None and (b%32==0 or b==rows-1):
                progress(dict(completed=b,total=rows-1,seconds=time.time()-started))
        calibrated=calibrate_tables(tables,orders,grid,N,T)
    summary=dict(meta=dict(version=VERSION+"-blocks",T=T,N=N,p=p,J=J,
        nuisance_rank=J*p,v=v,B=rows-1,orbit_size=rows,
        penalty_scale=float(penalty_scale),penalty=penalty,maxk_K=K,
        candidate_orders=grid.tolist(),orders=orders.tolist(),
        information=norm**2,block_lengths=[len(b) for b in blocks],
        seconds=time.time()-started,maximum_KKT=max(x["KKT"] for x in diagnostics+mxdiagnostics),
        maximum_dual_gap=max(abs(x["dual_gap"]) for x in diagnostics+mxdiagnostics),
        maximum_iterations=max(x["iterations"] for x in diagnostics+mxdiagnostics),
        observed_glasso=diagnostics[0],observed_maxk_glasso=mxdiagnostics[0],
        pvalue_resolution=1/rows,
        calibration="Exact block-sign quotient with block-local factor loadings",
        scope="Independent centrally symmetric blocks; common intercept; block-local factor loadings"),
        pvalues={key.replace("_G","_block"):value for key,value in calibrated["pvalues"].items()},
        supplemental_pvalues=calibrated["supplemental_pvalues"],
        native_pvalues=observed_native,
        observed_statistics={key:float(value[0]) for key,value in calibrated["scalar"].items()},
        adaL_candidate_pvalues=calibrated["adaL_component_ranks"][0].tolist(),
        WadaL_candidate_pvalues=calibrated["WadaL_component_ranks"][0].tolist(),
        maxk_selected_k=calibrated["maxk_selected_k"],data_sha256=array_hash(Y),
        factor_sha256=array_hash(F),sign_sha256=array_hash(patterns))
    if not save_arrays:return summary
    arrays=dict(patterns=patterns,block_labels=labels,orders=orders,candidate_orders=grid,
        numerators=numerators,raw_statistics=tables["raw"],glasso_statistics=tables["glasso"],
        maxk_statistics=tables["maxk"],observed_raw=observed_raw,observed_white=observed_white,
        observed_S=observed_S,observed_precision=observed_precision,
        adaL_component_ranks=calibrated["adaL_component_ranks"],
        WadaL_component_ranks=calibrated["WadaL_component_ranks"],
        solver_KKT=np.array([x["KKT"] for x in diagnostics]))
    for key,value in calibrated["scalar"].items():
        arrays[key.replace("-","_")+"_scalar"]=value
        arrays[key.replace("-","_")+"_block_pvalues"]=calibrated["full_pvalues"][key]
    return summary,arrays
