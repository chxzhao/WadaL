import baseengine
import hashlib
import numpy as np
from scipy import linalg
def array_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def statistics(residuals):
    """Return (draw,class,asset) Q12/ARCH6; intercepts removed by centering."""
    e=np.asarray(residuals,float)
    if e.ndim==2:e=e[None,:,:]
    if e.ndim!=3 or not np.isfinite(e).all():raise ValueError('Finite residual arrays required')
    draws,T,N=e.shape
    if T<=20:raise ValueError('Insufficient diagnostic observations')
    centered=e-e.mean(axis=1,keepdims=True)
    ss=np.sum(centered**2,axis=1)
    if np.any(ss<=0):raise ArithmeticError('Zero residual variance')
    q=np.zeros((draws,N))
    for lag in range(1,13):
        rho=np.sum(centered[:,lag:,:]*centered[:,:-lag,:],axis=1)/ss
        q+=rho**2/(T-lag)
    q*=T*(T+2)
    # Centering six lag columns and the response is exactly OLS with an intercept.
    square=e**2/np.mean(e**2,axis=1,keepdims=True)
    y=square[:,6:,:];yc=y-y.mean(axis=1,keepdims=True)
    x=np.stack([square[:,6-lag:T-lag,:] for lag in range(1,7)],axis=-1)
    x-=x.mean(axis=1,keepdims=True)
    gram=np.einsum('btnl,btnm->bnlm',x,x,optimize=True)
    rhs=np.einsum('btnl,btn->bnl',x,yc,optimize=True)
    try:coef=np.linalg.solve(gram,rhs[...,None])[...,0]
    except np.linalg.LinAlgError as error:raise ArithmeticError('Rank-deficient bootstrap ARCH design') from error
    explained=np.einsum('bnl,bnl->bn',rhs,coef)
    sst=np.sum(yc**2,axis=1)
    if np.any(sst<=0):raise ArithmeticError('Zero squared-residual variation')
    r2=explained/sst
    if not np.isfinite(r2).all() or np.min(r2)<-1e-9 or np.max(r2)>1+1e-9:
        raise ArithmeticError('Invalid bootstrap ARCH coefficient of determination')
    arch=(T-6)*np.clip(r2,0.,1.)
    return np.stack([q,arch],axis=1)


def prepare(Y,F):
    fit=baseengine.fit(Y,F)
    q=linalg.qr(fit['X'],mode='economic',check_finite=False)[0]
    leverage=np.sum(q**2,axis=1)
    if np.any(leverage>=1):raise ArithmeticError('Invalid static-design leverage')
    er=fit['residuals']/np.sqrt(1-leverage)[:,None]
    er-=er.mean(axis=0,keepdims=True)
    observed=statistics(fit['residuals'])[0]
    return dict(q=q,eHC2=er,mean=fit['X']@fit['coef'],observed=observed,
                leverage=leverage,T=len(Y),N=Y.shape[1],static_fit=fit)


def bootstrap(Y,F,seed,B=199,chunk=32,keep_bank=False):
    info=prepare(Y,F);T,N=info['T'],info['N'];q=info['q'];er=info['eHC2']
    indices=np.random.default_rng(int(seed)).integers(0,T,size=(B,T))
    maxima=np.empty((2,B));marginal=np.ones((2,N),dtype=np.int64)
    full=np.empty((B,2,N)) if keep_bank else None
    for start in range(0,B,chunk):
        stop=min(start+chunk,B);sample=er[indices[start:stop]]
        projection=np.einsum('tm,btn->bmn',q,sample,optimize=True)
        residuals=sample-np.einsum('tm,bmn->btn',q,projection,optimize=True)
        values=statistics(residuals)
        maxima[:,start:stop]=np.max(values,axis=2).T
        marginal+=np.sum(values>=info['observed'][None,:,:],axis=0,dtype=np.int64)
        if keep_bank:full[start:stop]=values
    adjusted=1+np.sum(maxima[:,:,None]>=info['observed'][:,None,:],axis=1,dtype=np.int64)
    global_num=1+np.sum(maxima>=np.max(info['observed'],axis=1)[:,None],axis=1,dtype=np.int64)
    if not np.array_equal(global_num,np.min(adjusted,axis=1)):raise ArithmeticError('Global/class-max count identity failed')
    if np.any(adjusted<marginal):raise ArithmeticError('Max reference smaller than marginal tail')
    result=dict(observed=info['observed'],max_reference=maxima,marginal_numerator=marginal,
                max_adjusted_numerator=adjusted,global_numerator=global_num,global_p=global_num/(B+1),
                max_adjusted_p=adjusted/(B+1),marginal_p=marginal/(B+1),seed=int(seed),B=B,
                resampled_indices_sha256=array_sha(indices),HC2_centered_residual_sha256=array_sha(er))
    if keep_bank:result['full_statistic_bank']=full
    return result


