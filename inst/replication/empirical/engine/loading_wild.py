import hashlib
import numpy as np
from scipy import linalg
def array_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def prepare(Y,F):
    Y,F=np.asarray(Y,float),np.asarray(F,float)
    if Y.ndim!=2 or F.ndim!=2 or len(Y)!=len(F) or not np.isfinite(Y).all() or not np.isfinite(F).all():
        raise ValueError('Finite response and factor matrices required')
    T,N=Y.shape;p=F.shape[1]
    if T%2 or T<=2*p+2:raise ValueError('The frozen design requires even, sufficiently large T')
    D=(np.arange(T)>=T//2).astype(float)
    xr=np.column_stack([np.ones(T),F,D])
    xu=np.column_stack([xr,D[:,None]*F])
    q,r=linalg.qr(xu,mode='economic',check_finite=False)
    if np.linalg.matrix_rank(r)!=2*p+2:raise ArithmeticError('Rank-deficient midpoint design')
    qr=q[:,:p+2]
    mean=qr@(qr.T@Y)
    er=Y-mean
    hu=np.sum(qr**2,axis=1)
    if np.any(hu>=1) or np.any(hu<0):raise ArithmeticError('Invalid restricted leverage')
    ehc2=er/np.sqrt(1-hu)[:,None]
    projections=q.T@Y
    residual=Y-q@projections
    rssu=np.sum(residual**2,axis=0)
    extra=np.sum(projections[-p:]**2,axis=0)
    if np.any(rssu<=0) or not np.isfinite(ehc2).all():raise ArithmeticError('Degenerate residual variance')
    observed=(extra/p)/(rssu/(T-2*p-2))
    return dict(T=T,N=N,p=p,q=q,xr=xr,xu=xu,restricted_mean=mean,restricted_residual=er,
                restricted_leverage=hu,HC2_residual=ehc2,observed_F=observed)


def bootstrap(Y,F,seed,B=999,chunk=128,keep_bank=False):
    info=prepare(Y,F);T,N,p=info['T'],info['N'],info['p'];q=info['q'];er=info['HC2_residual']
    rng=np.random.default_rng(int(seed));signs=rng.choice(np.array([-1.,1.]),size=(B,T))
    total=np.sum(er**2,axis=0)
    maxima=np.empty(B);marginal=np.ones(N,dtype=np.int64)
    complete=np.empty((B,N)) if keep_bank else None
    for start in range(0,B,chunk):
        stop=min(start+chunk,B);s=signs[start:stop]
        projections=np.stack([(s*q[:,j])@er for j in range(q.shape[1])])
        rssu=total[None,:]-np.sum(projections**2,axis=0)
        if np.any(rssu<=0):raise ArithmeticError('Nonpositive bootstrap unrestricted RSS')
        extra=np.sum(projections[-p:]**2,axis=0)
        values=(extra/p)/(rssu/(T-2*p-2))
        if not np.isfinite(values).all():raise ArithmeticError('Invalid bootstrap F statistic')
        maxima[start:stop]=np.max(values,axis=1)
        marginal+=np.sum(values>=info['observed_F'][None,:],axis=0,dtype=np.int64)
        if keep_bank:complete[start:stop]=values
    adjusted=1+np.sum(maxima[:,None]>=info['observed_F'][None,:],axis=0,dtype=np.int64)
    global_num=int(1+np.count_nonzero(maxima>=np.max(info['observed_F'])))
    if global_num!=int(np.min(adjusted)):raise ArithmeticError('Global and adjusted probabilities disagree')
    result=dict(observed_F=info['observed_F'],max_reference=maxima,marginal_numerator=marginal,
                max_adjusted_numerator=adjusted,global_numerator=global_num,
                marginal_p=marginal/(B+1),max_adjusted_p=adjusted/(B+1),global_p=global_num/(B+1),
                seed=int(seed),sign_sha256=array_sha(signs),B=B,
                HC2_residual_sha256=array_sha(er),restricted_leverage=info['restricted_leverage'])
    if keep_bank:result['full_F_bank']=complete
    return result


