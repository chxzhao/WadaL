"""Threshold-whitened MAX2 comparator."""
import numpy as np
from scipy import linalg,stats
def evaluate_max2(F,E,alphas):
    """Author-script thresholding, unconditional shift, renormalization and EV tail."""
    import baseengine as base
    fit=base.fit(E,F)
    T,N,v=fit['T'],fit['N'],fit['v']
    std=fit['residuals']/fit['sd'][None,:]
    centered=std-std.mean(axis=0)
    C=(centered.T@centered)/(T-1)
    C=(C+C.T)/2
    q=stats.norm.ppf(1-.1/(2*(N-1)))
    threshold=1.5*np.sqrt(q*q/v)
    H=C.copy();H[np.abs(H)<threshold]=0
    values=linalg.eigvalsh(H,check_finite=False)
    minimum=float(values[0])
    shift=abs(minimum)+.05
    corrected=H+shift*np.eye(N)
    sd=np.sqrt(np.diag(corrected))
    R=corrected/sd[:,None]/sd[None,:]
    R=(R+R.T)/2
    # Divide-and-conquer preserves orthogonality in the repeated eigenvalue
    # clusters created by hard thresholding.  The default EVR driver failed
    # the whitening identity on a fixed replay input; no tuning is involved.
    ev,U=linalg.eigh(R,check_finite=False,driver='evd')
    if ev[0]<=0:raise ArithmeticError('MAX2 author regularization not positive definite')
    invroot=(U*(1/np.sqrt(ev)))@U.T
    invroot=(invroot+invroot.T)/2
    error=float(np.max(np.abs(invroot@R@invroot-np.eye(N))))
    if error>1e-8:raise ArithmeticError(f'MAX2 root identity error {error}')
    alphas=np.atleast_2d(alphas)
    norm=np.sqrt(fit['information'])
    raw=(fit['numerator'][None,:]+norm*alphas)/fit['sd'][None,:]
    z=raw@invroot.T
    maximum=np.max(z*z,axis=1)
    evidence=(maximum-2*np.log(N)+np.log(np.log(N)))/(1+1/np.log(T*np.sqrt(N)))
    pvalues=-np.expm1(-np.exp(-evidence/2)/np.sqrt(np.pi))
    replay=np.array([[base.native_py_max(row,fit['S'],v,T)[0][m] for m in ['PY','MAX','COM']] for row in raw])
    diagnostics=np.array([threshold,minimum,shift,float(ev[0]),float(np.count_nonzero(np.triu(H,1))),
                          error,fit['information'],float(np.diag(C).mean())])
    if not np.all(np.isfinite(evidence)) or not np.all(np.isfinite(pvalues)):
        raise ArithmeticError('MAX2 nonfinite score/probability')
    return dict(scores=evidence,pvalues=pvalues,maximum=maximum,diagnostics=diagnostics,
                replay_scores=replay,root=invroot,correlation=R,raw=raw)
