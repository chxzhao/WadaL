"""Original author-script MAX2, using exact threshold connected components.

Connected components only avoid decomposing an already block-diagonal matrix.
The threshold, global unconditional diagonal shift and normalization are unchanged.
"""
import numpy as np
from scipy import linalg,stats
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

VERSION='author-threshold-MAX2-exact-components-v1'

def evaluate_from_fit(fit,raw,save_debug=False):
    T,N,v=fit['T'],fit['N'],fit['v']
    raw=np.atleast_2d(np.asarray(raw,float))
    std=fit['residuals']/fit['sd'][None,:]
    centered=std-std.mean(axis=0)
    C=centered.T@centered/(T-1)
    C=(C+C.T)/2
    q=stats.norm.ppf(1-.1/(2*(N-1)))
    threshold=1.5*np.sqrt(q*q/v)
    H=C.copy();H[np.abs(H)<threshold]=0
    graph=H!=0;np.fill_diagonal(graph,False)
    n,labels=connected_components(csr_matrix(graph),directed=False,return_labels=True)
    parts=[np.flatnonzero(labels==j) for j in range(n)]
    minimum=min(float(H[x[0],x[0]]) if len(x)==1 else
                float(linalg.eigvalsh(H[np.ix_(x,x)],check_finite=False)[0]) for x in parts)
    shift=abs(minimum)+.05
    diagonal=np.diag(H)+shift;sd=np.sqrt(diagonal)
    maximum=np.zeros(len(raw));minimum_after=np.inf;identity_error=0.
    root=np.zeros_like(H) if save_debug else None
    for ids in parts:
        if len(ids)==1:
            i=ids[0];r=(H[i,i]+shift)/sd[i]/sd[i]
            weight=1/np.sqrt(r)
            maximum=np.maximum(maximum,(raw[:,i]*weight)**2)
            minimum_after=min(minimum_after,float(r))
            if save_debug:root[i,i]=weight
            continue
        R=H[np.ix_(ids,ids)]+shift*np.eye(len(ids))
        R=R/sd[ids,None]/sd[None,ids]
        R=(R+R.T)/2
        ev,U=linalg.eigh(R,check_finite=False,driver='evd')
        if ev[0]<=0:raise ArithmeticError('Nonpositive MAX2 correlation block')
        invroot=(U*(1/np.sqrt(ev)))@U.T
        invroot=(invroot+invroot.T)/2
        error=float(np.max(np.abs(invroot@R@invroot-np.eye(len(ids)))))
        identity_error=max(identity_error,error)
        if error>1e-8:raise ArithmeticError('MAX2 whitening identity failed')
        z=raw[:,ids]@invroot.T
        maximum=np.maximum(maximum,np.max(z*z,axis=1))
        minimum_after=min(minimum_after,float(ev[0]))
        if save_debug:root[np.ix_(ids,ids)]=invroot
    scores=(maximum-2*np.log(N)+np.log(np.log(N)))/(1+1/np.log(T*np.sqrt(N)))
    pvalues=-np.expm1(-np.exp(-scores/2)/np.sqrt(np.pi))
    result=dict(scores=scores,pvalues=pvalues,maximum=maximum,
                diagnostics=dict(threshold=float(threshold),minimum_before=minimum,
                                 diagonal_shift=shift,minimum_after=minimum_after,
                                 identity_max_error=identity_error,component_count=n,
                                 maximum_component_size=max(map(len,parts)),
                                 retained_pairs=int(np.count_nonzero(np.triu(H,1)))))
    if save_debug:result['root']=root
    return result
