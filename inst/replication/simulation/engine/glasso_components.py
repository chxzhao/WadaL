"""Exact connected-component decomposition of the off-diagonal graphical lasso.

For S with positive diagonal and lambda>0, connected components of
1{|S_ij|>lambda}, i!=j, are exactly the components of the glasso solution.
This is NOT a thresholded covariance estimator: thresholding identifies only
independent optimization blocks; the estimator solves the original global
log-determinant objective at its unchanged common penalty.

Reference: Mazumder and Hastie (2012), Exact covariance thresholding into
connected components for large-scale graphical lasso, JMLR 13, 781--794.
"""
from __future__ import annotations
import numpy as np
from scipy import linalg
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
import baseengine

VERSION='exact-glasso-connected-components-v1'


def _parts(graph):
    n,labels=connected_components(csr_matrix(graph),directed=False,return_labels=True)
    return [np.flatnonzero(labels==j) for j in range(n)]


def solve_glasso(R,penalty,tol=1e-8,max_iter=300,want_eigenvectors=False):
    """Return (covariance, precision, metadata) for the original glasso objective.

    Only off-diagonal precision entries are penalized; penalty is global and
    never rescaled for block size. R is symmetrized once, as in baseengine.
    """
    R=np.asarray(R,float)
    if R.ndim!=2 or R.shape[0]!=R.shape[1] or len(R)<1:
        raise ValueError('R must be a nonempty square matrix')
    R=np.ascontiguousarray((R+R.T)/2)
    if not np.all(np.isfinite(R)) or np.any(np.diag(R)<=0) or not np.isfinite(penalty) or penalty<=0:
        raise ValueError('Need finite R, positive diagonal and penalty')
    N=len(R);graph=np.abs(R)>penalty;np.fill_diagonal(graph,False)
    parts=_parts(graph);K=np.zeros_like(R);C=np.zeros_like(R)
    block_meta=[];eigenpairs={};inverse_error=0.;min_eigen=np.inf;max_eigen=0.;logdet=0.
    singles=np.array([x[0] for x in parts if len(x)==1],dtype=int)
    if len(singles):
        cv=np.diag(R)[singles];kv=1/cv
        C[singles,singles]=cv;K[singles,singles]=kv
        min_eigen=min(min_eigen,float(kv.min()));max_eigen=max(max_eigen,float(kv.max()));logdet+=float(np.log(kv).sum())
    pairs=np.array([x for x in parts if len(x)==2],dtype=int)
    if len(pairs):
        aa=R[pairs[:,0],pairs[:,0]];bb=R[pairs[:,1],pairs[:,1]];rr=R[pairs[:,0],pairs[:,1]]
        zz=np.sign(rr)*np.maximum(np.abs(rr)-penalty,0.);det=aa*bb-zz*zz
        if np.any(det<=0):raise ArithmeticError('Nonpositive pair glasso determinant')
        c2=np.zeros((len(pairs),2,2));k2=np.zeros_like(c2)
        c2[:,0,0]=aa;c2[:,1,1]=bb;c2[:,0,1]=c2[:,1,0]=zz
        k2[:,0,0]=bb/det;k2[:,1,1]=aa/det;k2[:,0,1]=k2[:,1,0]=-zz/det
        C[pairs[:,:,None],pairs[:,None,:]]=c2;K[pairs[:,:,None],pairs[:,None,:]]=k2
        delta=np.sqrt((aa-bb)**2+4*zz*zz);mine=2/(aa+bb+delta);maxe=(aa+bb+delta)/(2*det)
        min_eigen=min(min_eigen,float(mine.min()));max_eigen=max(max_eigen,float(maxe.max()));logdet-=float(np.log(det).sum())
        inverse_error=max(inverse_error,float(np.max(np.abs(c2@k2-np.eye(2)))))
    for ids in parts:
        if len(ids)<=2:continue
        S=R[np.ix_(ids,ids)];m=len(ids)
        c,k,bm=baseengine.glasso(S,penalty,tol=tol,max_iter=max_iter)
        if want_eigenvectors:
            eigen,vectors=linalg.eigh(k,check_finite=False,driver='evd')
            orth=float(np.max(np.abs(vectors.T@vectors-np.eye(m))))
            if orth>1e-10:raise ArithmeticError('Nonorthogonal glasso eigensystem')
            eigenpairs[tuple(ids)]=(eigen,vectors)
        else:
            eigen=linalg.eigvalsh(k,check_finite=False)
        mine,maxe=eigen[0],eigen[-1]
        if mine<=0:raise ArithmeticError('Nonpositive glasso block precision')
        ld=np.log(eigen).sum()
        inverse_error=max(inverse_error,float(np.max(np.abs(c@k-np.eye(m)))))
        min_eigen=min(min_eigen,float(mine));max_eigen=max(max_eigen,float(maxe));logdet+=float(ld)
        C[np.ix_(ids,ids)]=c;K[np.ix_(ids,ids)]=k
        block_meta.append(bm)
    # This covers every global matrix entry, including all cross-block KKT
    # inequalities. No cross-block sample correlations are put into C.
    off=~np.eye(N,dtype=bool);weights=np.full_like(R,penalty);np.fill_diagonal(weights,0.)
    grad=R-C;nz=np.abs(K)>1e-9;error=np.zeros_like(R)
    error[nz&off]=np.abs((grad+weights*np.sign(K))[nz&off])
    error[~nz&off]=np.maximum(np.abs(grad[~nz&off])-penalty,0.)
    error[np.diag_indices(N)]=np.abs(np.diag(grad));kkt=float(error.max())
    objective=float(np.sum(R*K)-logdet+penalty*np.abs(K[off]).sum())
    if not np.isfinite(objective) or kkt>1e-4 or inverse_error>1e-4:
        raise RuntimeError(f'Component glasso global check failed: KKT={kkt},inverse={inverse_error}')
    meta=dict(solver='QUIC/closed forms; exact component decomposition',version=VERSION,
              iterations=max([0]+[b['iterations'] for b in block_meta]),
              dual_gap=sum(abs(b.get('dual_gap',0.)) for b in block_meta),KKT=kkt,objective=objective,
              precision_density=float(np.mean(np.abs(K[off])>1e-9)) if N>1 else 0.,
              correlation_diagonal_error=float(np.max(np.abs(np.diag(C)-np.diag(R)))),
              component_count=len(parts),maximum_component_size=max(map(len,parts)),
              component_sizes=[len(x) for x in parts],components=[x.tolist() for x in parts],
              singleton_count=sum(len(x)==1 for x in parts),pair_count=sum(len(x)==2 for x in parts),
              quic_block_count=sum(len(x)>2 for x in parts),inverse_max_error=inverse_error,
              min_precision_eigenvalue=min_eigen,max_precision_eigenvalue=max_eigen,
              full_global_KKT_checked=True,global_SPD_and_inverse_checked=True)
    if want_eigenvectors:meta['_eigenpairs']=eigenpairs
    return C,K,meta


def _precision_parts(K,components=None):
    K=np.asarray(K,float)
    if K.ndim!=2 or K.shape[0]!=K.shape[1] or not np.all(np.isfinite(K)):
        raise ValueError('K must be a finite square precision matrix')
    if components is None:
        graph=(K!=0);np.fill_diagonal(graph,False);parts=_parts(graph)
    else:
        parts=[np.asarray(x,dtype=int) for x in components]
        flat=np.concatenate(parts)
        if len(flat)!=len(K) or not np.array_equal(np.sort(flat),np.arange(len(K))):
            raise ValueError('Components must partition the coordinates')
        labels=np.empty(len(K),int)
        for j,ids in enumerate(parts):labels[ids]=j
        if np.any(K[labels[:,None]!=labels[None,:]]!=0):
            raise ValueError('Nonzero precision entry across supplied components')
    return K,parts


def _root2(A):
    """Principal roots of a batch of SPD two-by-two matrices."""
    det=A[:,0,0]*A[:,1,1]-A[:,0,1]*A[:,1,0]
    if np.any(det<=0) or np.any(A[:,0,0]<=0):raise ArithmeticError('Nonpositive pair precision')
    d=np.sqrt(det);den=np.sqrt(A[:,0,0]+A[:,1,1]+2*d)
    out=A.copy();out[:,0,0]+=d;out[:,1,1]+=d
    return out/den[:,None,None]


def principal_root(K,components=None):
    """Exact principal symmetric root, with only numerical eigensolver error."""
    K,parts=_precision_parts(K,components);root=np.zeros_like(K)
    singles=np.array([x[0] for x in parts if len(x)==1],dtype=int)
    if len(singles):
        diag=K[singles,singles]
        if np.any(diag<=0):raise ArithmeticError('Nonpositive precision diagonal')
        root[singles,singles]=np.sqrt(diag)
    pairs=np.array([x for x in parts if len(x)==2],dtype=int)
    if len(pairs):root[pairs[:,:,None],pairs[:,None,:]]=_root2(K[pairs[:,:,None],pairs[:,None,:]])
    for ids in parts:
        if len(ids)<=2:continue
        A=K[np.ix_(ids,ids)];e,V=linalg.eigh(A,check_finite=False,driver='evd')
        if e[0]<=0:raise ArithmeticError('Nonpositive precision block')
        root[np.ix_(ids,ids)]=(V*np.sqrt(e))@V.T
    return root


def principal_score(K,raw,components=None,eigenpairs=None):
    """Compute K^(1/2) raw; columns may contain multiple alpha alternatives."""
    K,parts=_precision_parts(K,components);raw=np.asarray(raw,float)
    if raw.ndim not in (1,2) or raw.shape[0]!=len(K):
        raise ValueError('raw must have its coordinate dimension on axis zero')
    score=np.empty_like(raw)
    singles=np.array([x[0] for x in parts if len(x)==1],dtype=int)
    if len(singles):
        diag=K[singles,singles]
        if np.any(diag<=0):raise ArithmeticError('Nonpositive precision diagonal')
        scale=np.sqrt(diag);score[singles]=scale*raw[singles] if raw.ndim==1 else scale[:,None]*raw[singles]
    pairs=np.array([x for x in parts if len(x)==2],dtype=int)
    if len(pairs):
        r2=_root2(K[pairs[:,:,None],pairs[:,None,:]])
        score[pairs]=np.einsum('bij,bj->bi',r2,raw[pairs]) if raw.ndim==1 else r2@raw[pairs]
    for ids in parts:
        if len(ids)<=2:continue
        A=K[np.ix_(ids,ids)]
        cached=None if eigenpairs is None else eigenpairs.get(tuple(ids))
        e,V=linalg.eigh(A,check_finite=False,driver='evd') if cached is None else cached
        if e[0]<=0:raise ArithmeticError('Nonpositive precision block')
        score[ids]=V@(np.sqrt(e)[:,None]*(V.T@raw[ids])) if raw.ndim==2 else V@(np.sqrt(e)*(V.T@raw[ids]))
    return score
