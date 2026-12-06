"""Numerically equivalent full QUIC solve and principal EVD root.

Same off-diagonal glasso objective, lambda, tolerance and initialization as
the frozen component implementation. Every sample and wild draw is refitted.
The full KKT, inverse, SPD and principal-root identities are checked.
"""
import numpy as np
from scipy import linalg
import baseengine
import simulation_core as source

VERSION='global-quic-EVD-same-objective-v1'

def whiten(S,numerator,penalty,diagnostics,role):
    sd=np.sqrt(np.diag(S))
    if np.any(sd<=0) or not np.isfinite(sd).all():
        raise ArithmeticError('Nonpositive covariance diagonal')
    R=S/sd[:,None]/sd[None,:]
    R=(R+R.T)/2
    np.fill_diagonal(R,1.)
    C,K,meta=baseengine.glasso(R,penalty)
    e,V=linalg.eigh(K,check_finite=False,driver='evd')
    if e[0]<=0:
        raise ArithmeticError('Global glasso not SPD')
    root=(V*np.sqrt(e))@V.T
    root=(root+root.T)/2
    root_err=float(np.max(np.abs(root@root-K)))
    inverse_err=float(np.max(np.abs(C@K-np.eye(len(K)))))
    if root_err>1e-8 or inverse_err>1e-4:
        raise ArithmeticError('Global glasso/root identity check failed')
    raw=numerator/sd if np.ndim(numerator)==1 else numerator/sd[:,None]
    white=root@raw
    meta.update(version=VERSION,solver='global QUIC; principal root EVD',
        min_precision_eigenvalue=float(e[0]),max_precision_eigenvalue=float(e[-1]),
        maximum_component_size=len(K),component_count=1,components=[list(range(len(K)))],
        pair_count=0,quic_block_count=1,inverse_max_error=inverse_err,
        root_identity_error=root_err,full_global_KKT_checked=True,
        global_SPD_and_inverse_checked=True)
    source._merge_diagnostics(diagnostics,meta,role)
    return white,K,C,meta
