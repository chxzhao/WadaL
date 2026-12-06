"""OLS, ordered-sum and QUIC routines used by the simulation."""
from __future__ import annotations
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import platform
import tempfile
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
    """Exactly sum requested largest squares; partition discards unused tail."""
    squares = np.asarray(scores, float)**2
    orders = np.asarray(orders, dtype=int)
    maximum = int(orders.max())
    if maximum < squares.shape[-1]:
        squares = np.partition(squares, squares.shape[-1]-maximum, axis=-1)[..., -maximum:]
    return np.cumsum(np.sort(squares, axis=-1)[..., ::-1], axis=-1)[..., orders-1]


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


def _load_quic():
    global _QUIC
    if _QUIC is not None:
        return _QUIC
    folder=Path(__file__).resolve().parent/"engine_quic"
    system=platform.system()
    source=(folder/'QUIC.C').read_bytes()+(folder/'QUIC.h').read_bytes()
    library_key=hashlib.sha256(source+system.encode()+platform.machine().encode()+b":abi1").hexdigest()[:16]
    cache=Path(os.environ.get("WADAL_QUIC_CACHE",Path.home()/".cache"/"wadal"/"quic"))
    cache.mkdir(parents=True,exist_ok=True)
    library=cache/("libquic-"+library_key+(".dylib" if system=="Darwin" else ".so"))
    if not library.exists():
        compiler=shutil.which(os.environ.get("CXX","c++"))
        if compiler is None:
            raise RuntimeError("QUIC needs a C++ compiler and LP64 LAPACK/BLAS")
        flags=(["-arch",platform.machine(),"-dynamiclib","-framework","Accelerate"] if system=="Darwin"
               else ["-shared","-fPIC","-llapack","-lblas"])
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            built=Path(tmp)/library.name
            command=[compiler,"-O3",str(folder/"QUIC.C"),"-o",str(built)]+flags
            subprocess.run(command,check=True)
            os.replace(built,library)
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


