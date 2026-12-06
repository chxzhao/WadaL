"""Unified four-model DGP from the local AdaL paper, Section 2.1.

This file defines data and signal laws only.  It performs no hypothesis tests,
estimator fitting, power selection or automatic simulation on import.  Budgets
are deliberately supplied by the frozen experiment protocol, not chosen here.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy import linalg

VERSION = "adal-unified-four-model-design-v2.0"
MASTER_SEED = 20261120
ROLE_KEYS = {"reference": 101, "evaluation": 211, "debug": 307,
             "pilot": 401, "validation": 503}
LAWS = ("normal", "t5", "mixnorm", "chisq10")


def _readonly(*arrays):
    for array in arrays:
        array.setflags(write=False)
    return arrays


def _ar_matrix(N, rho):
    return rho ** np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])


def _inverse_ar_matrix(N, rho):
    """Exact inverse of the N-by-N AR correlation matrix, N >= 2."""
    diagonal = np.full(N, 1 + rho*rho)
    diagonal[0] = diagonal[-1] = 1.0
    result = np.diag(diagonal)
    off = np.full(N-1, -rho)
    result += np.diag(off, 1) + np.diag(off, -1)
    return result / (1-rho*rho)


@lru_cache(maxsize=12)
def _fixed_covariance(model, N):
    """Cache deterministic covariance, precision, diagonal and Cholesky only."""
    model, N = int(model), int(N)
    if model == 1:
        sigma = _ar_matrix(N, .7)
        precision = _inverse_ar_matrix(N, .7)
    elif model == 3:
        precision = _ar_matrix(N, .6)
        sigma = _inverse_ar_matrix(N, .6)
    else:
        raise ValueError("Only Models 1 and 3 have deterministic covariance")
    d = np.diag(sigma).copy()
    root = linalg.cholesky(sigma, lower=True, check_finite=False)
    return _readonly(sigma, precision, d, root)


@lru_cache(maxsize=6)
def _spatial_base(N):
    N = int(N)
    W = np.zeros((N, N), dtype=float)
    interior = np.arange(1, N-1)
    W[interior, interior-1] = .5
    W[interior, interior+1] = .5
    W[0, 1] = W[-1, -2] = 1.
    B = np.eye(N) - .5*W
    A = linalg.solve(B, np.eye(N), assume_a="gen", check_finite=False)
    spatial = A @ A.T
    spatial = (spatial+spatial.T)/2
    precision = B.T @ B
    precision = (precision+precision.T)/2
    return _readonly(spatial, precision)


def covariance(rng, N, model, *, return_parts=False):
    """Generate the paper's Sigma without changing its diagonal or spectrum.

    Model 2 selects random common-component indices.  Model 4 instead uses the
    first floor(N^.3) indices and adds its component to A A'.  In particular,
    Model 4 receives neither random D scaling nor correlation normalization.
    return_parts is an optional efficient interface; the public default retains
    the old design interface (Sigma, R, diagonal variances).
    """
    N = int(N)
    if isinstance(model, str):
        model = int(model[1:]) if model.startswith("M") else int(model)
    model = int(model)
    if N < 3 or model not in (1, 2, 3, 4):
        raise ValueError("Require N >= 3 and model in 1,2,3,4")
    s = int(np.floor(N**.3))
    if model in (1, 3):
        sigma, precision, d, root = _fixed_covariance(model, N)
    elif model == 2:
        d = rng.uniform(1., 2., N)
        b = np.zeros(N)
        selected = rng.choice(N, size=s, replace=False)
        b[selected] = rng.uniform(.7, .9, s)
        correlation = np.outer(b, b)
        np.fill_diagonal(correlation, 1.)
        sigma = np.sqrt(np.outer(d, d))*correlation
        # Sherman--Morrison gives the exact precision without a repeated solve.
        a = 1-b*b
        u = b/a
        inv_correlation = np.diag(1/a) - np.outer(u, u)/(1+np.sum(b*b/a))
        precision = inv_correlation/np.sqrt(np.outer(d, d))
        # The covariance has a small common-component block and independent
        # remaining coordinates. Sorted indices yield the same unique lower
        # Cholesky factor as the full matrix, also for non-Gaussian innovations.
        root = np.diag(np.sqrt(d))
        active = np.flatnonzero(b)
        root[np.ix_(active, active)] = linalg.cholesky(
            sigma[np.ix_(active, active)], lower=True, check_finite=False)
    else:
        spatial, base_precision = _spatial_base(N)
        b = np.zeros(N)
        b[:s] = rng.uniform(.7, .9, s)
        sigma = spatial + np.outer(b, b)
        sigma = (sigma+sigma.T)/2
        d = np.diag(sigma).copy()
        v = base_precision @ b
        precision = base_precision - np.outer(v, v)/(1+float(b@v))
        precision = (precision+precision.T)/2
        root = linalg.cholesky(sigma, lower=True, check_finite=False)
    R = sigma/np.sqrt(np.outer(d, d))
    if return_parts:
        return dict(Sigma=sigma, R=R, d=d, precision=precision, root=root)
    return sigma, R, d


def innovations(rng, T, N, law):
    """Independent standardized innovations, matching the R source's laws."""
    T, N = int(T), int(N)
    count = T*N
    if law == "normal":
        z = rng.standard_normal(count)
    elif law == "t5":
        z = rng.standard_t(5, count)/np.sqrt(5/3)
    elif law == "mixnorm":
        contaminated = rng.binomial(1, .1, count)
        ordinary = rng.standard_normal(count)
        inflated = 3*rng.standard_normal(count)
        z = ((1-contaminated)*ordinary+contaminated*inflated)/np.sqrt(1.8)
    elif law == "chisq10":
        z = (rng.chisquare(10, count)-10)/np.sqrt(20)
    else:
        raise ValueError(f"Unknown innovation law {law!r}")
    # R's matrix(z,T,N) fills one asset column at a time.
    return z.reshape((T, N), order="F")


def factors(rng, T):
    """Generate T+50 factor states and discard the first 50, as in AdaL."""
    T = int(T)
    if T < 1:
        raise ValueError("T must be positive")
    params = np.array([[.06, .85, .89, .11, .53],
                       [.19, .74, .62, .19, .19],
                       [.05, .76, .80, .15, .19]])
    length = T+50
    # The original R helper draws one whole innovation sequence per factor.
    z = rng.standard_normal((3, length)).T
    F = np.zeros((length, 3))
    variance = np.ones(3)
    for t in range(length-1):
        variance = params[:, 1]*variance+params[:, 2]+params[:, 3]*z[t]**2
        F[t+1] = params[:, 0]*F[t]+np.sqrt(variance)*z[t+1]+params[:, 4]
    return F[50:]


def signal_catalog(N, config=None):
    N = int(N)
    rows = [dict(id="null", family="null", m=0, energy_coefficient=0.,
                 energy_convention="zero")]
    is_power = config is None or bool(config.get("power_grid", False)) or config.get("role") == "power_main"
    if is_power:
        rows += [dict(id=f"fixed_m{m:03d}_c10", family="fixed_energy", m=m,
                      energy_coefficient=10., energy_convention="raw_alpha")
                 for m in range(1, N+1)]
    return rows


def generate(config, rep, role):
    """One base panel shared across all alpha shifts and competing methods.

    Python/NumPy seed streams are new and reproducible; no claim of bitwise R
    RNG reproduction is made. Source draw order is covariance, errors, factors,
    loadings, then the power-support permutation. Reference panels contain only
    alpha=0, while a power evaluation panel carries all m=1,...,N alternatives.
    """
    if role not in ROLE_KEYS:
        raise ValueError(f"Unknown dataset role {role!r}")
    T, N = int(config["T"]), int(config["N"])
    model = config["model"] if "model" in config else config["covariance"]
    key = [MASTER_SEED, int(config["index"]), ROLE_KEYS[role], int(rep)]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    c = covariance(rng, N, model, return_parts=True)
    eta = innovations(rng, T, N, config["law"])
    E = eta @ c["root"].T
    F = factors(rng, T)
    beta = rng.uniform(-1., 1., 3*N).reshape((3, N), order="F")
    catalog = signal_catalog(N, config)
    if role == "reference":
        catalog = catalog[:1]
    alphas = np.zeros((len(catalog), N))
    raw_energy = np.zeros(len(catalog))
    standardized_energy = np.zeros(len(catalog))
    mahalanobis_energy = np.zeros(len(catalog))
    if len(catalog)>1:
        permutation = rng.permutation(N)
        support = np.arange(1, N+1)
        magnitude = np.sqrt(10*np.log(N)/(T*support))
        alphas[1:, permutation] = np.tril(np.ones((N, N)))*magnitude[:, None]
        raw_energy[1:] = T*np.sum(alphas[1:]**2, axis=1)
        standardized_energy[1:] = 10*np.log(N)/support*np.cumsum(1/c["d"][permutation])
        # A cumulative quadratic-form identity avoids solving the same system
        # for every m, and does not impose equal Mahalanobis signal strength.
        P = c["precision"][np.ix_(permutation, permutation)]
        increments = np.diag(P)+2*np.tril(P, -1).sum(axis=1)
        mahalanobis_energy[1:] = 10*np.log(N)/support*np.cumsum(increments)
    bootstrap_seed = int(np.random.SeedSequence(key+[991]).generate_state(1, dtype=np.uint64)[0])
    return dict(F=F, E=E, alphas=alphas, beta=beta,
                Sigma=c["Sigma"], R=c["R"], d=c["d"], catalog=catalog,
                bootstrap_seed=bootstrap_seed, raw_energy=raw_energy,
                standardized_energy=standardized_energy,
                mahalanobis_energy=mahalanobis_energy)


def configurations(evaluation_replications=None, reference_replications=None, B=None):
    """All 96 source dimension/law/model settings; caller freezes budgets."""
    output = []
    for model in range(1, 5):
        for law in LAWS:
            for T in (100, 200):
                for N in (100, 200, 400):
                    cid = f"M{model}_{law}_N{N}_T{T}"
                    power = N==200 and T==100
                    c = dict(index=len(output), id=cid, model=model, covariance=f"M{model}",
                             law=law, N=N, T=T, role="power_main" if power else "size_only",
                             power_grid=power, signal_catalog_key=cid,
                             penalty_scale=1.5, maxk_K=30)
                    for name, value in [("evaluation_replications", evaluation_replications),
                                        ("reference_replications", reference_replications), ("B", B)]:
                        if value is not None:
                            c[name] = int(value)
                    output.append(c)
    return output
