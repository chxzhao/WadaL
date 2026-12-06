"""Native seven-method simulation core with the AdaL simulation combination.

The ordinary OLS residuals are invariant to deterministic intercept shifts.
One residual-wild bank is therefore reused across the supplied alternatives;
every bootstrap covariance and graphical-lasso whitening map is still refitted.
This module never calls the previous factor-contrast group/outer-rank engine.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import linalg, stats, sparse
from threadpoolctl import threadpool_limits
import baseengine
from glasso_components import solve_glasso, principal_score
from max2 import evaluate_from_fit as evaluate_max2

VERSION = 'unified-seven-native-refitted-wild-glasso-v2'
METHODS = ('PY', 'MAX', 'COM', 'MAX2', 'max-k', 'adaL', 'WadaL')


def _finite(x, name):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ArithmeticError(f'Nonfinite {name}')
    return x


def ordinary_cauchy(probabilities, epsilon):
    """Clipped ordinary Cauchy transform, retaining endpoint antisymmetry."""
    p = _finite(probabilities, 'component probabilities')
    epsilon = float(epsilon)
    if p.ndim < 1 or not p.shape[-1] or np.any((p < 0) | (p > 1)):
        raise ValueError('Need probabilities in [0,1] and nonempty final axis')
    if not np.isfinite(epsilon) or not 0 < epsilon < .5:
        raise ValueError('Clipping epsilon must be finite and in (0,1/2)')
    clipped = np.clip(p, epsilon, 1 - epsilon)
    score = np.mean(np.tan(np.pi * (.5 - clipped)), axis=-1)
    tail = np.arctan2(np.ones_like(score), score) / np.pi
    _finite(score, 'empirical Cauchy scores')
    _finite(tail, 'empirical Cauchy probabilities')
    return score, tail, clipped


def adaptive_combine_empirical(observed, bank, orders, N, T, epsilon=None):
    """Inclusive add-one upper tails and the ordinary equal-weight Cauchy rule.

    ``observed`` has shape (A,K), or (K,) for one alternative; ``bank``
    has shape (B,K) and excludes the original observation. Returned
    numerators are integers in {1,...,B+1}, including every exact tie.
    No bootstrap mean/SD enters the empirical component probability.
    """
    observed = _finite(observed, 'observed ordered sums')
    bank = _finite(bank, 'bootstrap ordered sums')
    if observed.ndim == 1:
        observed = observed[None, :]
    orders = np.asarray(orders)
    if (bank.ndim != 2 or observed.ndim != 2 or orders.ndim != 1
            or not len(orders) or bank.shape[1] != len(orders)
            or observed.shape[1] != len(orders) or len(bank) < 1):
        raise ValueError('Need observed(A,K), bank(B,K), orders(K), B>=1')
    if (not np.all(np.isfinite(orders)) or np.any(orders != np.floor(orders))
            or np.any(orders < 1) or len(np.unique(orders)) != len(orders)):
        raise ValueError('Orders must be distinct positive integers')
    if (not np.isfinite(N) or not np.isfinite(T) or int(N) != N
            or int(T) != T or N < 1 or T < 1 or np.any(orders > N)):
        raise ValueError('Need positive integer N,T and orders<=N')
    B = len(bank)
    if epsilon is None:
        epsilon = max(1.0 / (N + T), 1.0 / (B + 2))
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or not 0 < epsilon < .5:
        raise ValueError('Clipping epsilon must be finite and in (0,1/2)')
    # Loop only over the small candidate grid.  side='left' retains ties.
    numerators = np.empty(observed.shape, dtype=np.int64)
    for j in range(len(orders)):
        ordered_bank = np.sort(bank[:, j])
        numerators[:, j] = 1 + B - np.searchsorted(
            ordered_bank, observed[:, j], side='left')
    p = numerators / float(B + 1)
    # Preserve the frozen ordinary-tan floating-point expression.  Direct
    # cot(pi*p) loses antisymmetry close to the machine endpoints.
    score, tail, clipped = ordinary_cauchy(p, epsilon)
    return dict(scores=score, pvalues=tail, tail_numerators=numerators,
                component_pvalues=p, clipped_component_pvalues=clipped,
                epsilon=epsilon, B=B)


def _native_py_max_many(raw,S,v,T):
    """Vectorized exact PY/MAX/COM formulas, with covariance correction once."""
    N=raw.shape[1];sd=np.sqrt(np.diag(S));R=S/sd[:,None]/sd[None,:]
    off=R[np.triu_indices(N,1)]
    threshold=float(stats.norm.isf(.1/(2*(N-1)))**2)
    rho2=float(np.mean(off**2*(v*off**2>=threshold)))
    center=v/(v-2)
    denominator=center*np.sqrt(2*(v-1)/(v-4)*(1+(N-1)*rho2))
    py=(np.sum(raw**2,axis=1)-N*center)/np.sqrt(N)/denominator
    mx=(np.max(raw**2,axis=1)-2*np.log(N)+np.log(np.log(N)))/(1+1/np.log(T*np.sqrt(N)))
    p_py=stats.norm.sf(py)
    p_max=-np.expm1(-np.exp(-mx/2)/np.sqrt(np.pi))
    p_com=np.minimum(1.,2*np.minimum(p_py,p_max))
    return np.column_stack([py,mx,-p_com]),np.column_stack([p_py,p_max,p_com]),rho2


def pvalues_from_scores(scores, maxk_pvalues):
    """Lossless thin-checkpoint decoding for the fixed seven-method order.

    Only max-k's native conditional reference tail is not a fixed function of
    its scalar score; store that probability or its integer add-one numerator.
    """
    scores=np.asarray(scores,float)
    if scores.shape[-1]!=7:raise ValueError('Need seven-method final axis')
    p=np.empty_like(scores)
    p[...,0]=stats.norm.sf(scores[...,0])
    for j in (1,3):
        p[...,j]=-np.expm1(-np.exp(-scores[...,j]/2)/np.sqrt(np.pi))
    p[...,2]=-scores[...,2]
    p[...,4]=np.asarray(maxk_pvalues,float)
    for j in (5,6):p[...,j]=np.arctan2(np.ones_like(scores[...,j]),scores[...,j])/np.pi
    return p


def _merge_diagnostics(target, meta, role):
    target['solve_calls'] += 1
    target['role_counts'][role] = target['role_counts'].get(role, 0) + 1
    target['maximum_KKT'] = max(target['maximum_KKT'], float(meta['KKT']))
    target['maximum_inverse_error'] = max(target['maximum_inverse_error'], float(meta.get('inverse_max_error', 0)))
    target['maximum_iterations'] = max(target['maximum_iterations'], int(meta.get('iterations', 0)))
    target['maximum_component_size'] = max(target['maximum_component_size'], int(meta.get('maximum_component_size', 0)))
    target['minimum_precision_eigenvalue'] = min(target['minimum_precision_eigenvalue'], float(meta['min_precision_eigenvalue']))
    target['maximum_precision_eigenvalue'] = max(target['maximum_precision_eigenvalue'], float(meta['max_precision_eigenvalue']))
    target['sum_precision_density'] += float(meta['precision_density'])
    target['quic_blocks'] += int(meta.get('quic_block_count', 0))
    target['closed_form_pairs'] += int(meta.get('pair_count', 0))


def _whiten(S, numerator, penalty, diagnostics, role):
    sd = np.sqrt(np.diag(S))
    if np.any(sd <= 0) or not np.all(np.isfinite(sd)):
        raise ArithmeticError('Nonpositive covariance diagonal')
    R = S / sd[:, None] / sd[None, :]
    R = (R + R.T) / 2
    np.fill_diagonal(R, 1.)
    covariance, K, meta = solve_glasso(R, penalty, want_eigenvectors=True)
    _merge_diagnostics(diagnostics, meta, role)
    raw = numerator / sd if np.ndim(numerator) == 1 else numerator / sd[:, None]
    white = principal_score(K, raw, components=meta['components'], eigenpairs=meta['_eigenpairs'])
    return white, K, covariance, meta


def _screened_maxk(S, numerator, norm, T, v, penalty, residuals, gaussian_multipliers,
                   upper_bound, diagnostics, gaussian_residuals=None):
    """Glasso full-precision benchmark with alpha screening, as base native code.

    Both the observed precision and its conditional Gaussian reference are
    rebuilt for each alternative, because the screening input is alpha-dependent.
    """
    N = len(numerator)
    alpha = numerator / norm
    delta = np.log(np.log(T)) * np.sqrt(np.log(N))
    screen = np.abs(numerator) / np.sqrt(np.diag(S)) * np.sqrt(T / v) > delta
    missed = alpha * (~screen)
    covariance = (v / T) * S + np.outer(missed, missed)
    sd = np.sqrt(np.diag(covariance))
    R = covariance / sd[:, None] / sd[None, :]
    R = (R + R.T) / 2
    np.fill_diagonal(R, 1.)
    _, K, meta = solve_glasso(R, penalty)
    _merge_diagnostics(diagnostics, meta, 'maxk_observed')
    theta = K / sd[:, None] / sd[None, :]
    denominator = np.sqrt(np.diag(theta))
    innovated = (theta @ numerator) / denominator
    upper_bound = min(int(upper_bound), N)
    orders = np.arange(1, upper_bound + 1)
    observed = baseengine.top_sums(innovated, orders) * (T / (norm * norm))
    if gaussian_residuals is None:
        trans = residuals @ theta / denominator[None, :] / norm
        simulated_scores = gaussian_multipliers @ trans
    else:
        # Exact matrix associativity; retain every nonzero of the fitted map.
        # G@residuals is shared across alternatives, while theta is refitted.
        if np.count_nonzero(theta) < .15 * theta.size:
            simulated_scores = (sparse.csr_matrix(theta).T @ gaussian_residuals.T).T
        else:
            simulated_scores = gaussian_residuals @ theta
        simulated_scores = simulated_scores / denominator[None, :] / norm
    simulated = baseengine.top_sums(simulated_scores, orders)
    mean = simulated.mean(axis=0)
    sd_boot = simulated.std(axis=0, ddof=0)
    if np.any(sd_boot <= 0):
        raise ArithmeticError('Degenerate max-k Gaussian standard deviation')
    observed_z = (observed - mean) / sd_boot
    bootstrap_z = (simulated - mean) / sd_boot
    scores, pvalues = {}, {}
    for k in sorted({min(5, upper_bound), min(10, upper_bound), upper_bound}):
        score = float(np.max(observed_z[:k]))
        reference = np.max(bootstrap_z[:, :k], axis=1)
        scores[k] = score
        pvalues[k] = float((1 + np.sum(reference >= score)) / (len(reference) + 1))
    return scores, pvalues, int(screen.sum())


def evaluate(F, E, alphas, B=199, seed=20261117, penalty_scale=1.5,
             maxk_K=30, save_debug=False):
    """Compute all seven native scores/probabilities for paired alternatives.

    Parameters
    ----------
    F : (T,p) observed factors, excluding intercept.
    E : (T,N) generated zero-mean idiosyncratic errors. A true factor-loading
        contribution F beta may be omitted exactly: it cancels in all OLS
        intercept contrasts and residuals. The finite-factor design is retained.
    alphas : (A,N) deterministic intercept shifts (zero row included if desired).
    B : number of residual-wild draws and Gaussian max-k multiplier draws.

    Returns
    -------
    Dict with scores and pvalues of shape (A,7), method order METHODS;
    component arrays of shape (A,len(grid)), metadata and solver diagnostics.
    No draw or alternative is omitted on failure; all failures raise.
    """
    started = time.perf_counter()
    if int(B) != B or B < 2:
        raise ValueError('B must be integer >=2')
    F, E, alphas = _finite(F, 'F'), _finite(E, 'E'), _finite(alphas, 'alphas')
    if alphas.ndim == 1:
        alphas = alphas[None, :]
    if E.ndim != 2 or alphas.ndim != 2 or alphas.shape[1] != E.shape[1]:
        raise ValueError('Need E(T,N) and alphas(A,N)')
    with threadpool_limits(limits=1):
        a = baseengine.fit(E, F)
        T, N, v = a['T'], a['N'], a['v']
        if maxk_K < 1:
            raise ValueError('maxk_K must be positive')
        grid = baseengine.candidate_grid(N)
        penalty = float(penalty_scale * np.sqrt(np.log(N) / T))
        if penalty <= 0 or not np.isfinite(penalty):
            raise ValueError('Need finite positive graphical-lasso penalty')
        A = len(alphas)
        norm = np.sqrt(a['information'])
        observed_numerators = a['numerator'][None, :] + norm * alphas
        raw_observed = observed_numerators / a['sd'][None, :]
        raw_sums = baseengine.top_sums(raw_observed, grid)
        diagnostics = dict(solve_calls=0, role_counts={}, maximum_KKT=0.,
                           maximum_inverse_error=0., maximum_iterations=0,
                           maximum_component_size=0, minimum_precision_eigenvalue=float('inf'),
                           maximum_precision_eigenvalue=0., sum_precision_density=0.,
                           quic_blocks=0, closed_form_pairs=0, failed_draws=0,
                           full_global_KKT_checked=True)
        timing = {}
        t0 = time.perf_counter()
        observed_white, observed_K, observed_covariance, observed_meta = _whiten(
            a['S'], observed_numerators.T, penalty, diagnostics, 'WadaL_observed')
        white_observed = observed_white.T
        white_sums = baseengine.top_sums(white_observed, grid)
        timing['observed_whitening'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1., 1.]), size=(B, T))
        numerators = (signs * a['h']) @ a['residuals']
        qx = linalg.qr(a['X'], mode='economic', check_finite=False)[0]
        projections = np.array([(signs * qx[:, j]) @ a['residuals']
                                for j in range(qx.shape[1])])
        gram = a['residuals'].T @ a['residuals']
        raw_bank = np.empty((B, len(grid)))
        white_bank = np.empty_like(raw_bank)
        # Each covariance is exactly the covariance from an explicit refitted
        # null sample F beta_hat + diag(signs[b]) residuals.
        for b in range(B):
            S_b = (gram - projections[:, b].T @ projections[:, b]) / v
            S_b = (S_b + S_b.T) / 2
            sd_b = np.sqrt(np.diag(S_b))
            if np.any(sd_b <= 0) or not np.all(np.isfinite(sd_b)):
                raise ArithmeticError(f'Bootstrap covariance failure at draw {b}')
            raw_bank[b] = baseengine.top_sums(numerators[b] / sd_b, grid)
            white_b, _, _, _ = _whiten(S_b, numerators[b], penalty, diagnostics, 'WadaL_bootstrap')
            white_bank[b] = baseengine.top_sums(white_b, grid)
        timing['wild_bank'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        raw_adaptive = adaptive_combine_empirical(raw_sums, raw_bank, grid, N, T)
        white_adaptive = adaptive_combine_empirical(white_sums, white_bank, grid, N, T)
        scores = np.empty((A, len(METHODS)))
        pvalues = np.empty_like(scores)
        rho2 = np.empty(A)
        native_scores, native_pvalues, rho_squared = _native_py_max_many(raw_observed, a['S'], v, T)
        scores[:, :3], pvalues[:, :3] = native_scores, native_pvalues
        rho2[:] = rho_squared
        max2 = evaluate_max2(a, raw_observed, save_debug=save_debug)
        scores[:, 3], pvalues[:, 3] = max2['scores'], max2['pvalues']
        scores[:, 5], pvalues[:, 5] = raw_adaptive['scores'], raw_adaptive['pvalues']
        scores[:, 6], pvalues[:, 6] = white_adaptive['scores'], white_adaptive['pvalues']
        timing['native_and_adaptive_and_MAX2'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        # This draw occurs after the Rademacher bank, matching native_benchmarks.
        gaussian_multipliers = rng.standard_normal((B, T))
        gaussian_residuals = gaussian_multipliers @ a['residuals']
        screen_counts = np.empty(A, dtype=int)
        supplemental_scores = {k: np.empty(A) for k in sorted({min(5, maxk_K, N), min(10, maxk_K, N), min(maxk_K, N)})}
        supplemental_pvalues = {k: np.empty(A) for k in supplemental_scores}
        for j in range(A):
            ms, mp, screen_counts[j] = _screened_maxk(a['S'], observed_numerators[j], norm,
                                                   T, v, penalty, a['residuals'], gaussian_multipliers,
                                                   maxk_K, diagnostics, gaussian_residuals=gaussian_residuals)
            for k in supplemental_scores:
                supplemental_scores[k][j], supplemental_pvalues[k][j] = ms[k], mp[k]
            scores[j, 4], pvalues[j, 4] = ms[min(maxk_K, N)], mp[min(maxk_K, N)]
        timing['screened_maxk'] = time.perf_counter() - t0
        _finite(scores, 'method scores')
        _finite(pvalues, 'method probabilities')
        if np.any((pvalues < 0) | (pvalues > 1)):
            raise ArithmeticError('Method probability outside [0,1]')
        diagnostics['mean_precision_density'] = diagnostics.pop('sum_precision_density') / diagnostics['solve_calls']
        diagnostics['wall_seconds'] = time.perf_counter() - started
        diagnostics['MAX2'] = max2['diagnostics']
        diagnostics['timing_seconds'] = timing
        result = dict(version=VERSION, methods=list(METHODS), scores=scores, pvalues=pvalues,
                      orders=grid, raw_component_pvalues=raw_adaptive['component_pvalues'],
                      white_component_pvalues=white_adaptive['component_pvalues'],
                      raw_observed_sums=raw_sums, white_observed_sums=white_sums,
                      raw_bank_mean=raw_bank.mean(axis=0), raw_bank_sample_sd=raw_bank.std(axis=0, ddof=1),
                      white_bank_mean=white_bank.mean(axis=0), white_bank_sample_sd=white_bank.std(axis=0, ddof=1),
                      maxk_supplemental_scores=supplemental_scores,
                      maxk_supplemental_pvalues=supplemental_pvalues,
                      maxk_screen_counts=screen_counts, diagnostics=diagnostics,
                      metadata=dict(T=T, N=N, p=a['p'], residual_df=v, B=int(B), seed=int(seed),
                                    penalty=penalty, penalty_scale=float(penalty_scale),
                                    information=a['information'], maxk_upper_bound=min(maxk_K, N),
                                    bootstrap_refits=int(B), ordinary_alpha_invariant_bank_reuse=True,
                                    same_adal_wadal_combination=True,
                                    fixed_endpoint=5, clipping='max(1/(N+T),1/(B+2))',
                                    source_marginal_rule='every order: inclusive add-one empirical upper tail',
                                    calibration='native method-specific; no group outer-rank'))
        result['sensitivity_scores'] = np.column_stack([
            ordinary_cauchy(part['component_pvalues'], np.finfo(float).eps)[0]
            for part in (raw_adaptive, white_adaptive)])
        if save_debug:
            result['debug'] = dict(F=F, E=E, alphas=alphas, signs=signs, gaussian_multipliers=gaussian_multipliers,
                                   S=a['S'], residuals=a['residuals'], h=a['h'],
                                   observed_raw=raw_observed, observed_white=white_observed,
                                   observed_K=observed_K, observed_glasso_covariance=observed_covariance,
                                   raw_bank=raw_bank, white_bank=white_bank,
                                   bootstrap_numerators=numerators, MAX2_root=max2['root'])
    return result
