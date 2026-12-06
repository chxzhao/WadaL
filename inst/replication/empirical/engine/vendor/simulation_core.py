"""Native six-method simulation core with the AdaL simulation combination.

The ordinary OLS residuals are invariant to deterministic intercept shifts.
One residual-wild bank is therefore reused across the supplied alternatives;
every bootstrap covariance and graphical-lasso whitening map is still refitted.
This module never calls the previous factor-contrast group/outer-rank engine.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import linalg, stats
from threadpoolctl import threadpool_limits
import baseengine
from glasso_components import solve_glasso, principal_score

VERSION = 'native-residual-wild-exact-adal-combination-v1'
METHODS = ('PY', 'MAX', 'COM', 'max-k', 'adaL', 'WadaL')


def _finite(x, name):
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ArithmeticError(f'Nonfinite {name}')
    return x


def adaptive_combine(observed, bank, orders):
    """The same source simulation rule for AdaL and WadaL.

    k=5: inclusive add-one empirical upper tail. Other candidate orders:
    normal upper tails standardized by the bootstrap mean and sample SD.
    Machine epsilon endpoint protection, equal-weight ordinary Cauchy.
    Observed is (alternatives,orders), bank is (B,orders), excluding observed.
    """
    observed = _finite(observed, 'observed ordered sums')
    bank = _finite(bank, 'bootstrap ordered sums')
    orders = np.asarray(orders, dtype=int)
    if observed.ndim == 1:
        observed = observed[None, :]
    if bank.ndim != 2 or observed.ndim != 2 or bank.shape[1] != len(orders) or observed.shape[1] != len(orders):
        raise ValueError('Adaptive observed/bank dimensions do not match orders')
    if len(bank) < 2 or np.sum(orders == 5) != 1:
        raise ValueError('Need B>=2 and exactly one k=5 candidate')
    mean = bank.mean(axis=0)
    sd = bank.std(axis=0, ddof=1)
    if np.any(sd <= 0):
        raise ArithmeticError('Degenerate bootstrap component standard deviation')
    p = stats.norm.sf((observed - mean) / sd)
    fixed = int(np.flatnonzero(orders == 5)[0])
    p[:, fixed] = (1 + np.sum(bank[:, fixed, None] >= observed[None, :, fixed], axis=0)) / (len(bank) + 1)
    eps = np.finfo(float).eps
    clipped = np.clip(p, eps, 1 - eps)
    # Use the literal source tan(pi(1/2-p)) expression for both methods.
    # Replacing it by cot(pi p) loses endpoint antisymmetry in floating point.
    # arctan2 supplies the algebraically identical, stable Cauchy upper tail.
    cauchy = np.mean(np.tan(np.pi * (0.5 - clipped)), axis=1)
    tail = np.arctan2(np.ones_like(cauchy), cauchy) / np.pi
    _finite(cauchy, 'Cauchy combination scores')
    return dict(scores=cauchy, pvalues=tail, component_pvalues=p,
                clipped_component_pvalues=clipped, bank_mean=mean,
                bank_sample_sd=sd)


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
    covariance, K, meta = solve_glasso(R, penalty)
    _merge_diagnostics(diagnostics, meta, role)
    raw = numerator / sd if np.ndim(numerator) == 1 else numerator / sd[:, None]
    white = principal_score(K, raw, components=meta['components'])
    return white, K, covariance, meta


def _screened_maxk(S, numerator, norm, T, v, penalty, residuals, gaussian_multipliers,
                   upper_bound, diagnostics):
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
    trans = residuals @ theta / denominator[None, :] / norm
    simulated = baseengine.top_sums(gaussian_multipliers @ trans, orders)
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
    """Compute all six native scores/probabilities for paired alternatives.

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
    Dict with scores and pvalues of shape (A,6), method order METHODS;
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
        observed_white, observed_K, observed_covariance, observed_meta = _whiten(
            a['S'], observed_numerators.T, penalty, diagnostics, 'WadaL_observed')
        white_observed = observed_white.T
        white_sums = baseengine.top_sums(white_observed, grid)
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
        raw_adaptive = adaptive_combine(raw_sums, raw_bank, grid)
        white_adaptive = adaptive_combine(white_sums, white_bank, grid)
        scores = np.empty((A, len(METHODS)))
        pvalues = np.empty_like(scores)
        rho2 = np.empty(A)
        for j in range(A):
            native_score, native_p, rho2[j] = baseengine.native_py_max(raw_observed[j], a['S'], v, T)
            for index, method in enumerate(METHODS[:3]):
                scores[j, index] = native_score[method]
                pvalues[j, index] = native_p[method]
        scores[:, 4], pvalues[:, 4] = raw_adaptive['scores'], raw_adaptive['pvalues']
        scores[:, 5], pvalues[:, 5] = white_adaptive['scores'], white_adaptive['pvalues']
        # This draw occurs after the Rademacher bank, matching native_benchmarks.
        gaussian_multipliers = rng.standard_normal((B, T))
        screen_counts = np.empty(A, dtype=int)
        supplemental_scores = {k: np.empty(A) for k in sorted({min(5, maxk_K, N), min(10, maxk_K, N), min(maxk_K, N)})}
        supplemental_pvalues = {k: np.empty(A) for k in supplemental_scores}
        for j in range(A):
            ms, mp, screen_counts[j] = _screened_maxk(a['S'], observed_numerators[j], norm,
                                                   T, v, penalty, a['residuals'], gaussian_multipliers,
                                                   maxk_K, diagnostics)
            for k in supplemental_scores:
                supplemental_scores[k][j], supplemental_pvalues[k][j] = ms[k], mp[k]
            scores[j, 3], pvalues[j, 3] = ms[min(maxk_K, N)], mp[min(maxk_K, N)]
        _finite(scores, 'method scores')
        _finite(pvalues, 'method probabilities')
        if np.any((pvalues < 0) | (pvalues > 1)):
            raise ArithmeticError('Method probability outside [0,1]')
        diagnostics['mean_precision_density'] = diagnostics.pop('sum_precision_density') / diagnostics['solve_calls']
        diagnostics['wall_seconds'] = time.perf_counter() - started
        result = dict(version=VERSION, methods=list(METHODS), scores=scores, pvalues=pvalues,
                      orders=grid, raw_component_pvalues=raw_adaptive['component_pvalues'],
                      white_component_pvalues=white_adaptive['component_pvalues'],
                      raw_observed_sums=raw_sums, white_observed_sums=white_sums,
                      raw_bank_mean=raw_adaptive['bank_mean'], raw_bank_sample_sd=raw_adaptive['bank_sample_sd'],
                      white_bank_mean=white_adaptive['bank_mean'], white_bank_sample_sd=white_adaptive['bank_sample_sd'],
                      maxk_supplemental_scores=supplemental_scores,
                      maxk_supplemental_pvalues=supplemental_pvalues,
                      maxk_screen_counts=screen_counts, diagnostics=diagnostics,
                      metadata=dict(T=T, N=N, p=a['p'], residual_df=v, B=int(B), seed=int(seed),
                                    penalty=penalty, penalty_scale=float(penalty_scale),
                                    information=a['information'], maxk_upper_bound=min(maxk_K, N),
                                    bootstrap_refits=int(B), ordinary_alpha_invariant_bank_reuse=True,
                                    same_adal_wadal_combination=True,
                                    fixed_endpoint=5, clipping='double machine epsilon',
                                    source_marginal_rule='k5 empirical inclusive add-one; other orders bootstrap-moment normal',
                                    calibration='native method-specific; no group outer-rank'))
        if save_debug:
            result['debug'] = dict(F=F, E=E, alphas=alphas, signs=signs, gaussian_multipliers=gaussian_multipliers,
                                   S=a['S'], residuals=a['residuals'], h=a['h'],
                                   observed_raw=raw_observed, observed_white=white_observed,
                                   observed_K=observed_K, observed_glasso_covariance=observed_covariance,
                                   raw_bank=raw_bank, white_bank=white_bank,
                                   bootstrap_numerators=numerators)
    return result
