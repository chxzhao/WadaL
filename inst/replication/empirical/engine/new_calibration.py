"""Fitted-null generation and paired known-alpha diagnostics.

No calibration or power scenario is selected from market probabilities.
The source factor design, slopes and Sigma0 are fixed before generating
independent datasets.  All alternatives share the null dataset's completely
refitted residual-wild banks: an intercept shift leaves unrestricted residuals,
OLS slopes, marginal scales, glasso and the null bootstrap unchanged.

Public interfaces:
    build_design(F, Y) -> a dictionary with NumPy nuisance arrays and metadata
    generate_dataset(design, law, seed) -> (Y, F, serializable_generation_meta)
    power_from_bank(design, result, arrays, power_seed, delta_grid=(2,4,6))
        -> 15 serializable alternative records by default

Each direction q lives in marginally standardized alpha coordinates.  With
d = diag(Sigma0)**(1/2) q, alpha is normalized so that
    information * alpha.T @ inv(Sigma0) @ alpha = delta**2.
The same raw alpha is used for both raw/white statistics and both M/E tails.
The independent reference-bank final size matching belongs to the analysis
layer, not to any market p-value or this module.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import math
import numpy as np
from scipy import linalg, stats
from threadpoolctl import threadpool_limits

VERSION = 'fitted-null-and-known-alpha-v1'
VARIANTS = ('adaL_M', 'WadaL_M', 'adaL_E', 'WadaL_E')
DEFAULT_SPARSITIES = (1, 5, 20)


def array_hash(value):
    """Hash the actual contiguous numeric array bytes, as in the frozen engine."""
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _finite_matrix(value, name):
    answer = np.asarray(value, dtype=float)
    if answer.ndim != 2 or not np.isfinite(answer).all():
        raise ValueError(f'{name} must be a finite matrix')
    return answer


def _canonical_sign(vector):
    answer = np.asarray(vector, dtype=float).copy()
    norm = float(np.linalg.norm(answer))
    if not np.isfinite(norm) or norm <= 0:
        raise ArithmeticError('Degenerate population eigenvector')
    answer /= norm
    pivot = int(np.argmax(np.abs(answer)))
    if answer[pivot] < 0:
        answer *= -1
    return answer, pivot


def candidate_grid(N):
    if int(N) != N or N < 40:
        raise ValueError('The retained candidate grid requires integer N>=40')
    last = int(np.floor(np.log2(N / 20.0)))
    return np.array(sorted({5, *(int(np.ceil(N / 2**j))
                                  for j in range(1, last + 1))}), dtype=int)


def build_design(F, Y):
    """Fit one source window; no source intercept enters the generated null.

    F and Y are dates-by-factors and dates-by-assets, respectively.  Save the
    returned ``metadata`` in JSON; the other entries are worker-cache arrays.
    Population eigendirections refer to the fitted Sigma0, not market truth.
    """
    F = _finite_matrix(F, 'F').copy()
    Y = _finite_matrix(Y, 'Y')
    T, N = Y.shape
    if len(F) != T:
        raise ValueError('F and Y must have the same dates')
    p = F.shape[1]
    v = T - p - 1
    if v <= 4:
        raise ValueError('Need residual degrees of freedom greater than four')
    candidate_grid(N)
    X = np.column_stack((np.ones(T), F))
    with threadpool_limits(limits=1):
        coef, _, rank, _ = linalg.lstsq(X, Y, check_finite=False)
        if rank != X.shape[1]:
            raise ArithmeticError('Singular source intercept/factor design')
        residuals = Y - X @ coef
        S = residuals.T @ residuals / v
        S = (S + S.T) / 2
        variances = np.diag(S).copy()
        if not np.isfinite(variances).all() or np.any(variances <= 0):
            raise ArithmeticError('Nonpositive source residual variance')
        Sigma0 = .9 * S + .1 * np.diag(variances)
        Sigma0 = (Sigma0 + Sigma0.T) / 2
        eigenvalues, eigenvectors = linalg.eigh(
            Sigma0, check_finite=False, driver='evd')
        if eigenvalues[0] <= 0:
            raise ArithmeticError('Nonpositive fitted population covariance')
        root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
        root = (root + root.T) / 2
        precision = (eigenvectors / eigenvalues) @ eigenvectors.T
        precision = (precision + precision.T) / 2
        sd0 = np.sqrt(np.diag(Sigma0))
        R0 = Sigma0 / sd0[:, None] / sd0[None, :]
        R0 = (R0 + R0.T) / 2
        np.fill_diagonal(R0, 1.)
        re, rv = linalg.eigh(R0, check_finite=False, driver='evd')
        if re[0] <= 0:
            raise ArithmeticError('Nonpositive fitted population correlation')
        R0_precision = (rv / re) @ rv.T
        R0_precision = (R0_precision + R0_precision.T) / 2
        pc1, pc1_pivot = _canonical_sign(rv[:, -1])
        contrast, contrast_pivot = _canonical_sign(rv[:, 0])
        if p:
            qf = linalg.qr(F, mode='economic', check_finite=False)[0]
            one = np.ones(T) - qf @ (qf.T @ np.ones(T))
        else:
            one = np.ones(T)
        information = float(one @ one)
        if information <= 0 or not np.isfinite(information):
            raise ArithmeticError('Nonpositive source intercept information')
        beta = np.ascontiguousarray(coef[1:, :])
        mean = F @ beta
    root_error = float(np.max(np.abs(root @ root.T - Sigma0)))
    inverse_error = float(np.max(np.abs(precision @ Sigma0 - np.eye(N))))
    if root_error > 1e-10 * max(1., float(np.max(np.abs(Sigma0)))):
        raise ArithmeticError('Fitted covariance-root identity failed')
    if inverse_error > 1e-8:
        raise ArithmeticError('Fitted population inverse identity failed')
    hashes = {name: array_hash(value) for name, value in dict(
        F=F, source_Y=Y, beta=beta, source_alpha=coef[0], S=S,
        Sigma0=Sigma0, Sigma0_root=root, D0=np.diag(Sigma0), R0=R0,
        R0_PC1=pc1, R0_min_eigencontrast=contrast, null_factor_mean=mean
    ).items()}
    metadata = dict(
        version=VERSION, T=T, N=N, p=p, residual_df=v,
        information=information,
        covariance='Sigma0=0.9*S_source+0.1*diag(S_source); divisor v=T-p-1',
        generated_mean='F @ source_coef[1:]; source intercept excluded',
        true_alpha='zero', innovations_not_sample_recentered=True,
        Sigma0_min_eigenvalue=float(eigenvalues[0]),
        Sigma0_root_error=root_error, Sigma0_inverse_error=inverse_error,
        R0_eigenvalue_min=float(re[0]), R0_eigenvalue_max=float(re[-1]),
        R0_min_gap=float(re[1] - re[0]), R0_max_gap=float(re[-1] - re[-2]),
        eigenvector_sign_rule='unit L2; first largest-absolute coordinate positive',
        PC1_sign_pivot=pc1_pivot, contrast_sign_pivot=contrast_pivot,
        array_sha256=hashes,
        interpretation='Fitted fixed-design stress; not market truth or verification of all theory conditions')
    return dict(
        F=F, beta=beta, null_mean=mean, S=S, Sigma0=Sigma0,
        Sigma0_root=root, Sigma0_precision=precision, sd0=sd0,
        R0=R0, R0_precision=R0_precision, R0_eigenvalues=re,
        R0_PC1=pc1, R0_min_eigencontrast=contrast,
        information=information, T=T, N=N, p=p, residual_df=v,
        metadata=metadata)


def canonical_law(law):
    name = str(law).strip().lower()
    if name in ('gaussian', 'normal'):
        return 'gaussian'
    if name in ('t5', 'student_t5'):
        return 't5'
    if name in ('chisq10', 'chi2_10', 'centered_chisq10'):
        return 'chisq10'
    raise ValueError(f'Unsupported prescribed innovation law: {law!r}')


def generate_dataset(design, law, seed):
    """Generate Y=F beta+Z Sigma0_root.T with true alpha zero.

    Seeds are supplied by the parent's frozen protocol; no data, bootstrap or
    power seed is inferred here.  Z is standardized in population, never by
    its realized sample moments.
    """
    law = canonical_law(law)
    seed = int(seed)
    if seed < 0:
        raise ValueError('Need nonnegative data seed')
    rng = np.random.default_rng(seed)
    shape = (int(design['T']), int(design['N']))
    if law == 'gaussian':
        Z = rng.standard_normal(shape)
    elif law == 't5':
        Z = rng.standard_t(5, size=shape) / np.sqrt(5 / 3)
    else:
        Z = (rng.chisquare(10, size=shape) - 10.) / np.sqrt(20.)
    error = Z @ design['Sigma0_root'].T
    Y = design['null_mean'] + error
    if not np.isfinite(Y).all():
        raise ArithmeticError('Nonfinite generated fitted-null data')
    meta = dict(
        version=VERSION, law=law, data_seed=seed,
        true_alpha_zero=True, source_intercept_excluded=True,
        dates_and_pre_covariance_coordinates_independent=True,
        population_standardization=True, sample_recentered=False,
        Y_sha256=array_hash(Y), F_sha256=array_hash(design['F']),
        innovations_sha256=array_hash(Z), errors_sha256=array_hash(error),
        Sigma0_sha256=design['metadata']['array_sha256']['Sigma0'],
        maximum_absolute_innovation=float(np.max(np.abs(Z))),
        maximum_absolute_error=float(np.max(np.abs(error))),
        realized_error_mean_maxabs=float(np.max(np.abs(error.mean(axis=0)))))
    return Y, design['F'], meta


def build_alternatives(design, power_seed, delta_grid=(2, 4, 6)):
    """Reconstruct raw alpha vectors; internal arrays need not be saved in JSON.

    Sparse supports and signs are nested within a replication.  Eigenspace
    directions are fixed across replications from the source fitted R0.
    """
    power_seed = int(power_seed)
    if power_seed < 0:
        raise ValueError('Need nonnegative power seed')
    deltas = tuple(float(value) for value in delta_grid)
    if not deltas or any(not np.isfinite(d) or d <= 0 for d in deltas):
        raise ValueError('delta_grid contains positive finite strengths only')
    if len(set(deltas)) != len(deltas):
        raise ValueError('Do not duplicate a power strength')
    N = int(design['N'])
    rng = np.random.default_rng(power_seed)
    permutation = rng.permutation(N)
    signs = rng.choice(np.array([-1., 1.]), size=N)
    directions = []
    for m in DEFAULT_SPARSITIES:
        if m > N:
            raise ValueError('Prescribed sparse support exceeds N')
        q = np.zeros(N)
        support = permutation[:m]
        q[support] = signs[:m]
        directions.append(dict(
            name=f'sparse_m{m}', m=m, q=q,
            support_indices=support.tolist(), support_signs=signs[:m].astype(int).tolist(),
            source_eigenvalue=None, eigenvector_sign_pivot=None))
    directions.extend([
        dict(name='R0_PC1', m=None, q=design['R0_PC1'],
             support_indices=None, support_signs=None,
             source_eigenvalue=float(design['R0_eigenvalues'][-1]),
             eigenvector_sign_pivot=int(design['metadata']['PC1_sign_pivot'])),
        dict(name='R0_min_eigencontrast', m=None, q=design['R0_min_eigencontrast'],
             support_indices=None, support_signs=None,
             source_eigenvalue=float(design['R0_eigenvalues'][0]),
             eigenvector_sign_pivot=int(design['metadata']['contrast_sign_pivot']))])
    output = []
    for item in directions:
        q = np.asarray(item['q'], float)
        raw_direction = design['sd0'] * q
        metric = float(raw_direction @ design['Sigma0_precision'] @ raw_direction)
        if not np.isfinite(metric) or metric <= 0:
            raise ArithmeticError('Nonpositive population direction information')
        for delta in deltas:
            alpha = delta * raw_direction / np.sqrt(design['information'] * metric)
            energy = float(design['information'] *
                           (alpha @ design['Sigma0_precision'] @ alpha))
            if not np.isclose(energy, delta**2, rtol=1e-11, atol=1e-11):
                raise ArithmeticError('Known-alpha information normalization failed')
            output.append(dict(
                direction=item['name'], m=item['m'], delta=delta,
                power_seed=power_seed, q_sha256=array_hash(q),
                alpha_sha256=array_hash(alpha),
                raw_direction_sha256=array_hash(raw_direction),
                permutation_sha256=array_hash(permutation), signs_sha256=array_hash(signs),
                sparse_support_indices=item['support_indices'],
                sparse_support_signs=item['support_signs'],
                source_eigenvalue=item['source_eigenvalue'],
                eigenvector_sign_pivot=item['eigenvector_sign_pivot'],
                true_nonzero_alpha_count=int(np.count_nonzero(alpha)),
                information=float(design['information']),
                mahalanobis_information_energy=energy,
                normalization='information*alpha.T@inv(Sigma0)@alpha=delta^2; d=sd0*q',
                standardized_direction='q in population marginally-standardized alpha coordinates',
                _alpha=alpha))
    return output


def _top_sums(scores, orders):
    return np.cumsum(np.sort(np.asarray(scores, float)**2, axis=-1)[..., ::-1],
                     axis=-1)[..., orders - 1]


def _combine_components(probabilities, N, T):
    p = np.asarray(probabilities, float)
    q = np.clip(p, 1 / (N + T), 1 - 1 / (N + T))
    score = np.mean(1 / np.tan(np.pi * q), axis=-1)
    tail = np.arctan2(np.ones_like(score), score) / np.pi
    return tail, score, q


def probabilities_from_bank(observed, bank, orders, N, T):
    """Return vectorized M/E probabilities with the frozen mixed conventions."""
    observed = np.asarray(observed, float)
    if observed.ndim == 1:
        observed = observed[None, :]
    bank = np.asarray(bank, float)
    orders = np.asarray(orders, int)
    if observed.ndim != 2 or bank.ndim != 2 or bank.shape[1] != len(orders) or observed.shape[1] != len(orders):
        raise ValueError('Observed/bank/grid dimensions disagree')
    if len(bank) < 2 or np.sum(orders == 5) != 1:
        raise ValueError('Need B>=2 and one fixed k5 component')
    if not np.isfinite(bank).all() or not np.isfinite(observed).all():
        raise ArithmeticError('Nonfinite ordered sums')
    mean = bank.mean(axis=0)
    sd = bank.std(axis=0, ddof=1)
    # All production arrays reaching this helper already passed the same guard.
    # An exceptional policy must be explicit at the wrapper/protocol level.
    if not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ArithmeticError('Degenerate retained bootstrap component scale')
    empirical = (1 + np.sum(bank[:, None, :] >= observed[None, :, :], axis=0)) / (len(bank) + 1)
    mixed = stats.norm.sf((observed - mean) / sd)
    index = int(np.flatnonzero(orders == 5)[0])
    mixed[:, index] = empirical[:, index]
    mp, mc, mq = _combine_components(mixed, N, T)
    ep, ec, eq = _combine_components(empirical, N, T)
    return dict(M_p=mp, M_C=mc, M_component=mixed, M_clipped=mq,
                E_p=ep, E_C=ec, E_component=empirical, E_clipped=eq,
                bank_mean=mean, bank_sample_sd=sd)


def power_from_bank(design, result, arrays, power_seed, delta_grid=(2, 4, 6)):
    """Evaluate 15 shared-alpha alternatives without any additional GL fit.

    Unrestricted residuals and slopes are unchanged by Y -> Y+1 alpha.T.
    Consequently the null wild bank is identical.  Only the observed numerator
    changes by sqrt(information)*alpha.  ``result, arrays`` must be the same
    null dataset's outputs from the fully refitted wrapper.
    """
    N, T = int(design['N']), int(design['T'])
    orders = np.asarray(arrays['orders'], int)
    if not np.array_equal(orders, candidate_grid(N)):
        raise ValueError('Power arrays do not use the retained full grid')
    F = np.asarray(arrays['F'], float)
    if F.shape != design['F'].shape or not np.array_equal(F, design['F']):
        raise ValueError('Power source and bank factor designs differ')
    if np.asarray(arrays['Y']).shape != (T, N):
        raise ValueError('Power source and bank dimensions differ')
    meta = result.get('metadata', result.get('meta', {}))
    if 'information' in meta and not np.isclose(
            float(meta['information']), design['information'], rtol=1e-12, atol=1e-12):
        raise ValueError('Power information differs from the fitted null bank')
    S = np.asarray(arrays['observed_S'], float)
    sd = np.sqrt(np.diag(S))
    if not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ArithmeticError('Nonpositive observed scale for alpha shifts')
    K = np.asarray(arrays['observed_precision'], float)
    with threadpool_limits(limits=1):
        e, U = linalg.eigh(K, check_finite=False, driver='evd')
        if e[0] <= 0:
            raise ArithmeticError('Nonpositive observed precision')
        root = (U * np.sqrt(e)) @ U.T
        root = (root + root.T) / 2
        raw0 = np.asarray(arrays['observed_raw'], float)
        white0 = np.asarray(arrays['observed_white'], float)
        alternatives = build_alternatives(design, power_seed, delta_grid)
        alpha = np.stack([item['_alpha'] for item in alternatives])
        shift = np.sqrt(design['information']) * alpha / sd[None, :]
        raw_scores = raw0[None, :] + shift
        white_scores = white0[None, :] + shift @ root.T
        raw_sums = _top_sums(raw_scores, orders)
        white_sums = _top_sums(white_scores, orders)
        raw = probabilities_from_bank(raw_sums, arrays['raw_bank'], orders, N, T)
        white = probabilities_from_bank(white_sums, arrays['white_bank'], orders, N, T)
        baseline_raw = probabilities_from_bank(_top_sums(raw0, orders), arrays['raw_bank'], orders, N, T)
        baseline_white = probabilities_from_bank(_top_sums(white0, orders), arrays['white_bank'], orders, N, T)
    # Verify zero-shift equivalence without adding delta0 as another alternative.
    expected = dict(adaL_M=float(result['pvalues']['adaL']),
                    WadaL_M=float(result['pvalues']['WadaL']))
    supp = result.get('supplemental', result.get('supplemental_pvalues', {}))
    for side in ['adaL', 'WadaL']:
        key = side + '_E'
        legacy_key = side + '_alltail'
        if key in supp:
            expected[key] = float(supp[key])
        elif legacy_key in supp:
            expected[key] = float(supp[legacy_key])
    baseline = dict(adaL_M=float(baseline_raw['M_p'][0]),
                    WadaL_M=float(baseline_white['M_p'][0]),
                    adaL_E=float(baseline_raw['E_p'][0]),
                    WadaL_E=float(baseline_white['E_p'][0]))
    maximum_baseline_error = max(abs(baseline[k] - value) for k, value in expected.items())
    if maximum_baseline_error > 1e-10:
        raise ArithmeticError('Power helper does not reproduce its null record')
    output = []
    for a, item in enumerate(alternatives):
        row = {k: value for k, value in item.items() if not k.startswith('_')}
        row.update(
            orders=orders.tolist(), bank_size=int(len(arrays['raw_bank'])),
            no_additional_glasso_fits=True,
            same_raw_alpha_for_all_four_variants=True,
            source_Sigma0_sha256=design['metadata']['array_sha256']['Sigma0'],
            null_probability_reproduction_max_error=maximum_baseline_error,
            observed_sums=dict(adaL=raw_sums[a].tolist(), WadaL=white_sums[a].tolist()),
            pvalues=dict(adaL_M=float(raw['M_p'][a]), WadaL_M=float(white['M_p'][a]),
                         adaL_E=float(raw['E_p'][a]), WadaL_E=float(white['E_p'][a])),
            cauchy_scores=dict(adaL_M=float(raw['M_C'][a]), WadaL_M=float(white['M_C'][a]),
                               adaL_E=float(raw['E_C'][a]), WadaL_E=float(white['E_C'][a])),
            component_pvalues=dict(adaL_M=raw['M_component'][a].tolist(),
                                  WadaL_M=white['M_component'][a].tolist(),
                                  adaL_E=raw['E_component'][a].tolist(),
                                  WadaL_E=white['E_component'][a].tolist()),
            clipped_component_pvalues=dict(adaL_M=raw['M_clipped'][a].tolist(),
                                          WadaL_M=white['M_clipped'][a].tolist(),
                                          adaL_E=raw['E_clipped'][a].tolist(),
                                          WadaL_E=white['E_clipped'][a].tolist()))
        if not all(np.isfinite(value) and 0 <= value <= 1 for value in row['pvalues'].values()):
            raise ArithmeticError('Invalid known-alpha probability')
        output.append(row)
    return output
