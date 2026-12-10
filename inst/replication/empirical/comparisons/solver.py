"""Recheck rolling FF5 glasso fits against the paper's KKT bound using the saved wild draws."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from financial import load_bank
import baseengine as engine
from paper import panel, rows_csv, upper


def strict_sums(covariance, numerator, penalty, bound, orders):
    """Compute ordered scores and verify the KKT residual using the fitted inverse."""
    sd = np.sqrt(np.diag(covariance))
    correlation = covariance / sd[:, None] / sd[None, :]
    correlation = (correlation + correlation.T) / 2
    np.fill_diagonal(correlation, 1.0)
    off = ~np.eye(len(sd), dtype=bool)
    _, precision, _ = engine.glasso(correlation, penalty, tol=1e-11)
    # Use the unrounded active set and an independently recomputed inverse.
    # When QUIC stops on its objective, polish using proximal-gradient steps.
    eigen_min = linalg.eigvalsh(precision, subset_by_index=[0, 0], check_finite=False)[0]
    step = 0.9 * eigen_min**2
    identity = np.eye(len(sd))
    for iteration in range(2001):
        inv = linalg.cho_solve(linalg.cho_factor(precision, check_finite=False),
                               identity, check_finite=False)
        gradient = correlation - (inv + inv.T) / 2
        active = off & (precision != 0)
        error = np.abs(gradient)
        error[active] = np.abs(gradient[active] + penalty * np.sign(precision[active]))
        inactive = off & ~active
        error[inactive] = np.maximum(np.abs(gradient[inactive]) - penalty, 0.0)
        kkt = float(error.max())
        if kkt <= bound:
            vals, vecs = linalg.eigh(precision, driver="evd", check_finite=False)
            whitened = vecs @ (np.sqrt(vals) * (vecs.T @ (numerator / sd)))
            return engine.top_sums(whitened, orders), kkt
        trial = precision - step * gradient
        precision = np.sign(trial) * np.maximum(np.abs(trial) - step * penalty, 0.0)
        np.fill_diagonal(precision, np.diag(trial))
    raise ArithmeticError(f"Refitted KKT residual {kkt:g} exceeds {bound:g}")


def probabilities(observed, draws, n, t):
    count, combined = upper(observed, draws, n, t)
    return count / (len(draws) + 1), combined


def audit_window(out, job):
    row = job["row"]
    family, start, end = row["family"], row["start_date"], row["end_date"]
    window_id = row["id"]
    data = panel(family)
    sl = slice(int(row["start"]), int(row["end"]) + 1)
    y, f = data["Y5"][sl], data["F5"][sl]
    t, n = y.shape
    with load_bank(out, job) as bank:
        b, penalty = int(bank["B"]), float(bank["penalty"])
        seed, sign_hash = int(bank["seed"]), str(bank["sign_sha256"])
        if ((t, n, b) != (180, 100, 999) or seed != int(row["seed"]) or
                engine.array_hash(y) != str(bank["data_sha256"]) or
                engine.array_hash(f) != str(bank["factor_sha256"])):
            raise ValueError(f"Panel or configuration mismatch for {window_id}")
        orders = bank["orders"]
        observed, draws = bank["white_observed_sums"], bank["white_bank"]
        raw_observed, raw_bank = bank["raw_observed_sums"], bank["raw_bank"]
        observed_kkt = float(bank["observed_kkt"])
        stored_kkt = bank["solver_KKT"]
    old_components, old_p = probabilities(observed, draws, n, t)
    if abs(old_p - float(row["WadaL_E"])) > 1e-12:
        raise ValueError(f"Market probability differs for {window_id}")
    bound = (n + t) ** -3
    bad = np.flatnonzero(stored_kkt > bound)
    observed_flag = observed_kkt > bound
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(b, t))
    if engine.array_hash(signs) != sign_hash:
        raise ValueError(f"Sign bank mismatch for {window_id}")
    max_change = max_kkt = 0.0
    with threadpool_limits(limits=1):
        fit = engine.fit(y, f)
        np.testing.assert_allclose(engine.top_sums(fit["raw"], orders), raw_observed, rtol=1e-10)
        if observed_flag:
            revised, max_kkt = strict_sums(fit["S"], fit["numerator"], penalty, bound, orders)
            max_change = float(np.max(np.abs(revised - observed)))
            observed = revised
        chosen = signs[bad]
        residuals = fit["residuals"]
        gram = residuals.T @ residuals
        qx = linalg.qr(fit["X"], mode="economic", check_finite=False)[0]
        projections = np.stack([(chosen * col) @ residuals for col in qx.T], axis=1)
        numerators = (chosen * fit["h"]) @ residuals
        for j, draw in enumerate(bad):
            proj = projections[j]
            cov = (gram - proj.T @ proj) / fit["v"]
            cov = (cov + cov.T) / 2
            raw = numerators[j] / np.sqrt(np.diag(cov))
            np.testing.assert_allclose(engine.top_sums(raw, orders), raw_bank[draw], rtol=1e-10)
            revised, kkt = strict_sums(cov, numerators[j], penalty, bound, orders)
            max_kkt = max(max_kkt, kkt)
            max_change = max(max_change, float(np.max(np.abs(revised - draws[draw]))))
            draws[draw] = revised
    new_components, new_p = probabilities(observed, draws, n, t)
    result = dict(family=family, window_start=start, window_end=end,
                  original_observed_kkt=observed_kkt, original_max_draw_kkt=float(stored_kkt.max()),
                  observed_refit=int(observed_flag), bootstrap_refits=len(bad),
                  max_refit_kkt=max_kkt, max_ordered_sum_change=max_change,
                  original_WadaL_p=old_p, checked_WadaL_p=new_p)
    for k, before, after in zip(orders, old_components, new_components):
        result[f"original_p{k}"] = float(before)
        result[f"checked_p{k}"] = float(after)
    return result


def run(out, jobs, workers):
    audit = partial(audit_window, out)
    if workers == 1:
        results = list(map(audit, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(audit, jobs))
    rows_csv(out / "comparisons" / "ff5_180m_solver_check.csv", results)
    for family in ("SizeInv100_EW", "SizeOP100_EW"):
        part = [r for r in results if r["family"] == family]
        changes = sum((r["original_WadaL_p"] < .05) != (r["checked_WadaL_p"] < .05) for r in part)
        print(family, "windows", len(part), "observed refits", sum(r["observed_refit"] for r in part),
              "bootstrap refits", sum(r["bootstrap_refits"] for r in part),
              "changed 5% decisions", changes,
              "max absolute p change", max(abs(r["original_WadaL_p"] - r["checked_WadaL_p"]) for r in part))
