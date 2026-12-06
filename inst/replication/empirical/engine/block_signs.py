"""Refitted dependent-sign sensitivity for the two matched FF5 panels."""
import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

HERE = Path(os.environ["WADAL_EMPIRICAL_OUTPUT"]) / "dependent_multiplier"
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import baseengine

B, T, N, LENGTH = 999, 180, 100, 6
FAMILIES = ("SizeInv100_EW", "SizeOP100_EW")
GRID = np.array([5, 25, 50])
PENALTY = 1.5 * np.sqrt(np.log(N) / T)
MARKET = HERE.parent / "results" / "combined" / "market_pvalues.csv"


def cases():
    with MARKET.open() as f:
        rows = [r for r in csv.DictReader(f) if r["family"] in FAMILIES
                and r["model"] == "FF5" and int(r["T"]) == T
                and r["end_date"].endswith("-12") and "primary_monthly" in r["roles"]]
    for family in FAMILIES:
        endpoints = sorted(r["end_date"] for r in rows if r["family"] == family)
        assert endpoints == [f"{year}-12" for year in range(2007, 2026)]
    assert all(int(r["B"]) == B and int(r["N"]) == N for r in rows)
    return sorted(rows, key=lambda r: (r["end_date"], r["family"]))


def signs_for(end_date):
    # One common, deterministic stream per endpoint, also shared across panels.
    seed = np.random.SeedSequence([211, int(end_date.replace("-", "")), LENGTH])
    rng = np.random.Generator(np.random.PCG64(seed))
    phase = rng.integers(LENGTH, size=B)
    block_ids = (phase[:, None] + np.arange(T)) // LENGTH
    block_signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(B, (T + LENGTH - 2) // LENGTH + 1))
    signs = block_signs[np.arange(B)[:, None], block_ids]
    return signs, phase


def top_sums(covariance, numerator):
    sd = np.sqrt(np.diag(covariance))
    if not np.all(np.isfinite(sd)) or np.any(sd <= 0):
        raise ArithmeticError("Nonpositive residual variance")
    correlation = covariance / sd[:, None] / sd[None, :]
    correlation = (correlation + correlation.T) / 2
    np.fill_diagonal(correlation, 1)
    fitted, precision, info = baseengine.glasso(correlation, PENALTY)
    eigen, vectors = linalg.eigh(precision, driver="evd", check_finite=False)
    if eigen[0] <= 0:
        raise ArithmeticError("Nonpositive precision eigenvalue")
    root = (vectors * np.sqrt(eigen)) @ vectors.T
    root = (root + root.T) / 2
    inverse_error = np.max(np.abs(fitted @ precision - np.eye(N)))
    root_error = np.max(np.abs(root @ root - precision))
    if inverse_error > 1e-4 or root_error > 1e-8:
        raise ArithmeticError("Glasso inverse or principal root check failed")
    raw = numerator / sd
    scores = np.stack((baseengine.top_sums(raw, GRID), baseengine.top_sums(root @ raw, GRID)))
    return scores, (info["KKT"], inverse_error, root_error)


def upper_tail(observed, bank):
    component = (1 + (bank >= observed).sum(axis=0)) / (B + 1)
    eps = max(1 / (N + T), 1 / (B + 2))
    clipped = np.clip(component, eps, 1 - eps)
    return component, np.arctan2(1., np.mean(1 / np.tan(np.pi * clipped), axis=1)) / np.pi


def run_window(case):
    path = HERE / "banks" / (case["id"] + ".npz")
    with np.load(HERE.parent / "data" / (case["family"] + ".npz")) as panel:
        dates = slice(int(case["start"]), int(case["end"]) + 1)
        assert (panel["dates"][dates][0], panel["dates"][dates][-1]) == (case["start_date"], case["end_date"])
        Y, F = panel["Y5"][dates], panel["F5"][dates]
    assert Y.shape == (T, N) and F.shape == (T, 5)
    signs, phase = signs_for(case["end_date"])
    with threadpool_limits(limits=1):
        a = baseengine.fit(Y, F)
        Q = linalg.qr(a["X"], mode="economic", check_finite=False)[0]
        U, df = a["residuals"], a["v"]
        gram = U.T @ U
        observed, _ = top_sums(a["S"], a["numerator"])
        numerators = (signs * a["h"]) @ U
        projected = np.array([(signs * q) @ U for q in Q.T]).transpose(1, 0, 2)
        bank = np.empty((B, 2, len(GRID)))
        error = np.empty((B, 3))
        for b, block in enumerate(projected):
            S = (gram - block.T @ block) / df
            S = (S + S.T) / 2
            bank[b], error[b] = top_sums(S, numerators[b])
            if b in (0, B-1):
                # Compare both compact refit identities with direct least squares.
                boot_Y = F @ a["coef"][1:] + signs[b, :, None] * U
                check = baseengine.fit(boot_Y, F)
                np.testing.assert_allclose(S, check["S"], atol=1e-11, rtol=1e-10)
                np.testing.assert_allclose(numerators[b], check["numerator"], atol=1e-10)
        comp, p = upper_tail(observed, bank)
        digest = hashlib.sha256(signs.tobytes()).hexdigest()
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, observed=observed, bank=bank, component=comp,
                                combined=p, orders=GRID, errors=error, phase=phase,
                                sign_sha256=digest, id=case["id"])
        path.with_suffix(".tmp").replace(path)
        return case["id"]


def summarize(rows):
    output = []
    for case in rows:
        with np.load(HERE / "banks" / (case["id"] + ".npz")) as z:
            assert str(z["id"]) == case["id"] and z["bank"].shape == (B, 2, 3)
            comp, p = upper_tail(z["observed"], z["bank"])
            assert np.array_equal(comp, z["component"]) and np.allclose(p, z["combined"], atol=1e-15, rtol=0)
            assert z["sign_sha256"].item() == hashlib.sha256(signs_for(case["end_date"])[0].tobytes()).hexdigest()
            row = {k: case[k] for k in ("id", "family", "start_date", "end_date")}
            for j, method in enumerate(("adaL", "WadaL")):
                row[method + "_baseline"] = float(case[method + "_E"])
                row[method + "_dependent"] = p[j]
                for i, k in enumerate(GRID):
                    row[method + "_k" + str(k)] = comp[j, i]
            output.append(row)
    with (HERE / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    result = {}
    for family in FAMILIES:
        result[family] = {}
        group = [r for r in output if r["family"] == family]
        for calibration in ("baseline", "dependent"):
            a = np.array([r["adaL_" + calibration] < .05 for r in group])
            w = np.array([r["WadaL_" + calibration] < .05 for r in group])
            result[family][calibration] = dict(both=int((a & w).sum()), adaL_only=int((a & ~w).sum()),
                                              WadaL_only=int((~a & w).sum()), neither=int((~a & ~w).sum()))
    (HERE / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    rows = cases()
    if not args.summarize_only:
        (HERE / "banks").mkdir(exist_ok=True)
        baseengine._load_quic()  # Complete a single build before workers launch.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name in pool.map(run_window, rows):
                print(name, flush=True)
    summarize(rows)
