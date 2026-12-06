"""Strict, score-only aggregation of the frozen unified seven-method experiment.

No panels, bootstrap samples, estimators, or hypothesis-test scores are generated
here. Every planned configuration and replication must exist before collection.
Larger checkpoint scores support rejection. Independent-reference calibration is
the inclusive add-one upper rank, followed by the strict p < .05 decision.

Calibrated intervals and paired tests condition on the realized reference bank;
they exclude uncertainty from redrawing that bank. Odd/even reference halves
use fixed zero-based replication parity and the same evaluation observations.
The full bank overlaps both halves. Signals within a panel are dependent; Holm
allows that dependence. No missing hypothesis is dropped from a smaller family.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("PY", "MAX", "COM", "MAX2", "max-k", "adaL", "WadaL")
WHITE_INDEX = 6
ALPHA = 0.05
MODES = ("native", "calibrated", "calibrated_even", "calibrated_odd")
PRIMARY_MODES = ("native", "calibrated")
PLANNED_POWER_CELLS = 3200
PLANNED_HOLM = 19200
ENERGY_KINDS = ("raw", "standardized", "mahalanobis")
ENERGY_SUMMARIES = ("min_nonnull", "mean_nonnull", "max_nonnull")
PAIR_DTYPE = np.dtype([
    ("config", "i4"), ("m", "i2"), ("mode", "i1"), ("comparator", "i1"),
    ("n", "i4"), ("wins", "i4"), ("losses", "i4"), ("both", "i4"),
    ("neither", "i4"), ("difference", "f8"), ("se", "f8"),
    ("lower", "f8"), ("upper", "f8"), ("p", "f8"), ("holm", "f8")])


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


def signal_catalogs(protocol):
    """Derive catalogs from the hashed DGP without bloating the job protocol."""
    from design import signal_catalog
    catalogs = {c["signal_catalog_key"]: signal_catalog(c["N"], c)
                for c in protocol["configurations"]}
    recorded = protocol.get("signal_catalog")
    if recorded is not None and recorded != catalogs:
        raise ValueError("Optional protocol signal catalogs differ from the frozen DGP")
    return catalogs


def validate_scope(protocol, catalogs=None):
    """Reject omitted, duplicated, or silently altered planned design cells."""
    if tuple(protocol.get("methods", ())) != METHODS:
        raise ValueError("Method order must be PY/MAX/COM/MAX2/max-k/adaL/WadaL")
    if "method_order" in protocol and tuple(protocol["method_order"]) != METHODS:
        raise ValueError("Optional method_order disagrees with canonical protocol methods")
    expected = {(model, law, N, T) for model in range(1, 5)
                for law in ("normal", "t5", "mixnorm", "chisq10")
                for N in (100, 200, 400) for T in (100, 200)}
    configs = protocol["configurations"]
    if len(configs) != 96:
        raise ValueError("Final collection requires all 96 planned size configurations")
    catalogs = signal_catalogs(protocol) if catalogs is None else catalogs
    ids, indices, actual, power_cells = set(), set(), set(), 0
    for c in configs:
        index = integer(c["index"], "configuration index")
        if c["id"] in ids or index in indices:
            raise ValueError("Duplicate configuration id or index")
        ids.add(c["id"]); indices.add(index)
        model = int(c.get("model", str(c["covariance"]).removeprefix("M")))
        key = (model, c["law"], integer(c["N"], "N", 1), integer(c["T"], "T", 1))
        if key in actual:
            raise ValueError("Duplicate model/law/dimension configuration")
        actual.add(key)
        for role in ("reference", "evaluation"):
            integer(c[role+"_replications"], role+" replications", 1)
        integer(c["B"], "B", 2)
        is_power = c["N"] == 200 and c["T"] == 100
        if bool(c.get("power_grid", c.get("role") == "power_main")) != is_power:
            raise ValueError(f"Incorrect power-grid flag: {c['id']}")
        catalog = catalogs[c["signal_catalog_key"]]
        expected_m = list(range(201)) if is_power else [0]
        if [s["m"] for s in catalog] != expected_m:
            raise ValueError(f"Incomplete ordered signal grid: {c['id']}")
        if len({s["id"] for s in catalog}) != len(catalog):
            raise ValueError("Duplicate signal ids")
        for s in catalog:
            if s["m"] == 0:
                if s["energy_coefficient"] != 0 or s["family"] != "null":
                    raise ValueError("Null signal must have zero energy")
            elif (s["energy_coefficient"] != 10 or s["energy_convention"] != "raw_alpha"
                  or s["family"] != "fixed_energy"):
                raise ValueError("Power requires the frozen raw-alpha 10 log(N) signal law")
        power_cells += len(catalog)-1
    if actual != expected or power_cells != PLANNED_POWER_CELLS:
        raise ValueError("The complete 96-cell/3200-positive-alternative design is required")
    return sorted(configs, key=lambda c: c["index"])


def native_probabilities(scores, maxk_numerator, B):
    """Recover source-native probabilities losslessly from thin checkpoints."""
    scores = np.asarray(scores)
    count = np.asarray(maxk_numerator)
    if scores.dtype != np.float64 or scores.shape[-1] != 7 or count.shape != scores.shape[:-1]:
        raise ValueError("Invalid thin native probability checkpoint shape/dtype")
    if not np.all(np.isfinite(scores)) or count.dtype.kind not in "ui":
        raise ValueError("Nonfinite scores or noninteger max-k numerator")
    if np.any((count < 1) | (count > B+1)):
        raise ValueError("Max-k inclusive-add-one numerator outside [1,B+1]")
    p = np.empty_like(scores)
    p[..., 0] = stats.norm.sf(scores[..., 0])
    with np.errstate(over="ignore", under="ignore"):
        p[..., (1, 3)] = -np.expm1(-np.exp(-scores[..., (1, 3)]/2)/np.sqrt(np.pi))
    p[..., 2] = -scores[..., 2]
    p[..., 4] = count.astype(float)/(B+1)
    p[..., 5:] = np.arctan2(np.ones_like(scores[..., 5:]), scores[..., 5:])/np.pi
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Reconstructed native probability outside [0,1]")
    return p


def calibrated_probabilities(reference, observed):
    """Inclusive reference ties: (1 + # reference >= observed)/(Q+1)."""
    reference, observed = np.asarray(reference), np.asarray(observed)
    if reference.ndim != 2 or reference.shape[1] != 7 or observed.shape[-1] != 7:
        raise ValueError("Calibration requires seven ordered evidence scores")
    if not len(reference) or not np.all(np.isfinite(reference)) or not np.all(np.isfinite(observed)):
        raise ValueError("Calibration bank must be nonempty and finite")
    result = np.empty(observed.shape, dtype=float)
    for k in range(7):
        ordered = np.sort(reference[:, k])
        ge = len(ordered)-np.searchsorted(ordered, observed[..., k], side="left")
        result[..., k] = (1.+ge)/(len(ordered)+1.)
    return result


def cp_interval(successes, n, confidence=.95):
    """Vectorized exact two-sided Clopper--Pearson binomial interval."""
    successes = np.asarray(successes)
    if n < 1 or np.any((successes < 0) | (successes > n)):
        raise ValueError("Invalid binomial count")
    a = (1-confidence)/2
    lo = np.zeros(successes.shape, dtype=float)
    hi = np.ones(successes.shape, dtype=float)
    nonzero, nonfull = successes > 0, successes < n
    lo[nonzero] = stats.beta.ppf(a, successes[nonzero], n-successes[nonzero]+1)
    hi[nonfull] = stats.beta.ppf(1-a, successes[nonfull]+1, n-successes[nonfull])
    return lo, hi


def holm_values(pvalues):
    """Require one complete frozen family; no selective partial family exists."""
    p = np.asarray(pvalues, dtype=float)
    if p.shape != (PLANNED_HOLM,) or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Holm requires exactly 19200 valid planned hypotheses per mode")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1., np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def pair_counts(decisions, config_index, mode_index):
    """WadaL index 6 versus six comparators; null row is excluded."""
    d = np.asarray(decisions)
    if d.dtype != np.bool_ or d.ndim != 3 or d.shape[1:] != (201, 7):
        raise ValueError("Paired power requires (R,201,7) Boolean decisions")
    n = len(d)
    if n < 1:
        raise ValueError("Empty paired evaluation sample")
    white, other = d[:, 1:, WHITE_INDEX, None], d[:, 1:, :WHITE_INDEX]
    wins = np.sum(white & ~other, axis=0)
    losses = np.sum(~white & other, axis=0)
    both = np.sum(white & other, axis=0)
    discordant = wins+losses
    difference = (wins-losses)/n
    se = np.sqrt(np.maximum(0., (discordant/n-difference**2)/(n-1))) if n > 1 else np.full_like(difference, np.nan)
    wl, wu = cp_interval(wins, n, .975)
    ll, lu = cp_interval(losses, n, .975)
    # For p=.5, the probability-ordering two-sided exact binomial test is
    # exactly twice the smaller inclusive tail, capped at one. No chi-square
    # approximation or continuity correction is used.
    p = np.ones(discordant.shape, dtype=float)
    nz = discordant > 0
    p[nz] = np.minimum(1., 2*stats.binom.cdf(np.minimum(wins[nz], losses[nz]), discordant[nz], .5))
    rows = np.empty(200*6, dtype=PAIR_DTYPE)
    rows["config"], rows["mode"], rows["n"] = config_index, mode_index, n
    rows["m"] = np.repeat(np.arange(1, 201), 6)
    rows["comparator"] = np.tile(np.arange(6), 200)
    for key, values in (("wins", wins), ("losses", losses), ("both", both),
                        ("neither", n-wins-losses-both), ("difference", difference),
                        ("se", se), ("lower", wl-lu), ("upper", wu-ll), ("p", p)):
        rows[key] = values.ravel()
    rows["holm"] = np.nan
    return rows


def cutoff_rows(common, reference, bank):
    q = len(reference)
    if q == 0:
        raise ValueError("Empty reference half")
    max_ge = int((Decimal("0.05")*Decimal(q+1)).to_integral_value(rounding=ROUND_CEILING))-2
    possible = max_ge >= 0
    for k, method in enumerate(METHODS):
        cutoff = float(np.sort(reference[:, k])[q-max_ge-1]) if possible else "inf"
        yield dict(common, bank=bank, method=method, bank_n=q,
                   minimum_attainable_p=1/(q+1), maximum_allowed_reference_ge_count=max_ge,
                   continuous_exchangeable_rejection_level=max(0, max_ge+1)/(q+1),
                   score_cutoff=cutoff, rejection_possible=possible,
                   rejection_rule="observed_score > cutoff; all reference ties included")


class GzipCSV:
    """Small streaming, deterministic-gzip CSV writer with one fixed schema."""
    def __init__(self, path):
        self.path = Path(path)
        self.raw = self.path.open("wb")
        self.gz = gzip.GzipFile(filename="", fileobj=self.raw, mode="wb", mtime=0)
        self.text = io.TextIOWrapper(self.gz, encoding="utf-8", newline="")
        self.writer = None
        self.rows = 0

    def write(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.text, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.rows += 1

    def close(self):
        self.text.close()
        self.raw.close()


def common_row(c, signal):
    return dict(config_id=c["id"], config_index=c["index"], model=c["model"], covariance=c["covariance"],
                law=c["law"], N=c["N"], T=c["T"], B=c["B"], role=c["role"],
                signal_id=signal["id"], signal_family=signal["family"], m=signal["m"],
                energy_coefficient=signal["energy_coefficient"],
                energy_convention=signal["energy_convention"],
                n=c["evaluation_replications"], expected_n=c["evaluation_replications"],
                expected_reference_n=c["reference_replications"])


def load_role(root, config, role, sensitivity):
    expected = config[role+'_replications']
    arrays = []
    for file in sorted((root/'batches'/config['id']/role).glob('batch_*.npz')):
        with np.load(file, allow_pickle=False) as store:
            if str(store['config_id']) != config['id'] or str(store['role']) != role or int(store['B']) != config['B']:
                raise ValueError('Incompatible batch: '+str(file))
            rec = {key:store[key] for key in ('scores','maxk_native_addone_numerator','rep_ids')}
            if sensitivity:
                rec['scores'][...,5:] = store['sensitivity_scores']
            arrays.append(rec)
    if not arrays:
        raise ValueError('Missing '+config['id']+'/'+role+' batches')
    data = {key: np.concatenate([row[key] for row in arrays]) for key in arrays[0]}
    ids = data['rep_ids']
    if not np.array_equal(np.sort(ids), np.arange(expected)):
        raise ValueError('Incomplete or overlapping batches: '+config['id']+'/'+role)
    sort = np.argsort(ids)
    data = {key:val[sort] for key,val in data.items()}
    count = config['N']+1 if config['power_grid'] and role=='evaluation' else 1
    if data['scores'].shape != (expected,count,7):
        raise ValueError('Unexpected score shape')
    return data


def collect(configurations, result_root, output, sensitivity=False):
    protocol = dict(configurations=configurations, methods=METHODS)
    catalogs = signal_catalogs(protocol)
    configs = validate_scope(protocol, catalogs)
    output.parent.mkdir(parents=True, exist_ok=True)
    paired_parts = []
    file_names = ('rates.csv.gz','paired.csv.gz','calibration_cutoffs.csv.gz','calibration_sensitivity_differences.csv.gz')
    # Build privately; a failure cannot publish a complete summary marker.
    with tempfile.TemporaryDirectory(prefix="unified-summary-building-", dir=output.parent) as tmp:
        temp = Path(tmp)
        writers = {name: GzipCSV(temp/name) for name in file_names}
        try:
            for c in configs:
                data = {role: load_role(result_root,c,role,sensitivity)
                        for role in ("reference", "evaluation")}
                ref, eva = data["reference"], data["evaluation"]
                catalog = catalogs[c["signal_catalog_key"]]
                score = eva["scores"]
                native = native_probabilities(score, eva["maxk_native_addone_numerator"], c["B"])
                banks = {"calibrated": ref["scores"][:, 0, :]}
                for parity, label in ((0, "calibrated_even"), (1, "calibrated_odd")):
                    selected = ref["rep_ids"] % 2 == parity
                    if not np.any(selected):
                        raise ValueError("Both fixed parity reference halves must be nonempty")
                    banks[label] = ref["scores"][selected, 0, :]
                decisions = {"native": native < ALPHA}
                decisions.update({mode: calibrated_probabilities(bank, score) < ALPHA for mode, bank in banks.items()})
                for mode, bank in banks.items():
                    common = dict(config_id=c["id"], reference_split="all" if mode == "calibrated" else mode.removeprefix("calibrated_")+"_zero_based_rep_ids",
                                  full_bank_overlaps_both_halves=True, reference_halves_disjoint=True)
                    for row in cutoff_rows(common, bank, mode):
                        writers["calibration_cutoffs.csv.gz"].write(row)
                for mode_index, mode in enumerate(MODES):
                    d = decisions[mode]
                    counts = d.sum(axis=0)
                    lower, upper = cp_interval(counts, len(d))
                    q = 0 if mode == "native" else len(banks[mode])
                    for j, s in enumerate(catalog):
                        common = common_row(c, s)
                        for k, method in enumerate(METHODS):
                            writers["rates.csv.gz"].write(dict(common, mode=mode, primary_mode=mode in PRIMARY_MODES,
                                method=method, reference_n=q, rejections=int(counts[j, k]), rate=float(counts[j, k]/len(d)),
                                mcse=float(np.sqrt((counts[j, k]/len(d))*(1-counts[j, k]/len(d))/len(d))),
                                ci95_lower=float(lower[j, k]), ci95_upper=float(upper[j, k]),
                                interval_scope="independent_evaluation_replications" if mode == "native" else "conditional_on_realized_reference_bank",
                                strict_rejection=True, alpha=ALPHA))
                    if c["power_grid"]:
                        paired_parts.append(pair_counts(d, c["index"], mode_index))
                full, even, odd = (decisions[k] for k in ("calibrated", "calibrated_even", "calibrated_odd"))
                for j, s in enumerate(catalog):
                    for k, method in enumerate(METHODS):
                        a, b, f = even[:, j, k], odd[:, j, k], full[:, j, k]
                        writers["calibration_sensitivity_differences.csv.gz"].write(dict(common_row(c, s), method=method,
                            even_reference_n=len(banks["calibrated_even"]), odd_reference_n=len(banks["calibrated_odd"]),
                            even_rate=float(np.mean(a)), odd_rate=float(np.mean(b)), full_rate=float(np.mean(f)),
                            even_minus_odd=float(np.mean(a)-np.mean(b)), absolute_half_difference=float(abs(np.mean(a)-np.mean(b))),
                            even_vs_odd_disagreements=int(np.sum(a != b)), even_vs_full_disagreements=int(np.sum(a != f)),
                            odd_vs_full_disagreements=int(np.sum(b != f)), reference_halves_disjoint=True,
                            full_bank_overlaps_both_halves=True, evaluation_sample_shared=True))
            pair = np.concatenate(paired_parts)
            for mi, mode in enumerate(MODES):
                mask = pair["mode"] == mi
                group = pair[mask]
                keys = {(int(x["config"]), int(x["m"]), int(x["comparator"])) for x in group}
                if len(keys) != PLANNED_HOLM or len(group) != PLANNED_HOLM:
                    raise ValueError("Missing/duplicate paired hypotheses; Holm family cannot be reduced")
                pair["holm"][mask] = holm_values(group["p"])
            by_index = {c["index"]: c for c in configs}
            for p in pair:
                c = by_index[int(p["config"])]
                signal = catalogs[c["signal_catalog_key"]][int(p["m"])]
                mode = MODES[int(p["mode"])]
                q = 0 if mode == "native" else (c["reference_replications"] if mode == "calibrated" else
                    (c["reference_replications"]+1)//2 if mode == "calibrated_even" else c["reference_replications"]//2)
                writers["paired.csv.gz"].write(dict(common_row(c, signal), mode=mode, primary_mode=mode in PRIMARY_MODES,
                    reference_n=q, method="WadaL", comparator=METHODS[int(p["comparator"])],
                    family="unified_four_model_power_"+mode, wins=int(p["wins"]), losses=int(p["losses"]),
                    both_reject=int(p["both"]), neither_reject=int(p["neither"]), discordant=int(p["wins"]+p["losses"]),
                    difference=float(p["difference"]), paired_normal_se=float(p["se"]),
                    conservative_exact95_lower=float(p["lower"]), conservative_exact95_upper=float(p["upper"]),
                    difference_interval_method="difference_of_97.5pct_CP_win_loss_intervals_Bonferroni",
                    exact_mcnemar_p=float(p["p"]), holm_p=float(p["holm"]), holm_planned_hypotheses=PLANNED_HOLM,
                    holm_observed_hypotheses=PLANNED_HOLM, holm_family_complete=True, holm_reject_005=bool(p["holm"] < ALPHA),
                    inference_scope="independent_evaluation_replications" if mode == "native" else "conditional_on_realized_reference_bank"))
        finally:
            for writer in writers.values():
                writer.close()
        expected_rate_rows = (96+PLANNED_POWER_CELLS)*7*len(MODES)
        if writers["rates.csv.gz"].rows != expected_rate_rows or writers["paired.csv.gz"].rows != PLANNED_HOLM*len(MODES):
            raise ValueError("Output row counts do not cover the complete frozen experiment")
        output.mkdir(parents=True, exist_ok=True)
        for name in file_names:
            os.replace(temp/name,output/name)
