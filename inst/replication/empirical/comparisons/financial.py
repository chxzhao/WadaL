"""Financial comparisons for the published FF5 windows, derived from public-run outputs."""

import csv
from pathlib import Path
from statistics import median

import numpy as np

from discordant_table import write_discordant_table


FF5_FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA")
SORT_FACTORS = {"SizeInv100_EW": "CMA", "SizeOP100_EW": "RMW"}


def load_bank(out, job):
    from hashlib import sha256
    window_id = job["row"]["id"]
    path = out / "comparison_banks" / (window_id + ".npz")
    if sha256(path.read_bytes()).hexdigest() != job["comparison_bank_sha256"]:
        raise ValueError("Comparison bank checksum differs for " + window_id)
    return np.load(path, allow_pickle=False)


def spread_test(design, spread, row, sign_hash):
    """Two-sided, studentized intercept test, refitted under the zero-alpha null."""
    inverse = np.linalg.pinv(design)
    coefficients = inverse @ spread
    residual = spread - design @ coefficients
    dof = len(spread) - design.shape[1]
    scale = np.linalg.norm(inverse[0]) / np.sqrt(dof)
    observed = coefficients[0] / (scale * np.linalg.norm(residual))

    count = int(row["B"])
    assert count == 999
    rng = np.random.default_rng(int(row["seed"]))
    signs = rng.choice([-1.0, 1.0], size=(count, len(spread)))
    from baseengine import array_hash
    if array_hash(signs) != sign_hash:
        raise ValueError("Wild signs differ for " + row["id"])

    null_mean = design[:, 1:] @ coefficients[1:]
    samples = null_mean[:, None] + residual[:, None] * signs.T
    refits = inverse @ samples
    errors = samples - design @ refits
    bootstrap = refits[0] / (scale * np.linalg.norm(errors, axis=0))
    return (1 + np.count_nonzero(np.abs(bootstrap) >= abs(observed))) / (count + 1)


def panel_windows(family, out, jobs):
    equal_weighted = family.endswith("_EW")
    panel_jobs = sorted((job for job in jobs if job["row"]["family"] == family),
                        key=lambda job: job["row"]["end_date"])
    expected_count = 217 if equal_weighted else 19
    if len({job["row"]["end_date"] for job in panel_jobs}) != expected_count or len(panel_jobs) != expected_count:
        raise ValueError(f"Expected {expected_count} distinct windows in {family}")
    with np.load(out / "data" / (family + ".npz"), allow_pickle=False) as panel:
        dates = panel["dates"].astype(str)
        cells = panel["returns"].reshape(-1, 10, 10)
        spread = (cells[:, :, -1] - cells[:, :, 0]).mean(axis=1)
        excess = panel["Y5"].reshape(-1, 10, 10)
        legs = excess[:, :, [0, 9]].mean(axis=1)
        factors3, factors5 = panel["F3"], panel["F5"]
        if family == "SizeOP100_EW":
            np.testing.assert_array_equal(panel["assets"][3:5], ["ME1 OP4", "ME1 OP5"])
            middle = excess[:, 0, 3:5]
            small_extremes = excess[:, 0, [0, 9]]

    date_index = {date: index for index, date in enumerate(dates)}
    windows = []
    for job in panel_jobs:
        row = job["row"]
        first, last = date_index[row["start_date"]], date_index[row["end_date"]]
        window = slice(first, last + 1)
        assert last - first + 1 == 180
        returns = spread[window]
        x3 = np.column_stack((np.ones(180), factors3[window]))
        x5 = np.column_stack((np.ones(180), factors5[window]))
        inverse = np.linalg.pinv(x5)
        alpha3 = float(np.linalg.lstsq(x3, returns, rcond=None)[0][0])
        alpha5 = float(inverse[0] @ returns)
        entry = dict(family=family, start=row["start_date"], end=row["end_date"], mean=returns.mean() * 10000,
                     ff3=alpha3 * 10000, ff5=alpha5 * 10000,
                     adal=float(row["adaL_E"]) < .05, wadal=float(row["WadaL_E"]) < .05)
        if equal_weighted:
            np.testing.assert_allclose(entry["ff5"], float(job["spread"]["characteristic_high_minus_low_bps"]),
                                       atol=1e-7, rtol=0)
            with load_bank(out, job) as bank:
                sign_hash = str(bank["sign_sha256"])
                raw, white = bank["observed_raw"], bank["observed_white"]
            components = {int(c["k"]): c for c in job["components"]}
            target = SORT_FACTORS[family]
            # The intercept is column zero. The other four factor series
            # are identical in both regressions, and all loadings are refit.
            x4 = np.delete(x5, 1 + FF5_FACTORS.index(target), axis=1)
            reduced_alpha = np.linalg.lstsq(x4, returns, rcond=None)[0][0]
            entry["omitted_factor"] = target
            entry["ff5_without_target"] = reduced_alpha * 10000
            entry["paired_change"] = (alpha5 - reduced_alpha) * 10000
            # A common intercept and distinct slopes in the two 90-month halves.
            second_half_factors = np.zeros_like(x5[:, 1:])
            second_half_factors[90:] = x5[90:, 1:]
            split_design = np.column_stack((x5, second_half_factors))
            split_alpha = np.linalg.lstsq(split_design, returns, rcond=None)[0][0]
            entry["split_alpha"] = split_alpha * 10000
            entry["adal_p"] = float(row["adaL_E"])
            entry["wadal_p"] = float(row["WadaL_E"])
            entry["spread_p"] = spread_test(x5, returns, row, sign_hash)
            entry["max_p"] = float(row["WMAX_GL_wild"])
            entry["max2_p"] = float(row["MAX2"])
            for k in (5, 25, 50):
                entry[f"white_p{k}"] = float(components[k]["white_component_p"])
                entry[f"raw_p{k}"] = float(components[k]["raw_component_p"])
            entry["spread"] = entry["spread_p"] < .05
            entry["maximum"] = entry["max_p"] < .05
            entry["order50"] = entry["white_p50"] < .05
            pair = middle[window] if family == "SizeOP100_EW" else legs[window]
            residuals = pair - x5 @ (inverse @ pair)
            entry["correlation"] = np.corrcoef(residuals.T)[0, 1]
            if family == "SizeInv100_EW":
                low, high = residuals.T
                entry["hedge_vol_ratio"] = (high - low).std(ddof=1) / (high + low).std(ddof=1)
        if family == "SizeOP100_EW":
            low_alpha, high_alpha = (inverse[0] @ small_extremes[window]) * 10000
            entry["small_low_alpha"] = low_alpha
            entry["small_high_alpha"] = high_alpha
            top_five = np.argsort(-np.abs(raw))[:5]
            entry["both_top"] = {3, 4}.issubset(top_five) and np.all(raw[3:5] > 0)
            entry["attenuated"] = np.all(np.abs(white[3:5]) < np.abs(raw[3:5]))
        windows.append(entry)
    return windows


def med(rows, key):
    return round(median(row[key] for row in rows), 2) if rows else float("nan")


def count(rows, key):
    return sum(bool(row[key]) for row in rows)


def write_window_results(path, windows):
    columns = {
        "family": "family", "start": "window_start", "end": "window_end",
        "mean": "spread_mean_bp_per_month", "ff3": "spread_FF3_alpha_bp_per_month",
        "ff5": "spread_FF5_alpha_bp_per_month", "omitted_factor": "omitted_FF5_factor",
        "ff5_without_target": "spread_alpha_without_factor_bp_per_month",
        "paired_change": "full_minus_reduced_alpha_bp_per_month",
        "split_alpha": "spread_FF5_alpha_midpoint_slope_change_bp_per_month",
        "adal_p": "adaL_p", "wadal_p": "WadaL_p", "spread_p": "spread_p",
        "max_p": "matched_whitened_max_p", "max2_p": "MAX2_p",
        "white_p5": "whitened_p5", "white_p25": "whitened_p25", "white_p50": "whitened_p50",
        "hedge_vol_ratio": "investment_residual_sd_long_short_over_both_long",
        "small_low_alpha": "small_low_profitability_alpha_bp_per_month",
        "small_high_alpha": "small_high_profitability_alpha_bp_per_month",
        "raw_p50": "unwhitened_p50", "raw_p5": "unwhitened_p5", "raw_p25": "unwhitened_p25",
    }
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns.values())
        writer.writerows([row.get(key, "") for key in columns] for row in windows)


def write_monthly_inputs(path, empirical):
    dates = np.arange("1993-01", "2026-01", dtype="datetime64[M]").astype(str)
    columns = {"month": dates}
    for family, name in (("SizeInv100_EW", "investment"), ("SizeOP100_EW", "profitability")):
        with np.load(empirical / "data" / (family + ".npz")) as panel:
            panel_dates = panel["dates"].astype(str)
            keep = np.isin(panel_dates, dates)
            np.testing.assert_array_equal(panel_dates[keep], dates)
            for label, fields in (("F3", FF5_FACTORS[:3]), ("F5", FF5_FACTORS)):
                for index, field in enumerate(fields):
                    key = label + "_" + field
                    values = panel[label][keep, index]
                    if key in columns:
                        np.testing.assert_array_equal(columns[key], values)
                    columns[key] = values
            cells = panel["Y5"][keep].reshape(-1, 10, 10)
            for index, decile in ((0, "low"), (9, "high")):
                columns[name + "_" + decile] = cells[:, :, index].mean(axis=1)
                if name == "profitability":
                    columns["small_profitability_" + decile] = cells[:, 0, index]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def write_grs_inputs(path, empirical):
    months = np.arange("1993-01", "2026-01", dtype="datetime64[M]").astype(str)
    columns = {"month": months}
    for family in SORT_FACTORS:
        source = empirical / "data" / (family + ".npz")
        with np.load(source, allow_pickle=False) as panel:
            keep = np.isin(panel["dates"], months)
            np.testing.assert_array_equal(panel["dates"][keep], months)
            excess = panel["Y5"][keep]
            for asset, values in zip(panel["assets"], excess.T):
                columns[family + "|" + asset] = values
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def describe(panels):
    investment, profitability = panels["SizeInv100_EW"], panels["SizeOP100_EW"]
    for label, rows in (("Investment", investment), ("Profitability", profitability)):
        print(label, "window medians (mean return, FF3 alpha, FF5 alpha), bp/month:",
              [med(rows, key) for key in ("mean", "ff3", "ff5")])
        print("  positive mean returns / negative FF5 alphas:",
              sum(r["mean"] > 0 for r in rows), sum(r["ff5"] < 0 for r in rows), "of", len(rows))
        print("  full minus without", rows[0]["omitted_factor"], "median change, bp/month:",
              med(rows, "paired_change"), "positive / negative changes:",
              sum(r["paired_change"] > 0 for r in rows), sum(r["paired_change"] < 0 for r in rows))
        print("  separate half-window FF5 loadings: median spread alpha, bp/month:",
              med(rows, "split_alpha"), "negative windows:", sum(r["split_alpha"] < 0 for r in rows))
    added = [r for r in investment if r["wadal"] and not r["adal"]]
    neither = [r for r in investment if not r["wadal"] and not r["adal"]]
    print("Investment WadaL-only windows:", len(added), "median leg correlation:", med(added, "correlation"))
    print("  median ratio of long-short to both-long residual volatility:", med(added, "hedge_vol_ratio"))
    print("  spread / fixed whitened k=50 / whitened maximum rejections:",
          [count(added, key) for key in ("spread", "order50", "maximum")])
    print("  both spread and maximum miss:", sum(not r["spread"] and not r["maximum"] for r in added))
    print("  neither rejects: median residual volatility ratio and spread alpha:",
          med(neither, "hedge_vol_ratio"), med(neither, "ff5"))
    print("  order 25 and order 50 component probabilities both fall:",
          sum(r["white_p25"] < r["raw_p25"] and r["white_p50"] < r["raw_p50"] for r in added))
    missed_spread = [r for r in added if not r["spread"]]
    print("  fixed k=50 / MAX2 rejections where the spread misses:",
          count(missed_spread, "order50"), sum(r["max2_p"] < .05 for r in missed_spread))
    print("  spread rejects when neither joint test rejects:", count(neither, "spread"), "of", len(neither))
    lost = [r for r in profitability if r["adal"] and not r["wadal"]]
    both = [r for r in profitability if r["adal"] and r["wadal"]]
    print("Profitability spread rejections:", count(profitability, "spread"), "of", len(profitability))
    relative_shortfall = [r for r in profitability if r["small_high_alpha"] < r["small_low_alpha"]]
    print("  smallest size decile: high alpha below low alpha:", len(relative_shortfall),
          "both positive in those windows:", sum(r["small_high_alpha"] > 0 for r in relative_shortfall))
    for label, rows, changed in (("Investment", investment, added), ("Profitability", profitability, lost)):
        dates = {r["end"] for r in changed}
        flags = [r["end"] in dates for r in rows]
        print(label, "runs of discordant monthly decisions:", sum(f and not prev for f, prev in zip(flags, [False] + flags)))
        adaptive_only = [r for r in rows if r["wadal"] and not r["order50"]]
        fixed_only = [r for r in rows if r["order50"] and not r["wadal"]]
        print(" ", label, "WadaL only / whitened k=50 only:", len(adaptive_only), len(fixed_only),
              "smallest component p strictly at k=5 among WadaL only:",
              sum(r["white_p5"] < min(r["white_p25"], r["white_p50"]) for r in adaptive_only))
    print("  two positive small-stock scores among top five: adaL-only", count(lost, "both_top"),
          "of", len(lost), "and both reject", count(both, "both_top"), "of", len(both))
    print("  adaL-only median pair correlation:", med(lost, "correlation"),
          "both scores attenuate: adaL-only / both reject:", count(lost, "attenuated"), count(both, "attenuated"))
    print("  all three component probabilities rise in adaL-only windows:",
          sum(all(r[f"white_p{k}"] > r[f"raw_p{k}"] for k in (5, 25, 50)) for r in lost))
    year_ew = [r for r in investment if r["end"].endswith("-12")]
    year_vw = panels["SizeInv100_VW"]
    assert [r["end"] for r in year_ew] == [r["end"] for r in year_vw]
    print("Year-end investment median FF5 alpha, EW / VW:", med(year_ew, "ff5"), med(year_vw, "ff5"))
    print("  EW more negative:", sum(e["ff5"] < v["ff5"] for e, v in zip(year_ew, year_vw)), "of", len(year_ew))
    for weight, rows in (("EW", year_ew), ("VW", year_vw)):
        print("  " + weight + " adaL / WadaL rejections:", count(rows, "adal"), count(rows, "wadal"))

def run(out, jobs):
    import contextlib
    import subprocess
    import sys

    dest = out / "comparisons"
    dest.mkdir(parents=True, exist_ok=True)
    panels = {family: panel_windows(family, out, jobs)
              for family in ("SizeInv100_EW", "SizeOP100_EW", "SizeInv100_VW")}
    windows = panels["SizeInv100_EW"] + panels["SizeOP100_EW"]
    write_window_results(dest / "ff5_180m_window_comparisons.csv", windows)
    write_monthly_inputs(dest / "monthly_financial_inputs.csv", out)
    write_grs_inputs(dest / "grs_excess_returns.csv", out)
    write_discordant_table(out, panels)
    with (dest / "financial_comparisons.txt").open("w") as stream, contextlib.redirect_stdout(stream):
        describe(panels)
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "replay_financial_regressions.py"), str(dest)], check=True)
    subprocess.run(["Rscript", "--vanilla", str(here / "replay_grs.R"), str(dest),
                    str(out / "tables")], check=True)
