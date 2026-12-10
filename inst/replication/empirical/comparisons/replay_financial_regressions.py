"""Refit window regressions from the locally generated monthly inputs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from financial import FF5_FACTORS


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    monthly = read_rows(root / "monthly_financial_inputs.csv")
    windows = read_rows(root / "ff5_180m_window_comparisons.csv")
    months = [row["month"] for row in monthly]
    assert months == np.arange("1993-01", "2026-01", dtype="datetime64[M]").astype(str).tolist()
    assert len(windows) == 434

    def matrix(names):
        return np.array([[float(row[name]) for name in names] for row in monthly])

    ff3 = matrix(["F3_" + f for f in FF5_FACTORS[:3]])
    ff5 = matrix(["F5_" + f for f in FF5_FACTORS])
    small = matrix(["small_profitability_low", "small_profitability_high"])
    for family, name, target in (("SizeInv100_EW", "investment", "CMA"),
                                 ("SizeOP100_EW", "profitability", "RMW")):
        legs = matrix([name + "_low", name + "_high"])
        rows = [row for row in windows if row["family"] == family]
        assert [row["window_start"] for row in rows] == months[:-179]
        assert [row["window_end"] for row in rows] == months[179:]
        changes, split_alphas, hedge_ratios, small_endpoints = [], [], [], []
        for start, row in enumerate(rows):
            window = slice(start, start + 180)
            y = legs[window]
            trade = y[:, 1] - y[:, 0]
            x3 = np.column_stack((np.ones(180), ff3[window]))
            x5 = np.column_stack((np.ones(180), ff5[window]))
            x4 = np.delete(x5, 1 + FF5_FACTORS.index(target), axis=1)
            half = np.arange(180) < 90
            # Distinct slopes and one common intercept, parameterized directly.
            xs = np.column_stack((np.ones(180), ff5[window] * half[:, None],
                                  ff5[window] * (~half)[:, None]))
            leg_fit = np.linalg.lstsq(x5, y, rcond=None)[0]
            low_alpha, high_alpha = leg_fit[0] * 10000
            full_alpha = high_alpha - low_alpha
            reduced_alpha = np.linalg.lstsq(x4, trade, rcond=None)[0][0] * 10000
            split_alpha = np.linalg.lstsq(xs, trade, rcond=None)[0][0] * 10000
            changes.append(full_alpha - reduced_alpha)
            split_alphas.append(split_alpha)
            estimates = {
                "spread_mean_bp_per_month": trade.mean() * 10000,
                "spread_FF3_alpha_bp_per_month": np.linalg.lstsq(x3, trade, rcond=None)[0][0] * 10000,
                "spread_FF5_alpha_bp_per_month": full_alpha,
                "spread_alpha_without_factor_bp_per_month": reduced_alpha,
                "full_minus_reduced_alpha_bp_per_month": changes[-1],
                "spread_FF5_alpha_midpoint_slope_change_bp_per_month": split_alpha,
            }
            if name == "investment":
                low, high = (y - x5 @ leg_fit).T
                ratio = np.std(high - low) / np.std(high + low)
                estimates["investment_residual_sd_long_short_over_both_long"] = ratio
                if float(row["WadaL_p"]) < .05 <= float(row["adaL_p"]):
                    hedge_ratios.append(ratio)
            else:
                low, high = np.linalg.lstsq(x5, small[window], rcond=None)[0][0] * 10000
                small_endpoints.append((low, high))
                estimates["small_low_profitability_alpha_bp_per_month"] = low
                estimates["small_high_profitability_alpha_bp_per_month"] = high
            np.testing.assert_allclose(list(estimates.values()), [float(row[k]) for k in estimates],
                                       atol=1e-7, rtol=0)

        print(name, "median change on adding", target, "bp/month:", round(np.median(changes), 2),
              "positive / negative changes:", sum(x > 0 for x in changes), sum(x < 0 for x in changes))
        print("  median alpha with split loadings:", round(np.median(split_alphas), 2),
              "negative windows:", sum(x < 0 for x in split_alphas))
        if hedge_ratios:
            print("  median residual volatility ratio:", round(np.median(hedge_ratios), 3),
                  "in", len(hedge_ratios), "WadaL-only investment windows")
        if small_endpoints:
            low, high = np.array(small_endpoints).T
            print("  smallest stocks: high alpha below low:", sum(high < low),
                  "with both positive:", sum((high > 0) & (high < low)))


if __name__ == "__main__":
    main()
