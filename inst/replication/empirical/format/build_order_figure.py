"""Plot window-paired changes in component upper-tail probabilities."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import os
ROOT = Path(os.environ["WADAL_EMPIRICAL_OUTPUT"])
PANELS = (
    ("SizeInv100_EW", "A.  Size and investment"),
    ("SizeOP100_EW", "B.  Size and profitability"),
)
ORDERS = (5, 25, 50)


def read_paired_probabilities():
    with (ROOT / "results/combined/market_pvalues.csv").open(newline="") as stream:
        windows = {
            row["id"]: (row["family"], row["end_date"])
            for row in csv.DictReader(stream)
            if row["family"] in dict(PANELS) and row["model"] == "FF5"
            and int(row["T"]) == 180 and int(row["B"]) == 999 and int(row["N"]) == 100
            and "primary_monthly" in json.loads(row["roles"])
        }
    dates = {family: sorted(date for panel, date in windows.values() if panel == family)
             for family, _ in PANELS}
    expected_dates = [f"{year:04d}-{month:02d}" for year in range(2007, 2026)
                      for month in range(1, 13) if (year, month) >= (2007, 12)]
    if any(endpoints != expected_dates for endpoints in dates.values()):
        raise ValueError("Expected 217 matched monthly endpoints from December 2007 to December 2025.")

    pairs = {}
    with (ROOT / "mechanism/component_accounting.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["id"] not in windows:
                continue
            k = int(row["k"])
            key = (row["id"], k)
            if key in pairs or k not in ORDERS:
                raise ValueError(f"Duplicate or unexpected component {key}.")
            values = []
            for method in ("raw", "white"):
                numerator = int(row[f"{method}_tail_numerator"])
                probability = float(row[f"{method}_component_p"])
                if not 1 <= numerator <= 1000 or probability != numerator / 1000:
                    raise ValueError(f"Inconsistent add-one upper-tail probability for {key}, {method}.")
                values.append(probability)
            pairs[key] = tuple(values)
    if len(pairs) != len(ORDERS) * len(windows):
        raise ValueError("Incomplete component data.")
    return {
        (family, k): np.array([pairs[window, k] for window, (panel, _) in windows.items()
                               if panel == family])
        for family, _ in PANELS for k in ORDERS
    }


def build():
    pairs = read_paired_probabilities()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.14, 2.64), sharey=True)
    fig.subplots_adjust(left=.126, right=.984, top=.835, bottom=.27, wspace=.18)
    for ax, (family, title) in zip(axes, PANELS):
        ax.set_xlim(-.46, 2.46)
        ax.set_ylim(-2.46, 1.14)
        ax.set_yticks([-2, -1, 0, 1])
        for level in (-2, -1, 1):
            ax.axhline(level, color="#e1e4e6", lw=.56, zorder=0)
        ax.axhline(0, color="#484848", dashes=(3.5, 2.5), lw=.85, zorder=1)
        ax.set_title(title, loc="left", fontsize=9.3, fontweight="semibold", pad=6.8)
        ax.spines["bottom"].set_color("#8b8b8b")
        ax.spines["bottom"].set_linewidth(.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=8.1)
        ax.tick_params(axis="x", length=0, pad=4, labelsize=8.3)
        labels = []
        for x, k in enumerate(ORDERS):
            raw, white = pairs[family, k].T
            log_ratios = np.log(white / raw)
            lower, median, upper = np.quantile(log_ratios, [.25, .5, .75])
            ax.errorbar(x, median, yerr=[[median - lower], [upper - median]],
                        fmt="o", color="#244e64", markeredgecolor="white",
                        markeredgewidth=.7, markersize=6.3, ecolor="#244e64",
                        elinewidth=1.25, zorder=3)
            ax.hlines([lower, upper], x - .068, x + .068, color="#244e64", lw=1.1,
                      zorder=2)
            labels.append(f"{k}\n({np.count_nonzero(white < raw)})")
        ax.set_xticks(range(3), labels=labels)
    axes[0].set_ylabel("Log ratio of component $p$-values", labelpad=3, fontsize=8.5)
    fig.text(.55, .047, "Candidate order $k$  (windows with a lower $p$-value after whitening)",
             ha="center", fontsize=8.0)
    fig.savefig(ROOT / "figures/order_changes.pdf",
                metadata={"Title": "Paired changes in empirical component probabilities",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    build()
