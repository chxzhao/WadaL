"""Plot FF5 combined p-values at every common 180-month window endpoint."""
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import os
ROOT = Path(os.environ["WADAL_EMPIRICAL_OUTPUT"])
PANELS = (
    ("SizeInv100_EW", "A.  Size and investment"),
    ("SizeOP100_EW", "B.  Size and profitability"),
)
BLUE = "#255D7C"
ORANGE = "#A34C23"
DASH = (0, (4, 2))
DOT = (0, (1, 2))
LEVELS = (0.005, 0.01, 0.05, 0.20, 0.50)


def read_series():
    with (ROOT / "results/combined/market_pvalues.csv").open(newline="") as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["model"] == "FF5" and int(row["T"]) == 180
            and "primary_monthly" in json.loads(row["roles"])
        ]
    series = []
    for family, title in PANELS:
        panel = sorted(
            (row for row in rows if row["family"] == family),
            key=lambda row: row["end_date"],
        )
        dates = [datetime.strptime(row["end_date"], "%Y-%m") for row in panel]
        months = [date.year * 12 + date.month for date in dates]
        if len(months) != 217 or any(b != a + 1 for a, b in zip(months, months[1:])):
            raise ValueError(f"Incomplete monthly window endpoints for {family}.")
        adal = [float(row["adaL_E"]) for row in panel]
        wadal = [float(row["WadaL_E"]) for row in panel]
        if not all(0 < p <= 1 for p in adal + wadal):
            raise ValueError(f"Invalid empirical combined p-value for {family}.")
        series.append((title, dates, adal, wadal))
    if series[0][1] != series[1][1]:
        raise ValueError("The portfolio panels have different window endpoints.")
    return series


def build():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 5.5), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.975, top=0.86, bottom=0.17, hspace=0.48)
    for ax, (title, dates, adal, wadal) in zip(axes, read_series()):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(LEVELS))
        ax.yaxis.set_major_formatter(FixedFormatter(["0.005", "0.01", "0.05", "0.20", "0.50"]))
        ax.yaxis.set_minor_locator(NullLocator())
        for level in LEVELS:
            if level != 0.05:
                ax.axhline(level, color="#e1e4e7", lw=0.55, zorder=0)
        ax.axhline(0.05, color="#505050", ls=DOT, lw=1.25, zorder=1)
        ax.plot(dates, adal, color=BLUE, ls=DASH, lw=1.12, zorder=3)
        ax.plot(dates, wadal, color=ORANGE, lw=1.1, zorder=2)
        ax.set_ylim(0.003, 0.65)
        ax.set_xlim(dates[0], dates[-1])
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=6)
        ax.tick_params(axis="y", length=0, pad=5, labelsize=8)
        ax.spines["bottom"].set_color("#9ca2a5")
        ax.tick_params(axis="x", width=0.6, length=3, color="#7c8388", labelsize=8)
        ax.set_ylabel("Combined $p$-value", fontsize=9)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("End of the 180-month estimation window", labelpad=6, fontsize=9)
    fig.legend(
        [Line2D([], [], color=BLUE, ls=DASH, lw=1.6),
         Line2D([], [], color=ORANGE, lw=1.6),
         Line2D([], [], color="#505050", ls=DOT, lw=1.3)],
        ["adaL", "WadaL", "5% threshold"], ncol=3, frameon=False, loc="upper center",
        bbox_to_anchor=(0.54, 0.984), handlelength=3,
    )
    fig.text(
        0.105, 0.044,
        "FF5, 100 equally weighted portfolios per panel. The vertical axis is logarithmic.",
        fontsize=8, color="#42474a",
    )
    fig.savefig(ROOT / "figures/rolling_ff5.pdf", dpi=180, facecolor="white",
                metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    build()
