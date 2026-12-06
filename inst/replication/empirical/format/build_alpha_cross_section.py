"""Draw Figure 1 from the frozen FF5 return and factor files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


import os
ROOT = Path(os.environ["WADAL_EMPIRICAL_OUTPUT"])
PANELS = (
    ("SizeInv100_EW", "INV", "A.  Size and investment", "Investment decile"),
    ("SizeOP100_EW", "OP", "B.  Size and profitability", "Operating profitability decile"),
)
WINDOW = 180
MONTHS = np.arange("1993-01", "2026-01", dtype="datetime64[M]").astype(str)


def portfolio_names(characteristic):
    """French Library column order, with distinct names for the four corners."""
    names = np.array([[f"ME{s} {characteristic}{c}" for c in range(1, 11)]
                      for s in range(1, 11)], dtype="U16")
    for s, size in [(0, "SMALL"), (9, "BIG")]:
        names[s, 0] = f"{size} Lo{characteristic}"
        names[s, 9] = f"{size} Hi{characteristic}"
    return names.ravel()


def fit_panel(archive, characteristic):
    with np.load(archive, allow_pickle=False) as data:
        dates = data["dates"].astype(str)
        keep = (dates >= MONTHS[0]) & (dates <= MONTHS[-1])
        np.testing.assert_array_equal(dates[keep], MONTHS)
        np.testing.assert_array_equal(data["assets"], portfolio_names(characteristic))
        excess = data["Y5"][keep]
        np.testing.assert_allclose(excess, data["returns"][keep] - data["RF5"][keep, None])
        design = np.column_stack((np.ones(len(MONTHS)), data["F5"][keep]))

    intercepts = []
    for start in range(len(MONTHS) - WINDOW + 1):
        window = slice(start, start + WINDOW)
        coefficients, _, rank, _ = np.linalg.lstsq(design[window], excess[window], rcond=None)
        if rank != design.shape[1]:
            raise ValueError(f"Rank-deficient FF5 regression in {MONTHS[start]}.")
        intercepts.append(10_000 * coefficients[0].reshape(10, 10))
    return np.asarray(intercepts)


def build_cells(root, dest):
    with dest.open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(["family", "size_decile", "characteristic_decile", "windows",
                      "median_monthly_ff5_alpha_bps"])
        for family, characteristic, _, _ in PANELS:
            fitted = fit_panel(root / "data" / f"{family}.npz",
                               characteristic)
            median = np.median(fitted, axis=0)
            for (s, c), value in np.ndenumerate(median):
                out.writerow([family, s + 1, c + 1, len(fitted), f"{value:.12f}"])
            diffs = fitted[:, :, -1] - fitted[:, :, 0]
            print(f"{family}: {len(fitted)} windows; "
                  f"{np.count_nonzero(np.median(diffs, axis=0) < 0)}/10 negative high-low medians; "
                  f"{np.count_nonzero(median[:, -1] < 0)}/10 negative high-decile medians; "
                  f"pooled high-low = {np.median(diffs.mean(axis=1)):.2f} bp/month")


def read_cells(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["family"], int(row["size_decile"]), int(row["characteristic_decile"]))
            for row in rows]
    expected = [(family, s, c) for family, _, _, _ in PANELS
                for s in range(1, 11) for c in range(1, 11)]
    if keys != expected or any(int(row["windows"]) != 217 for row in rows):
        raise ValueError("Expected 200 portfolio cells spanning the 217 monthly windows.")
    values = [float(row["median_monthly_ff5_alpha_bps"]) for row in rows]
    return np.reshape(values, (2, 10, 10))


def plot(matrices, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.14, 3.68))
    fig.subplots_adjust(left=.085, right=.988, top=.93, bottom=.25, wspace=.20)
    cmap = LinearSegmentedColormap.from_list(
        "pricing", ["#874617", "#d5a47d", "#f8f7f3", "#94b3c3", "#204e67"], N=257)
    norm = Normalize(-80, 80)
    if not np.isfinite(matrices).all() or np.max(np.abs(matrices)) > norm.vmax:
        raise ValueError("Cell median outside the shared color scale.")

    for ax, (_, _, title, xlabel), values in zip(axes, PANELS, matrices):
        img = ax.pcolormesh(np.arange(.5, 11), np.arange(.5, 11), values,
                            cmap=cmap, norm=norm, edgecolors="white", linewidth=.45)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=9.3, fontweight="semibold", pad=5)
        ax.set_xticks(range(1, 11))
        ax.set_yticks(range(1, 11))
        ax.set_xlabel(f"{xlabel} (low to high)", fontsize=8.1, labelpad=3.5)
        ax.tick_params(length=0, pad=2.1, labelsize=7.3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x, column in [(1, values[:, 0]), (10, values[:, -1])]:
            for size, value in enumerate(column, start=1):
                label = f"{value:+.1f}".replace("-", "−") if abs(value) >= .05 else "0.0"
                ink = "white" if abs(value) >= 58 else "#202020"
                ax.text(x, size, label, color=ink, ha="center", va="center",
                        fontsize=5.45, fontfamily="DejaVu Sans")
    axes[0].set_ylabel("Size decile (small to large)", fontsize=8.1, labelpad=3)
    cax = fig.add_axes((.292, .119, .474, .024))
    bar = fig.colorbar(img, cax=cax, orientation="horizontal", ticks=[-80, -40, 0, 40, 80])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7.4, length=2.3, width=.55, pad=2)
    bar.set_label("Median monthly FF5 alpha (basis points)", fontsize=8.1, labelpad=2)
    fig.savefig(out, metadata={"Title": "FF5 alphas across portfolio deciles",
                               "CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="LaTeX package root")
    parser.add_argument("--output-root", type=Path, help="Defaults to the LaTeX root")
    parser.add_argument("--from-csv", action="store_true",
                        help="Redraw from the packaged cell medians without refitting OLS")
    args = parser.parse_args()
    output = args.output_root or args.root
    dest = output / "mechanism/ff5_alpha_cross_section.csv"
    plot_path = output / "figures/ff5_alpha_cross_section.pdf"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    if args.from_csv:
        matrices = read_cells(args.root / "mechanism/ff5_alpha_cross_section.csv")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        build_cells(args.root, dest)
        matrices = read_cells(dest)
    plot(matrices, plot_path)


if __name__ == "__main__":
    main()
