"""Build the diagnostic and sensitivity tables from frozen window-level records."""
import csv
import json
from pathlib import Path
from statistics import median

import os
ROOT = Path(os.environ["WADAL_EMPIRICAL_OUTPUT"])
PANELS = {"SizeInv100_EW": "Investment", "SizeOP100_EW": "Profitability"}
METHODS = ("adaL", "WadaL")
END_ROW = r" \\"


def records(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(name):
    rows = records(name)
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows)
    return result


def rejects(probability):
    return float(probability) < .05


def main_windows(market, family):
    return [r for r in market.values() if r["family"] == family
            and r["model"] == "FF5" and r["T"] == "180"
            and "primary_monthly" in json.loads(r["roles"])]


def table_row(cells):
    return " & ".join(map(str, cells)) + END_ROW


def save(name, template, **sections):
    for field, value in sections.items():
        template = template.replace("@" + field + "@", value)
    (ROOT / "tables" / name).write_text(template.strip() + "\n")


def diagnostics(market):
    residuals = indexed("diagnostics/residual_boot_windows.csv")
    loadings = indexed("diagnostics/loading_wild_windows.csv")
    diagnostic_rows = [[r"Portmanteau $Q(12)$"], [r"ARCH$(6)$"], ["Midpoint loading shift"]]
    loading_groups = [["Flagged"], ["Unflagged"]]
    for family in PANELS:
        windows = main_windows(market, family)
        assert len(windows) == 217
        assets = {"lb12": [], "arch6": [], "loading": []}
        flagged_counts = dict.fromkeys(assets, 0)
        decisions = {True: [], False: []}
        for row in windows:
            resid = residuals[row["id"]]
            loading = loadings[row["id"]]
            assert (resid["B_D"], loading["B"], row["N"]) == ("199", "999", "100")
            for key in ("lb12", "arch6"):
                flags = int(resid[key + "_flagged_assets"])
                assets[key].append(100 * flags / int(resid["N"]))
                global_reject = rejects(resid[key + "_global_p"])
                assert global_reject == (flags > 0)
                flagged_counts[key] += global_reject
            flags = int(loading["max_adjusted_flagged_assets"])
            assets["loading"].append(100 * flags / int(loading["N"]))
            global_reject = rejects(loading["global_p"])
            assert global_reject == (flags > 0)
            flagged_counts["loading"] += global_reject
            decisions[global_reject].append(tuple(rejects(row[m + "_E"]) for m in METHODS))

        for dest, key in zip(diagnostic_rows, assets):
            dest.extend([f"{median(assets[key]):.0f}", f"{flagged_counts[key]}/{len(windows)}"])
        for dest, flagged in zip(loading_groups, (True, False)):
            states = decisions[flagged]
            dest.extend([f"{states.count((False, True))}/{len(states)}",
                         f"{states.count((True, False))}/{len(states)}"])

    save("diagnostics_217.tex", DIAGNOSTICS,
         DIAGNOSTICS="\n".join(map(table_row, diagnostic_rows)),
         GROUPS="\n".join(map(table_row, loading_groups)))


def robustness(market):
    refined = records("results/combined/annual_refine_pvalues.csv")
    assert len(refined) == len({r["id"] for r in refined}) == 228
    for row in refined:
        base = market[row["id"]]
        assert base["seed"] == row["seed"] and (base["B"], row["B"]) == ("999", "1999")
        assert "primary_monthly" in json.loads(base["roles"]) and row["end_date"].endswith("-12")
    changes = []
    subsets = [("All 12 specifications", refined)]
    for family, label in PANELS.items():
        subset = [r for r in refined if (r["family"], r["model"], r["T"]) == (family, "FF5", "180")]
        assert len(subset) == 19
        subsets.append((label + r", FF5, $T=180$", subset))
    for label, subset in subsets:
        counts = [sum(rejects(r[m + "_E"]) != rejects(market[r["id"]][m + "_E"])
                      for r in subset) for m in METHODS]
        changes.append(table_row([label, len(subset), *counts]))

    grid = records("sensitivity/comparison_matrix.csv")
    assert len(grid) == len({r["id"] for r in grid}) == 36
    for r in grid:
        assert abs(float(r["WadaL_p_c1.5"]) - float(market[r["id"]]["WadaL_E"])) < 1e-10
    penalties = ["WadaL_p_c" + c for c in ("1", "1.5", "2")]
    counts = [sum(rejects(r[c]) for r in grid) for c in penalties]
    last = next(r for r in grid if r["family"] == "SizeInv100_EW" and r["model"] == "FF5"
                and r["T"] == "180" and r["end_date"] == "2025-12")

    rows = records("dependent_multiplier/windows.csv")
    combined_rows = []
    match_years = []
    for family, label in PANELS.items():
        period = [r for r in rows if r["family"] == family]
        assert sorted(r["end_date"] for r in period) == [f"{y}-12" for y in range(2007, 2026)]
        decisions = {}
        for r in period:
            for m in METHODS:
                assert abs(float(r[m + "_baseline"]) - float(market[r["id"]][m + "_E"])) < 1e-10
        for scheme in ("baseline", "dependent"):
            decisions[scheme] = {
                m: {r["end_date"][:4] for r in period if rejects(r[m + "_" + scheme])} for m in METHODS
            }
        if label == "Investment":
            initial = decisions["baseline"]["WadaL"] - decisions["baseline"]["adaL"]
            final = decisions["dependent"]["WadaL"] - decisions["dependent"]["adaL"]
            match_years = sorted(initial & final)
            comparisons = [("WadaL only", initial, final)]
        else:
            comparisons = [(m, decisions["baseline"][m], decisions["dependent"][m]) for m in METHODS]
        for name, initial, final in comparisons:
            additions = ", ".join(sorted(final - initial)) or "---"
            removals = ", ".join(sorted(initial - final)) or "---"
            combined_rows.append(table_row([label + ", " + name, len(initial), len(final), additions, removals]))

    save("robustness_217.tex", ROBUSTNESS,
         CHANGES="\n".join(changes),
         PENALTY_COUNTS=table_row(["WadaL rejections (36 windows)", *counts]),
         PENALTY_EXAMPLE=table_row([r"Dec.\ 2025 investment $p$-value", *(f"{float(last[c]):.4f}" for c in penalties)]),
         BLOCKS="\n".join(combined_rows), YEARS=(", ".join(match_years[:-1]) + " and " + match_years[-1] if len(match_years) > 1 else next(iter(match_years), "no year")))


DIAGNOSTICS = r"""
\begin{table}[H]
\centering
\caption{Residual dynamics and loading stability in the 180-month FF5 windows}
\label{tab:diagnostics}
\begin{minipage}{\linewidth}\centering\small
\renewcommand{\arraystretch}{1.08}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Investment} & \multicolumn{2}{c}{Profitability}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
\multicolumn{5}{@{}l}{\textit{Panel A. Diagnostic rejections}}\\
Diagnostic & Assets (\%) & Windows & Assets (\%) & Windows\\
\midrule
@DIAGNOSTICS@
\addlinespace[.7ex]
\multicolumn{5}{@{}l}{\textit{Panel B. Joint alpha tests by loading-stability decision}}\\
Loading shift & WadaL only & adaL only & WadaL only & adaL only\\
\midrule
@GROUPS@
\bottomrule
\end{tabular*}
\par\smallskip\raggedright\footnotesize
\textit{Notes.} Each sort contains 100 equally weighted portfolios. Panel A gives the median share of flagged assets across windows and the fraction of windows with at least one flag. The portmanteau and ARCH tests \citep{LjungBox1978,Engle1982} use 199 whole-residual-row draws under the iid-error reference. The loading test allows a midpoint intercept change and uses 999 restricted wild draws \citep{DavidsonFlachaire2008}. Each diagnostic uses a cross-asset maximum and a 5\% threshold. Panel B gives the number of windows in which only the indicated adaptive test rejects, over the number of windows in that loading group.
\end{minipage}
\end{table}
"""


ROBUSTNESS = r"""
\begin{table}[H]
\centering
\caption{Sensitivity to the number of draws, whitening penalty and date multipliers}
\label{tab:robustness}
\begin{minipage}{\linewidth}\centering\small
\renewcommand{\arraystretch}{1.05}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
\multicolumn{4}{@{}l}{\textit{Panel A. Decisions changed when increasing bootstrap draws from 999 to 1,999}}\\
December endpoints & Windows & adaL & WadaL\\
\midrule
@CHANGES@
\bottomrule
\end{tabular*}
\par\medskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
\multicolumn{4}{@{}l}{\textit{Panel B. Graphical-lasso penalty multiplier}}\\
 & $c=1$ & $c=1.5$ & $c=2$\\
\midrule
@PENALTY_COUNTS@
@PENALTY_EXAMPLE@
\bottomrule
\end{tabular*}
\par\medskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrll@{}}
\toprule
\multicolumn{5}{@{}l}{\textit{Panel C. Independent and six-month block signs at 19 common December endpoints}}\\
Decision & Independent & Block & Years added & Years removed\\
\midrule
@BLOCKS@
\bottomrule
\end{tabular*}
\par\smallskip\raggedright\footnotesize
\textit{Notes.} Panel A matches windows and seeds across draw counts. Panel B uses the first, middle and last windows in each of the 12 specifications, with $\lambda=c\sqrt{\log N/T}$ and 999 common draws. The December 2025 example is the 180-month FF5 investment window. Panel C compares 19 December endpoints for both 180-month FF5 sorts. Each draw uses a random offset and one sign per six-month block \citep{Shao2010}. The profitability rows count all rejections by each test. The investment row counts WadaL rejections when adaL does not reject, occurring under both schemes in @YEARS@.
\end{minipage}
\end{table}
"""


if __name__ == "__main__":
    market = indexed("results/combined/market_pvalues.csv")
    diagnostics(market)
    robustness(market)
