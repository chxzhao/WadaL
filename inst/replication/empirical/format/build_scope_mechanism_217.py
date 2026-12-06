"""Generate the December scope table and the 180-month FF5 mechanism table."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import os
ROOT = Path(os.environ["WADAL_EMPIRICAL_OUTPUT"])
TABLES = ROOT / "tables"
PANELS = (
    ("SizeInv100_EW", "Size--investment", "Equal"),
    ("SizeInv100_VW", "Size--investment", "Value"),
    ("SizeOP100_EW", "Size--profitability", "Equal"),
    ("SizeOP100_VW", "Size--profitability", "Value"),
    ("Industry49_VW", "Industry", "Value"),
    ("Characteristic100_VW", "Characteristic sorts", "Value"),
)
ORDERS = (5, 25, 50)
HORIZONS = (120, 180, 240)


def read(filename):
    with (ROOT / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def tex_row(cells):
    return " & ".join(map(str, cells)) + r" \\"


def scope_table(market):
    cells = defaultdict(list)
    for window in market:
        if "annual_common_1993" in json.loads(window["roles"]):
            key = window["family"], window["model"], int(window["T"])
            cells[key].append(window)
    assert len(cells) == 36
    denominators = {}
    output = []
    for family, name, weight in PANELS:
        counts = []
        sizes = set()
        for model in ("FF3", "FF5"):
            for horizon in HORIZONS:
                windows = cells[family, model, horizon]
                endpoints = sorted(w["end_date"] for w in windows)
                start_year = 1993 + horizon // 12 - 1
                assert endpoints == [f"{year}-12" for year in range(start_year, 2026)]
                assert all(w["start_date"] >= "1993-01" for w in windows)
                denominators[horizon] = len(windows)
                sizes.update(int(w["N"]) for w in windows)
                a, w = (sum(float(row[col]) < .05 for row in windows)
                        for col in ("adaL_E", "WadaL_E"))
                counts.append(f"{a}, {w}")
        assert len(sizes) == 1
        output.append(tex_row([name, weight, sizes.pop(), *counts]))
    columns = [f"{t} ({denominators[t]})" for t in HORIZONS]
    return "\n".join([
        r"\begin{table}[H]\centering\small",
        r"\caption{Year-end rejections across six portfolio panels}\label{tab:scope}",
        r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llr*{6}{c}@{}}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{FF3} & \multicolumn{3}{c}{FF5} \\",
        r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
        tex_row(["Portfolio sort", "Weight", "$N$", *columns, *columns]),
        r"\midrule", *output, r"\bottomrule", r"\end{tabular*}",
        r"\par\smallskip\raggedright\footnotesize",
        r"\textit{Notes.} Each entry gives the rejection counts ($p<0.05$) for adaL and WadaL, respectively. "
        r"Column headings give the window length in months and the number of December endpoints "
        r"in parentheses. Windows start in January 1993 or later and end by December 2025. "
        r"The characteristic panel combines four sets of 25 portfolios sorted by size and "
        r"book-to-market, profitability, investment or momentum.",
        r"\end{table}", "",
    ])


def cauchy_term(record, prefix, epsilon):
    p = int(record[prefix + "_tail_numerator"]) / 1000
    assert p == float(record[prefix + "_component_p"])
    clipped = min(1 - epsilon, max(epsilon, p))
    return math.tan(math.pi * (.5 - clipped)) / len(ORDERS)


def mechanism_table(market, components):
    cells = {(r["id"], int(r["k"])): r for r in components}
    assert len(cells) == len(components)
    directions = [[], [], []]
    paired = []
    explanatory_counts = {}
    for family, name in (("SizeInv100_EW", "Investment"), ("SizeOP100_EW", "Profitability")):
        monthly = [w for w in market if w["family"] == family and w["model"] == "FF5"
                   and int(w["T"]) == 180 and "primary_monthly" in json.loads(w["roles"])]
        assert len({w["end_date"] for w in monthly}) == len(monthly) == 217
        assert all((w["N"], w["B"]) == ("100", "999") for w in monthly)
        grid = [[cells[w["id"], k] for k in ORDERS] for w in monthly]
        for records in zip(*grid):
            directions[0].append(sum(float(r["white_observed"]) < float(r["raw_observed"]) for r in records))
            directions[1].append(sum(float(r["white_cutoff"]) < float(r["raw_cutoff"]) for r in records))
            directions[2].append(sum(float(r["white_observed"]) / float(r["white_cutoff"])
                                     > float(r["raw_observed"]) / float(r["raw_cutoff"]) for r in records))
        counts, winners, maxima = Counter(), defaultdict(Counter), Counter()
        matching = 0
        for window, records in zip(monthly, grid):
            # Reconstruct both probabilities using the three clipped, equally weighted terms.
            terms = []
            pvalues = []
            for prefix, column in (("raw", "adaL_E"), ("white", "WadaL_E")):
                terms.append([cauchy_term(r, prefix, 1 / 280) for r in records])
                pvalue = .5 - math.atan(sum(terms[-1])) / math.pi
                assert abs(pvalue - float(window[column])) < 2e-12
                pvalues.append(pvalue)
            ada, white = (p < .05 for p in pvalues)
            if ada == white:
                continue
            group = "WadaL" if white else "adaL"
            sign = 1 if white else -1
            changes = [sign * (w - a) for a, w in zip(*terms)]
            first = max(changes)
            assert first > 0
            winners[group][ORDERS[changes.index(first)]] += 1
            counts[group] += 1
            maxima[group] += float(window["WMAX_GL_wild"]) < .05
            if name == "Investment" and white:
                matching += all(int(r["white_tail_numerator"]) < int(r["raw_tail_numerator"]) for r in records[1:])
            if name == "Profitability" and ada:
                matching += all(int(r["white_tail_numerator"]) > int(r["raw_tail_numerator"]) for r in records)
        explanatory_counts[name] = (matching, counts["WadaL" if name == "Investment" else "adaL"])
        for group in ("WadaL", "adaL"):
            n = counts[group]
            if n:
                assert sum(winners[group].values()) == n
                paired.append(tex_row([name, group, n, *(winners[group][k] for k in ORDERS),
                                       maxima[group], n - maxima[group]]))
    def extent(name):
        match, total = explanatory_counts[name]
        return f"all {total}" if match == total else f"{match} of {total}"
    metric_names = ("Observed sum falls", "Bootstrap cutoff falls", "Sum-to-cutoff ratio rises")
    changes = [tex_row([name, *numbers]) for name, numbers in zip(metric_names, directions)]
    return "\n".join([
        r"\begin{table}[H]\centering\small",
        r"\caption{Ordered sums and discordant joint decisions in the 180-month FF5 windows}\label{tab:mechanism}",
        r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabularx}{\linewidth}{@{}l*{6}{>{\centering\arraybackslash}X}@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textit{Panel A. Within-window changes after whitening (217 windows per sort)}}\\",
        r" & \multicolumn{3}{c}{Investment} & \multicolumn{3}{c}{Profitability}\\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        tex_row(["Aggregation order", *ORDERS, *ORDERS]),
        r"\midrule", *changes, r"\end{tabularx}\par\medskip",
        r"\begin{tabularx}{\linewidth}{@{}llr*{3}{>{\centering\arraybackslash}X}rr@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\textit{Panel B. Discordant decisions and the largest change in the Cauchy statistic}}\\",
        r" & & & \multicolumn{3}{c}{Order contributing most} & \multicolumn{2}{c}{Whitened maximum}\\",
        r"\cmidrule(lr){4-6}\cmidrule(l){7-8}",
        tex_row(["Portfolio sort", "Test rejecting", "Windows", *ORDERS, "Reject", "Do not reject"]),
        r"\midrule", *paired, r"\bottomrule", r"\end{tabularx}",
        r"\par\smallskip\raggedright\footnotesize",
        r"\textit{Notes.} Panel A compares WadaL with adaL in the same window. The cutoff is the "
        r"951st smallest of 999 bootstrap sums for the given order and test. Panel B assigns each "
        r"window to the order with the largest increase (WadaL rejects) or decrease (adaL rejects) "
        r"in its equally weighted Cauchy term after whitening, using the boundary-adjusted probabilities. "
        r"The maximum test uses the largest squared score with the same whitening matrix and bootstrap draws as WadaL. "
        f"After whitening, the empirical probabilities at orders 25 and 50 fall in {extent('Investment')} WadaL-only investment "
        f"windows. All three probabilities rise in {extent('Profitability')} adaL-only profitability windows.",
        r"\end{table}", "",
    ])


if __name__ == "__main__":
    market = read("results/combined/market_pvalues.csv")
    (TABLES / "scope_217.tex").write_text(scope_table(market))
    data = read("mechanism/component_accounting.csv")
    (TABLES / "mechanism_217.tex").write_text(mechanism_table(market, data))
