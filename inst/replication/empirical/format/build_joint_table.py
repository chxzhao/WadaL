"""Build the joint pricing table by pairing OLS spreads and empirical tests by window."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

METHODS = [
    ("PY", "PY"), ("MAX", "MAX"), ("COM", "COM"), ("MAX2", "MAX2"),
    ("max-k", r"max-$k$"), ("adaL_E", "adaL"), ("WadaL_E", "WadaL"),
]


import os
ROOT = Path(os.environ["WADAL_EMPIRICAL_OUTPUT"])
PANELS = [
    ("SizeInv100_EW", "Size and investment"),
    ("SizeOP100_EW", "Size and profitability"),
]


def read_csv(relative_path):
    with (ROOT / relative_path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def build():
    market = [
        row for row in read_csv("results/combined/market_pvalues.csv")
        if "primary_monthly" in json.loads(row["roles"])
    ]
    spread_rows = read_csv("mechanism/window_economic_spreads.csv")
    spreads = {row["id"]: row for row in spread_rows}
    assert len(spreads) == len(spread_rows) == len(market)
    assert set(spreads) == {row["id"] for row in market}

    groups = defaultdict(list)
    for row in market:
        spread = spreads[row["id"]]
        assert all(row[field] == spread[field] for field in ("family", "model", "T"))
        groups[row["family"], row["model"], int(row["T"])].append(row)

    body = []
    assert len(groups) == 12
    for panel, (family, name) in zip("AB", PANELS):
        if panel == "B":
            body.append(r"\addlinespace[.6ex]")
        body.append(
            r"\multicolumn{14}{@{}l@{}}{\textit{Panel " + panel + ". " + name + r"}} \\*"
        )
        for model in ("FF3", "FF5"):
            for months in (120, 180, 240):
                observations = groups[family, model, months]
                n = len(observations)
                decisions = {}
                for key, _ in METHODS:
                    probabilities = [float(row[key]) for row in observations]
                    assert all(0 <= value <= 1 for value in probabilities)
                    rejects = [value < 0.05 for value in probabilities]
                    decisions[key] = rejects
                counts = [sum(decisions[key]) for key, _ in METHODS]
                most_rejections = max(counts)
                rates = []
                for count in counts:
                    rate = f"{100 * count / n:.1f}"
                    if count == most_rejections:
                        rate = rf"\textbf{{{rate}}}"
                    rates.append(rate)
                ada, white = decisions["adaL_E"], decisions["WadaL_E"]
                w_only = sum(w and not a for a, w in zip(ada, white))
                a_only = sum(a and not w for a, w in zip(ada, white))
                assert sum(white) - sum(ada) == w_only - a_only
                delta = 100 * (w_only - a_only) / n
                alpha = median(float(spreads[row["id"]]["characteristic_high_minus_low_bps"])
                               for row in observations)
                cells = [
                    model, str(months), str(n), f"${alpha:.2f}$",
                    *rates,
                    f"${delta:+.1f}$" if delta else "$0.0$",
                    str(w_only), str(a_only),
                ]
                body.append(" & ".join(cells) + r" \\")

    method_headings = " & ".join(label for _, label in METHODS)
    report = r"""\begin{table}[H]
\centering
\caption{Characteristic alpha spreads and rejection frequencies of seven joint tests}
\label{tab:primary-pricing}
\begin{minipage}{\textwidth}\centering
\fontsize{9.6}{11}\selectfont\setlength{\tabcolsep}{2.4pt}
\renewcommand{\arraystretch}{1.04}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{13}{r}@{}}
\toprule
 & & & High--low & \multicolumn{7}{c}{Rejection frequency (\%)} & \multicolumn{3}{c}{WadaL vs.\ adaL} \\
\cmidrule(lr){5-11}\cmidrule(l){12-14}
Model & $T$ & $n$ & $\widehat\alpha$ & METHOD_HEADINGS & $\Delta$ & W only & A only \\
\midrule
TABLE_ROWS
\bottomrule
\end{tabular*}
\par\smallskip\raggedright\footnotesize
\textit{Notes.} $n$ counts overlapping $T$-month windows. High--low $\widehat\alpha$ (bp/month) compares the top and bottom characteristic deciles within each size group, averages the ten differences, then takes the median across windows. Bold marks the highest rejection frequency at $p<0.05$, including ties. $\Delta$ is WadaL minus adaL in percentage points. W only counts windows where WadaL rejects and adaL does not. A only denotes the reverse.
\end{minipage}
\end{table}
"""
    report = report.replace("METHOD_HEADINGS", method_headings).replace("TABLE_ROWS", "\n".join(body))
    (ROOT / "tables/primary_pricing.tex").write_text(report)


if __name__ == "__main__":
    build()
