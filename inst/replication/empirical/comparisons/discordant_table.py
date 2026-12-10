"""Build Table 5 from the paired monthly decisions."""
import csv
from statistics import median


def write_discordant_table(out, panels):
    dest = out / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    tex = [r"\begin{tabular}{llrrcccr}", r"\toprule",
           r"Sort & Test rejecting & $n$ & High--low $\alpha$ & $k=5$ & $k=25$ & $k=50$ & Whitened max \\",
           r"\midrule"]
    fields = ["sort", "rejecting_test", "windows", "high_low_bp",
              "raw_p5", "white_p5", "raw_p25", "white_p25", "raw_p50", "white_p50", "whitened_max_reject"]
    for family, label in (("SizeInv100_EW", "Investment"), ("SizeOP100_EW", "Profitability")):
        for method, flag in (("WadaL", True), ("adaL", False)):
            selected = [w for w in panels[family] if w["wadal"] == flag and w["adal"] != flag]
            if not selected:
                continue
            bp = median(w["ff5"] for w in selected)
            shifts = [median(w[f"{side}_p{k}"] for w in selected)
                      for k in (5, 25, 50) for side in ("raw", "white")]
            n_max = sum(w["maximum"] for w in selected)
            rows.append([label, method, len(selected), bp, *shifts, n_max])
            tails = [rf"\({a:.4f}\to{b:.4f}\)" for a, b in zip(shifts[::2], shifts[1::2])]
            tex.append(" & ".join([label, method, str(len(selected)), f"{bp:.2f}", *tails, str(n_max)]) + r" \\")
    with (dest / "discordant_orders.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    (dest / "discordant_orders.tex").write_text("\n".join(tex) + "\n")
