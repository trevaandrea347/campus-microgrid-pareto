"""
make_figures.py — Pareto-front figures: MOPSO archive (all seeds, light) and
the exact MILP ε-constraint front (line), per season, WD and WE side by side.

    python make_figures.py --results results --out figs
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "lines.linewidth": 1.4, "figure.dpi": 100, "savefig.dpi": 300,
                     "axes.formatter.useoffset": False})


def pad_degenerate(ax, dx=0.01, dy=10.0):
    """Single-point fronts: give the axes a sensible range so matplotlib does
    not fall back to offset/scientific tick labels that overlap the labels."""
    (x0, y0), (x1, y1) = ax.dataLim.get_points()
    if x1 - x0 < dx / 10:
        c = (x0 + x1) / 2; ax.set_xlim(c - dx, c + dx)
    if y1 - y0 < dy / 10:
        c = (y0 + y1) / 2; ax.set_ylim(c - dy, c + dy)
# figures are drawn at their printed size (7.2 in = full text width) so that
# 8.5–9.5 pt labels stay 8.5–9.5 pt in the PDF
SEASONS = [("Winter", "20240110", "20240120"), ("Spring", "20240410", "20240420"),
           ("Summer", "20240710", "20240720"), ("Autumn", "20241010", "20241020")]
LAB = {"20240110": "10 Jan (WD)", "20240120": "20 Jan (WE)", "20240410": "10 Apr (WD)",
       "20240420": "20 Apr (WE)", "20240710": "10 Jul (WD)", "20240720": "20 Jul (WE)",
       "20241010": "10 Oct (WD)", "20241020": "20 Oct (WE)"}
IDX = {"f1": 0, "f2": 1, "f3": 2, "f4": 3}
AX = {"f1": ("$f_1$ self-sufficiency (–)", 1.0), "f2": ("$f_2$ export (MWh)", 1e3),
      "f3": ("$f_3$ PV self-consumption (MWh)", 1e3), "f4": ("$f_4$ profit (k¥)", 1e3)}


def load(folder):
    d = defaultdict(list)
    for f in glob.glob(os.path.join(folder, "*.json")):
        r = json.load(open(f))
        if r["kind"] in ("mopso", "lp_front"):
            d[(r["kind"], "-".join(r["extra"]), r["day"], r["alpha"], r["tariff"])].append(r)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="figs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); D = load(a.results)
    combos = sorted({(k[1], k[3], k[4]) for k in D if k[0] == "mopso"})
    for pair, al, t in combos:
        pa, pb = pair.split("-")
        for season, wd, we in SEASONS:
            fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
            for ax, day, col in zip(axs, (wd, we), ("#1f5fa8", "#c2410c")):
                for i, r in enumerate(D.get(("mopso", pair, day, al, t), [])):
                    F = np.array(r["F"])
                    ax.scatter(F[:, IDX[pa]] / AX[pa][1], F[:, IDX[pb]] / AX[pb][1], s=7,
                               color=col, alpha=0.35, label="MOPSO archive (all seeds)" if i == 0 else None)
                    fb = F[r["fb"]]
                    ax.scatter(fb[IDX[pa]] / AX[pa][1], fb[IDX[pb]] / AX[pb][1], marker="*", s=90,
                               color="#facc15", edgecolor="k", zorder=5, label="Fuzzy best" if i == 0 else None)
                fr = D.get(("lp_front", pair, day, al, t), [])
                if fr and fr[0]["front"]:
                    P = np.array(fr[0]["front"])
                    ax.plot(P[:, 0] / AX[pa][1], P[:, 1] / AX[pb][1], "k-o", ms=2.5, lw=1.2,
                            label="Exact front (MILP)", zorder=4)
                pad_degenerate(ax, 0.01 if pa == "f1" else 1.0, 10.0 if pb == "f4" else 1.0)
                ax.set_xlabel(AX[pa][0]); ax.set_ylabel(AX[pb][0]); ax.set_title(LAB[day])
                ax.grid(alpha=0.3); ax.legend(loc="best", framealpha=0.85)
            tt = "price-independent" if pair == "f2-f3" else f"Tariff {t[1]}"
            pass  # fig.suptitle(f"{season}: ${pa[0]}_{pa[1]}$–${pb[0]}_{pb[1]}$, {tt}, α = {al:,}")
            fig.tight_layout()
            fn = os.path.join(a.out, f"pareto_{pa}{pb}_{t}_a{al}_{season.lower()}.png")
            fig.savefig(fn); plt.close(fig)
    # combined f1–f4 figure: rows = Tariff 1 / Tariff 2, columns = WD / WE
    for al in sorted({k[3] for k in D if k[0] == "mopso" and k[1] == "f1-f4"}):
        for season, wd, we in SEASONS:
            fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
            for row, t in enumerate(["T1", "T2"]):
                for ax, day, col in zip(axs[row], (wd, we), ("#1f5fa8", "#c2410c")):
                    for i, r in enumerate(D.get(("mopso", "f1-f4", day, al, t), [])):
                        F = np.array(r["F"])
                        ax.scatter(F[:, 0], F[:, 3] / 1e3, s=7, color=col, alpha=0.35,
                                   label="MOPSO archive (all seeds)" if i == 0 else None)
                        fb = F[r["fb"]]
                        ax.scatter(fb[0], fb[3] / 1e3, marker="*", s=90, color="#facc15",
                                   edgecolor="k", zorder=5, label="Fuzzy best" if i == 0 else None)
                    fr = D.get(("lp_front", "f1-f4", day, al, t), [])
                    if fr and fr[0]["front"]:
                        P = np.array(fr[0]["front"])
                        ax.plot(P[:, 0], P[:, 1] / 1e3, "k-o", ms=2.5, lw=1.2,
                                label="Exact front (MILP)", zorder=4)
                    pad_degenerate(ax)
                    ax.set_xlabel(AX["f1"][0]); ax.set_ylabel(AX["f4"][0])
                    ax.set_title(f"Tariff {t[1]}: {LAB[day]}"); ax.grid(alpha=0.3)
            h, l = axs[0][0].get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
            fig.tight_layout(rect=(0, 0.05, 1, 1))
            fig.savefig(os.path.join(a.out, f"pareto_f1f4_both_a{al}_{season.lower()}.png")); plt.close(fig)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
