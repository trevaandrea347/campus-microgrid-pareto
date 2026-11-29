"""
make_dispatch_figures.py — BESS dispatch at the MOPSO fuzzy best compromise,
and the α-comparison of exact f1–f4 fronts.

    python make_dispatch_figures.py --data DATA --jepx spot_2024.csv --results results --out figs
"""
import argparse, json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_io import load_demand, load_pv, load_jepx

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "lines.linewidth": 1.4, "figure.dpi": 100, "savefig.dpi": 300, "axes.formatter.useoffset": False})
# figures are drawn at their printed size (7.2 in = full text width) so that
# 8.5–9.5 pt labels stay 8.5–9.5 pt in the PDF
SEASONS = [("Winter", "20240110", "20240120"), ("Spring", "20240410", "20240420"),
           ("Summer", "20240710", "20240720"), ("Autumn", "20241010", "20241020")]
LAB = {"20240110": "10 Jan (WD)", "20240120": "20 Jan (WE)", "20240410": "10 Apr (WD)",
       "20240420": "20 Apr (WE)", "20240710": "10 Jul (WD)", "20240720": "20 Jul (WE)",
       "20241010": "10 Oct (WD)", "20241020": "20 Oct (WE)"}


def dispatch(ax, PL, PV, s, lam, E_CAP=100_000.0):
    h = np.arange(24)
    batt = (np.array(s["c"]) - np.array(s["g"])) / 1e3
    ax.bar(h, batt, color=np.where(batt >= 0, "#16a34a", "#9333ea"), alpha=0.75, width=0.8,
           label="BESS (+ charge / − discharge)")
    ax.plot(h, PV / 1e3, color="#f59e0b", lw=2.2, label="PV")
    ax.plot(h, PL / 1e3, color="k", lw=2.0, label="Load")
    ax.plot(h, np.array(s["P_buy"]) / 1e3, color="#dc2626", lw=1.8, ls="--", label="Grid import")
    ax.plot(h, (np.array(s["P_sell_PV"]) + np.array(s["P_sell_BESS"])) / 1e3, color="#2563eb",
            lw=1.8, ls="--", label="Grid export")
    ax.set_xlabel("Hour"); ax.set_ylabel("Power (MW)"); ax.set_xticks(range(0, 24, 3))
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    e = np.array(s["e"]) / E_CAP * 100
    ax2.plot(np.arange(25) - 0.5, e, color="#0891b2", lw=2, marker=".", label="SOC")
    ax2.set_ylim(0, 100); ax2.set_ylabel("SOC (%)")
    if lam is not None:
        ax3 = ax.twinx(); ax3.spines.right.set_position(("axes", 1.10))
        ax3.step(h, lam, where="mid", color="grey", lw=1.2, alpha=0.8, label="JEPX")
        ax3.set_ylabel("JEPX (¥/kWh)", color="grey"); ax3.tick_params(axis="y", colors="grey")
    return ax2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--jepx", required=True)
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="figs")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); J = load_jepx(a.jepx)
    for pair, t, al in [("f1-f4", "T2", 200), ("f1-f4", "T1", 200), ("f2-f3", "T1", 200), ("f1-f4", "T2", 1000), ("f2-f3", "T1", 1000)]:
        for season, wd, we in SEASONS:
            fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.6))
            for ax, d in zip(axs, (wd, we)):
                r = json.load(open(f"{a.results}/mopso_{pair}_{d}_{al}_{t}_s{a.seed}.json"))
                PL = load_demand(os.path.join(a.data, "demand"), d); PV = load_pv(a.data, d, al)
                F = r["F"][r["fb"]]
                ax2 = dispatch(ax, PL, PV, r["sched_fb"], J[d] if t == "T2" else None)
                if pair == "f1-f4":
                    sub = f"$f_1$ = {F[0]:.3f}, $f_4$ = {F[3]/1e3:,.0f} k¥"
                else:
                    sub = f"$f_2$ = {F[1]/1e3:.1f} MWh, $f_3$ = {F[2]/1e3:.1f} MWh"
                ax.set_title(f"{LAB[d]}: {sub}")
            h1, l1 = axs[0].get_legend_handles_labels()
            extra_h = [plt.Line2D([], [], color="#0891b2", lw=2)]; extra_l = ["SOC"]
            if t == "T2":
                extra_h.append(plt.Line2D([], [], color="grey", lw=1.2)); extra_l.append("JEPX price")
            fig.legend(h1 + extra_h, l1 + extra_l,
                       loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
            tt = "Tariff 2" if t == "T2" else "price-independent"
            p = pair.replace("-", "–").replace("f1", "$f_1$").replace("f4", "$f_4$").replace("f2", "$f_2$").replace("f3", "$f_3$")
            pass  # fig.suptitle(f"{season}: dispatch at {p} fuzzy best, {tt}, α = {al:,}")
            fig.tight_layout(rect=(0, 0.09, 1, 1))
            fig.savefig(f"{a.out}/dispatch_{pair.replace('-', '')}_{t}_a{al}_{season.lower()}.png")
            plt.close(fig)
    # α comparison of exact f1–f4 fronts: rows = tariff, columns = two days
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
    for row, t in enumerate(["T1", "T2"]):
        for ax, d in zip(axs[row], ["20240420", "20240710"]):
            for al, col in [(200, "#1f5fa8"), (500, "#c2410c"), (1000, "#15803d")]:
                P = np.array(json.load(open(f"{a.results}/lp_front_f1-f4_{d}_{al}_{t}.json"))["front"])
                ax.plot(P[:, 0], P[:, 1] / 1e3, "-o", ms=2.5, color=col, label=f"α = {al:,}")
            ax.set_title(f"Tariff {t[1]}: {LAB[d]}"); ax.set_xlabel("$f_1$ (–)"); ax.set_ylabel("$f_4$ (k¥)")
            ax.grid(alpha=0.3)
    axs[0][0].legend(); fig.tight_layout(); fig.savefig(f"{a.out}/alpha_fronts_f1f4.png"); plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
