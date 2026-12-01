"""make_si_figures.py — compact versions of the Pareto and dispatch figures for
the Supporting Information: drawn at their printed size (6.6 in wide) with
7.5–8 pt labels, so that four Pareto figures or three dispatch figures fit on
one A4 page without shrinking the text.
    python make_si_figures.py --data DATA --jepx spot_2024.csv --results results --out si_figs
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from data_io import load_demand, load_pv, load_jepx
from make_figures import load, SEASONS, LAB, IDX, AX, pad_degenerate

plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.1, "savefig.dpi": 300, "axes.formatter.useoffset": False})
W = 6.6
AX = {"f1": ("$f_1$ (–)", 1.0), "f2": ("$f_2$ (MWh)", 1e3), "f3": ("$f_3$ (MWh)", 1e3), "f4": ("$f_4$ (k¥)", 1e3)}


def pareto(D, out):
    combos = sorted({(k[1], k[3], k[4]) for k in D if k[0] == "mopso"})
    for pair, al, t in combos:
        pa, pb = pair.split("-")
        for season, wd, we in SEASONS:
            fig, axs = plt.subplots(1, 2, figsize=(W, 1.8))
            for ax, day, col in zip(axs, (wd, we), ("#1f5fa8", "#c2410c")):
                for i, r in enumerate(D.get(("mopso", pair, day, al, t), [])):
                    F = np.array(r["F"])
                    ax.scatter(F[:, IDX[pa]] / AX[pa][1], F[:, IDX[pb]] / AX[pb][1], s=4, color=col,
                               alpha=0.35, label="MOPSO archive (all seeds)" if i == 0 else None)
                    fb = F[r["fb"]]
                    ax.scatter(fb[IDX[pa]] / AX[pa][1], fb[IDX[pb]] / AX[pb][1], marker="*", s=45,
                               color="#facc15", edgecolor="k", lw=0.5, zorder=5,
                               label="Fuzzy best" if i == 0 else None)
                fr = D.get(("lp_front", pair, day, al, t), [])
                if fr and fr[0]["front"]:
                    P = np.array(fr[0]["front"])
                    ax.plot(P[:, 0] / AX[pa][1], P[:, 1] / AX[pb][1], "k-o", ms=1.8, lw=0.9,
                            label="Exact front (MILP)", zorder=4)
                pad_degenerate(ax, 0.01 if pa == "f1" else 1.0, 10.0 if pb == "f4" else 1.0)
                ax.set_xlabel(AX[pa][0]); ax.set_ylabel(AX[pb][0]); ax.set_title(LAB[day]); ax.grid(alpha=0.3)
            h, l = axs[0].get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
            fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5, h_pad=0.2)
            fig.savefig(os.path.join(out, f"pareto_{pa}{pb}_{t}_a{al}_{season.lower()}.png")); plt.close(fig)


def dispatch_panel(ax, PL, PV, s, lam, E_CAP=100_000.0):
    h = np.arange(24)
    batt = (np.array(s["c"]) - np.array(s["g"])) / 1e3
    ax.bar(h, batt, color=np.where(batt >= 0, "#16a34a", "#9333ea"), alpha=0.75, width=0.8,
           label="BESS (+ charge / − discharge)")
    ax.plot(h, PV / 1e3, color="#f59e0b", lw=1.6, label="PV")
    ax.plot(h, PL / 1e3, color="k", lw=1.4, label="Load")
    ax.plot(h, np.array(s["P_buy"]) / 1e3, color="#dc2626", lw=1.2, ls="--", label="Grid import")
    ax.plot(h, (np.array(s["P_sell_PV"]) + np.array(s["P_sell_BESS"])) / 1e3, color="#2563eb",
            lw=1.2, ls="--", label="Grid export")
    ax.set_xlabel("Hour"); ax.set_ylabel("Power (MW)"); ax.set_xticks(range(0, 24, 3)); ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(np.arange(25) - 0.5, np.array(s["e"]) / E_CAP * 100, color="#0891b2", lw=1.4, marker=".", ms=3)
    ax2.set_ylim(0, 100); ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:.0f}%"))
    if lam is not None:
        ax3 = ax.twinx(); ax3.spines.right.set_position(("axes", 1.2))
        ax3.step(h, lam, where="mid", color="grey", lw=1.0, alpha=0.8)
        ax3.set_ylabel("JEPX (¥/kWh)", color="grey", labelpad=1); ax3.tick_params(axis="y", colors="grey")


def dispatch(a, J, out):
    for pair, t, al in [("f1-f4", "T1", 200), ("f1-f4", "T2", 1000), ("f2-f3", "T1", 1000)]:
        for season, wd, we in SEASONS:
            fig, axs = plt.subplots(1, 2, figsize=(W, 2.5))
            for ax, d in zip(axs, (wd, we)):
                r = json.load(open(f"{a.results}/mopso_{pair}_{d}_{al}_{t}_s0.json"))
                PL = load_demand(os.path.join(a.data, "demand"), d); PV = load_pv(a.data, d, al)
                F = r["F"][r["fb"]]
                dispatch_panel(ax, PL, PV, r["sched_fb"], J[d] if t == "T2" else None)
                sub = (f"$f_1$={F[0]:.3f}, $f_4$={F[3]/1e3:,.0f} k¥" if pair == "f1-f4"
                       else f"$f_2$={F[1]/1e3:.1f}, $f_3$={F[2]/1e3:.1f} MWh")
                ax.set_title(f"{LAB[d]}: {sub}")
            h, l = axs[0].get_legend_handles_labels()
            h += [plt.Line2D([], [], color="#0891b2", lw=1.4)]; l += ["SOC"]
            if t == "T2":
                h += [plt.Line2D([], [], color="grey", lw=1.0)]; l += ["JEPX price"]
            fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.0),
                       handlelength=1.5, columnspacing=1.0)
            fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=5.5 if t == "T2" else 2.5)
            fig.savefig(f"{out}/dispatch_{pair.replace('-', '')}_{t}_a{al}_{season.lower()}.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--jepx", required=True)
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="si_figs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    pareto(load(a.results), a.out)
    dispatch(a, load_jepx(a.jepx), a.out)
    print("done")
