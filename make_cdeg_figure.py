"""Figure for the c_deg sensitivity (results_cdeg/): mean width of the exact
f1–f4 front and mean battery throughput at max f4 vs c_deg.
    python make_cdeg_figure.py results_cdeg figs"""
import json, glob, sys, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "lines.linewidth": 1.4, "savefig.dpi": 300, "axes.formatter.useoffset": False})
res, out = sys.argv[1], sys.argv[2]
R = collections.defaultdict(list)
for f in glob.glob(f"{res}/*.json"):
    r = json.load(open(f))
    for x in r["rows"]:
        R[(r["alpha"], x["tariff"], x["cdeg"])].append(x)
C = sorted({k[2] for k in R})
cols = {200: "#1f5fa8", 500: "#c2410c", 1000: "#15803d"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for al in [200, 500, 1000]:
    for t, ls in [("T1", "--"), ("T2", "-")]:
        d1 = [np.mean([x["maxf1"] - x["f1_at_maxf4"] for x in R[(al, t, c)]]) for c in C]
        efc = [np.mean([x["thr_maxf4"] / 160_000 for x in R[(al, t, c)]]) for c in C]
        axs[0].plot(C, d1, ls, marker="o", ms=3, color=cols[al], label=f"T{t[1]}, α = {al:,}")
        axs[1].plot(C, efc, ls, marker="o", ms=3, color=cols[al])
cstar = (15.39 * 0.9025 - 8.50) / 1.9025
for ax in axs:
    ax.axvline(cstar, color="grey", lw=1, ls=":"); ax.axvline(6.25, color="k", lw=1, ls=":")
    ax.set_xlabel("$c_{\\mathrm{deg}}$ (¥/kWh of throughput)"); ax.grid(alpha=0.3)
axs[0].set_ylabel("Mean front width $\\Delta f_1$ (–)"); axs[0].set_title("(a) Width of the exact $f_1$–$f_4$ front")
axs[1].set_ylabel("Equivalent full cycles per day"); axs[1].set_title("(b) Battery use at max $f_4$")
axs[0].text(cstar + 0.1, 0.02, "$c^*_{\\mathrm{deg}}$ = 2.83", fontsize=7.5, color="grey")
axs[0].text(6.35, 0.02, "base 6.25", fontsize=7.5)
h, l = axs[0].get_legend_handles_labels(); axs[1].legend(h, l, ncol=1, fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(f"{out}/cdeg_sensitivity.png"); print("ok")
for al in [200, 500, 1000]:
    for t in ["T1", "T2"]:
        print(al, t, " ".join(f"{c}:{np.mean([x['maxf1']-x['f1_at_maxf4'] for x in R[(al,t,c)]]):.3f}/{np.mean([x['thr_maxf4']/160000 for x in R[(al,t,c)]]):.2f}/{sum((x['maxf1']-x['f1_at_maxf4'])>0.005 for x in R[(al,t,c)])}" for c in C))
