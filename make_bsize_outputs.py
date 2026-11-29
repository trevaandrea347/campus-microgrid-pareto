"""Figure + LaTeX rows for the battery-size study (results_bsize/)."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data_io import DAYS
res, out = sys.argv[1], sys.argv[2]
SIZES = [25, 50, 100, 200]
LAB = {"20240110": "10 Jan (WD)", "20240120": "20 Jan (WE)", "20240410": "10 Apr (WD)", "20240420": "20 Apr (WE)",
       "20240710": "10 Jul (WD)", "20240720": "20 Jul (WE)", "20241010": "10 Oct (WD)", "20241020": "20 Oct (WE)"}
R = {(E, d): json.load(open(f"{res}/bsize_{E}_{d}_200.json")) for E in SIZES for _, d, _ in DAYS}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
                     "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "lines.linewidth": 1.4, "figure.dpi": 100, "savefig.dpi": 300, "axes.formatter.useoffset": False})
# figures are drawn at their printed size (7.2 in = full text width) so that
# 8.5–9.5 pt labels stay 8.5–9.5 pt in the PDF
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
cols = ["#93c5fd", "#3b82f6", "#1d4ed8", "#0b1f5c"]
for row, t in enumerate(["T1", "T2"]):
    for ax, d in zip(axs[row], ["20240420", "20240710"]):
        for E, c in zip(SIZES, cols):
            F = np.array(R[E, d][f"front_{t}"])
            ax.plot(F[:, 0], F[:, 1] / 1e3, "-o", ms=2.5, color=c, label=f"{E} MWh / {E//5} MW")
        ax.set_title(f"Tariff {t[1]}: {LAB[d]}"); ax.set_xlabel("$f_1$ (–)"); ax.set_ylabel("$f_4$ (k¥)"); ax.grid(alpha=0.3)
axs[0][0].legend()
fig.tight_layout(); fig.savefig(f"{out}/bsize_fronts_a200.png")
print("% ==== tab:bsize (f1* | Delta f1 T1 | Delta f1 T2) ====")
for s, d, k in DAYS:
    row = [s, f"{LAB[d]}"]
    for E in SIZES:
        row += [f"{R[E,d]['T1_maxf1']['f1']:.3f}", f"{np.ptp(np.array(R[E,d]['front_T1'])[:,0]):.3f}",
                f"{np.ptp(np.array(R[E,d]['front_T2'])[:,0]):.3f}"]
    print(" & ".join(row) + " \\\\")
print("% ==== SI tab:bsize_full (f3* MWh, f4* T1 k, f4* T2 k, Delta f4 T2 k) ====")
f = lambda x: (f"$-${abs(x):,.0f}" if x < 0 else f"$+${x:,.0f}").replace(",", "{,}")
for s, d, k in DAYS:
    row = [s, f"{LAB[d]}"]
    for E in SIZES:
        r = R[E, d]; F = np.array(r["front_T2"])
        row += [f"{r['T1_maxf3']['f3']/1e3:.1f}", f(r['T1_maxf4']['f4']/1e3), f(r['T2_maxf4']['f4']/1e3)]
    print(" & ".join(row) + " \\\\")
