"""Measured demand and PV profiles (SI Fig. S1–S2)."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data_io import DAYS, load_demand, load_pv
data, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 11})
LAB = {"20240110": "10 Jan (WD)", "20240120": "20 Jan (WE)", "20240410": "10 Apr (WD)", "20240420": "20 Apr (WE)",
       "20240710": "10 Jul (WD)", "20240720": "20 Jul (WE)", "20241010": "10 Oct (WD)", "20241020": "20 Oct (WE)"}
for page, days in [(1, DAYS[:4]), (2, DAYS[4:])]:
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5)); h = np.arange(24)
    for ax, (s, d, k) in zip(axs.flat, days):
        L = load_demand(os.path.join(data, "demand"), d); PV = load_pv(data, d, 1)
        ax.plot(h, L / 1e3, "k-", lw=2.2, label="Campus demand")
        ax.set_ylabel("Demand (MW)"); ax.set_xlabel("Hour"); ax.set_xticks(range(0, 24, 3)); ax.grid(alpha=0.3)
        ax.set_ylim(0, 11.5)
        a2 = ax.twinx(); a2.fill_between(h, PV, color="#f59e0b", alpha=0.45, label="PV (measured, α = 1)")
        a2.plot(h, PV, color="#d97706", lw=1.8); a2.set_ylabel("PV (kW)"); a2.set_ylim(0, 115)
        ax.set_title(f"{s}: {LAB[d]} — load {L.sum()/1e3:.0f} MWh, PV {PV.sum():.0f} kWh")
        if ax is axs.flat[0]:
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{out}/demand_pv_S{page}.png", dpi=200); plt.close(fig)
print("ok")
