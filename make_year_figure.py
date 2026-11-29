"""Full-year figure: width of the exact Tariff-2 f1–f4 trade-off for every
day of 2024 (top) and realised loss under a naive day-ahead forecast (bottom)."""
import sys, datetime as dt, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from year_summary import load, stats, ok_fc
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "savefig.dpi": 300, "axes.formatter.useoffset": False})
R = load(sys.argv[1]); out = sys.argv[2]
fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.6))
cols = {200: "#1f5fa8", 500: "#c2410c", 1000: "#15803d"}
for al in [200, 500, 1000]:
    s = stats(R[al]); days = [dt.datetime.strptime(r["day"], "%Y%m%d") for r in s["rs"]]
    d1 = s["d1"]; k = 7
    sm = np.convolve(d1, np.ones(k) / k, mode="same")
    axs[0].scatter(days, d1, s=4, color=cols[al], alpha=0.35)
    axs[0].plot(days, sm, color=cols[al], lw=1.4, label=f"T2, α = {al:,}")
    sm1 = np.convolve(s["e1"], np.ones(k) / k, mode="same")
    axs[0].plot(days, sm1, color=cols[al], lw=1.1, ls="--", label=f"T1, α = {al:,}")
axs[0].set_ylabel("Trade-off width $\\Delta f_1$ (–)"); axs[0].grid(alpha=0.3)
axs[0].legend(loc="upper center", ncol=3, fontsize=7.5); axs[0].set_ylim(0, 1.0)
axs[0].set_title("(a) Exact $f_1$–$f_4$ trade-off, every day of 2024 (dots: T2 daily; lines: 7-day means)")
data = []
for al in [200, 500, 1000]:
    rs = [r for r in R[al] if r.get("forecast_T2") and ok_fc(r["day"])]
    data.append([r["T2"]["maxf1"] - r["forecast_T2"]["f1"]["f1"] for r in rs])
bp = axs[1].boxplot(data, vert=False, tick_labels=["α = 200", "α = 500", "α = 1,000"], showfliers=True,
                    flierprops=dict(markersize=2, alpha=0.4), medianprops=dict(color="k"))
for patch, al in zip(bp["boxes"], [200, 500, 1000]): patch.set_color(cols[al])
axs[1].set_xlabel("Loss in self-sufficiency vs perfect foresight, $f_1^{*}-f_1^{\\mathrm{forecast}}$ (–)")
axs[1].grid(alpha=0.3, axis="x")
axs[1].set_title("(b) Max-$f_1$ schedule planned on a naive day-ahead forecast, applied to the actual day")
fig.tight_layout(); fig.savefig(f"{out}/year_tradeoff_forecast.png"); print("ok")
