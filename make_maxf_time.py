"""Hourly profiles of the max-f1..f4 schedules: MILP (exact) vs PSO (seed 0), alpha=200."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import mg_lp, run_all
from mg_model import Config, simulate, objectives
from data_io import DAYS
run_all.init(sys.argv[1], sys.argv[2]); RES = sys.argv[3]; OUT = sys.argv[4]
cfg = Config(**run_all.CFG); A = 200; h = np.arange(24)
plt.rcParams.update({"font.family": "serif", "font.size": 8})
SPEC = {
 "f1": ("Load met locally (MW)", lambda s, PL, lam: (PL - s["P_buy"][0]) / 1e3, "f_1", lambda v: f"{v:.3f}"),
 "f2": ("Grid export (MW)", lambda s, PL, lam: s["P_sell"][0] / 1e3, "f_2", lambda v: f"{v/1e3:.1f} MWh"),
 "f3": ("PV delivered to load (MW)", lambda s, PL, lam: (s["P_PV_load"] + s["P_dis_load_PV"])[0] / 1e3, "f_3", lambda v: f"{v/1e3:.1f} MWh"),
 "f4": ("Hourly net income (k¥)", lambda s, PL, lam: (cfg.LAM_SELL * s["P_sell"][0] - np.broadcast_to(lam, (24,)) * s["P_buy"][0] - cfg.C_DEG * (s["c"][0] + s["g"][0])) / 1e3, "f_4", lambda v: f"¥{v/1e3:,.0f}k"),
}
check = []
for obj, tar in [("f1","T1"),("f2","T1"),("f3","T1"),("f4","T1"),("f4","T2")]:
    ylab, fn, sym, fmt = SPEC[obj]
    fig, axs = plt.subplots(2, 4, figsize=(11, 4.6), sharex=True)
    for ax, (season, day, wd) in zip(axs.flat, DAYS):
        PL, PV, lam = run_all.inputs(day, A, tar)
        r = mg_lp.solve(PL, PV, lam, cfg, obj)
        sm = simulate(r["c"], r["g"], PL, PV, cfg)
        p = json.load(open(f"{RES}/pso_{obj}_{day}_{A}_{tar}_s0.json"))["sched"]
        sp = simulate(np.array(p["c"]), np.array(p["g"]), PL, PV, cfg)
        vm = {k: float(v[0]) for k, v in zip("f1 f2 f3 f4".split(), objectives(sm, PL, PV, lam, cfg))}
        vp = {k: float(v[0]) for k, v in zip("f1 f2 f3 f4".split(), objectives(sp, PL, PV, lam, cfg))}
        check.append((obj, tar, day, r[obj], vm[obj], vp[obj]))
        if obj == "f1": ax.step(h, PL / 1e3, where="mid", color="0.75", lw=1, label="Load")
        ax.step(h, fn(sm, PL, lam), where="mid", color="#0F4D3F", lw=1.6, label="MILP")
        ax.step(h, fn(sp, PL, lam), where="mid", color="#F29F05", lw=1.3, ls="--", label="PSO")
        ax2 = ax.twinx()
        ax2.plot(np.arange(25) - 0.5, sm["e"][0] / cfg.E_CAP * 100, color="#0F4D3F", lw=0.8, alpha=0.35)
        ax2.plot(np.arange(25) - 0.5, sp["e"][0] / cfg.E_CAP * 100, color="#F29F05", lw=0.8, alpha=0.45, ls=":")
        ax2.set_ylim(0, 100); ax2.tick_params(labelsize=6.5, colors="0.5")
        if ax in axs[:, -1]: ax2.set_ylabel("SOC (%)", color="0.5", fontsize=7)
        else: ax2.set_yticklabels([])
        pct = vp[obj] / vm[obj] * 100 if vm[obj] > 0 else None
        ttl = f"{day[6:]}/{day[4:6]} {wd}  MILP {fmt(vm[obj])} | PSO {fmt(vp[obj])}"
        ax.set_title(ttl, fontsize=7.2)
        ax.set_xlim(-0.5, 23.5); ax.set_xticks([0, 6, 12, 18, 23])
        if obj == "f4": ax.axhline(0, color="0.6", lw=0.5)
    for ax in axs[1]: ax.set_xlabel("Hour")
    for ax in axs[:, 0]: ax.set_ylabel(ylab)
    tname = "Tariff 1" if tar == "T1" else "Tariff 2 (JEPX)"
    h1, l1 = axs[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h1 += [Line2D([], [], color="0.5", lw=0.8, alpha=0.6), ]; l1 += ["SOC, right axis (faint; MILP solid, PSO dotted)"]
    fig.legend(h1, l1, loc="upper center", ncol=len(l1), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"Max ${sym}$ schedule vs time: MILP (exact) and PSO (seed 0), α = 200, {tname}", y=1.06, fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/maxf_time_{obj}_{tar}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
json.dump(check, open(f"{OUT}/maxf_time_check.json", "w"), indent=0)
