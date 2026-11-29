"""Statistics of the 20-seed study (results_seeds/) against exact MILP optima
and fronts (results/). Prints LaTeX rows for the robustness table."""
import json, glob, sys, os
import numpy as np
from data_io import DAYS
from make_tables import hv_ratio
S, M = sys.argv[1], sys.argv[2]           # seed-study folder, main results folder
LAB = {"20240110": "10 Jan (WD)", "20240120": "20 Jan (WE)", "20240410": "10 Apr (WD)", "20240420": "20 Apr (WE)",
       "20240710": "10 Jul (WD)", "20240720": "20 Jul (WE)", "20241010": "10 Oct (WD)", "20241020": "20 Oct (WE)"}
I = {"f1": 0, "f2": 1, "f3": 2, "f4": 3}; al = 200
def lp(d, t, o): return json.load(open(f"{M}/lp_single_{d}_{al}_{t}.json"))[o][o]
def acc(v, l):            # accuracy relative to the exact optimum, in %
    return 100 - 100 * np.abs(l - v) / max(abs(l), 1e-9)
rows = []; agg = {}
for s, d, k in DAYS:
    row = [s, LAB[d]]
    for o, t in [("f1", "T1"), ("f4", "T1"), ("f4", "T2"), ("f3", "T1")]:
        v = np.array([json.load(open(f))["F"][I[o]] for f in sorted(glob.glob(f"{S}/pso_{o}_{d}_{al}_{t}_s*.json"))])
        a = acc(v, lp(d, t, o)); agg.setdefault(o + t, []).append(a)
        row.append(f"{a.mean():.1f} / {a.min():.1f}")
    for t in ["T1", "T2"]:
        fr = json.load(open(f"{M}/lp_front_f1-f4_{d}_{al}_{t}.json"))["front"]
        hv = [hv_ratio(np.array(json.load(open(f))["F"])[:, [0, 3]], fr)
              for f in sorted(glob.glob(f"{S}/mopso_f1-f4_{d}_{al}_{t}_s*.json"))]
        hv = np.array([h for h in hv if h is not None])
        if len(hv) == 0:
            row.append("--"); continue
        agg.setdefault("hv" + t, []).append(hv)
        row.append(f"{hv.mean():.2f}\\,$\\pm$\\,{hv.std(ddof=1):.2f}")
    n = len(glob.glob(f"{S}/pso_f1_{d}_{al}_T1_s*.json"))
    rows.append(" & ".join(row) + " \\\\")
print(f"% seeds per case: {n}")
print("\n".join(rows))
for o in ["f1T1", "f4T1", "f4T2", "f3T1"]:
    a = np.concatenate(agg[o]); print(f"% {o}: mean acc {a.mean():.2f}%, worst seed {a.min():.2f}%, share of runs >=99%: {100*(a>=99).mean():.0f}%")
for t in ["T1", "T2"]:
    h = np.concatenate(agg["hv" + t]); print(f"% HV f1-f4 {t} all: mean {h.mean():.3f}, sd {h.std(ddof=1):.3f}")
    print(f"% HV {t} CV per day:", [f"{x.std(ddof=1)/x.mean()*100:.0f}%" if x.mean() > 0 else "--" for x in agg["hv" + t]])
# compare 5-seed vs 20-seed means
for o, t in [("f1", "T1"), ("f4", "T1"), ("f4", "T2")]:
    dif = []
    for _, d, _ in DAYS:
        v = np.array([json.load(open(f))["F"][I[o]] for f in sorted(glob.glob(f"{S}/pso_{o}_{d}_{al}_{t}_s*.json"))])
        dif.append(abs(v[:5].mean() - v.mean()) / max(abs(v.mean()), 1e-9) * 100)
    print(f"% {o} {t}: |mean(5 seeds) - mean(20 seeds)| max {max(dif):.2f}% of value")
