import numpy as np, time
from mg_model import Config
from mg_lp import solve
from optimisers import pso, mopso
t = np.arange(24)
PL = 9000 + 2500*np.sin(np.pi*(t-8)/12).clip(0) + 300*np.cos(t)
PV = 100_000*np.sin(np.pi*(t-6)/12).clip(0)
cfg = Config(pv_only_bess_export=True)
for obj in ["f1","f4"]:
    lp = solve(PL, PV, 15.39, cfg, maximise=obj)[obj]
    vals=[]; t0=time.time()
    for sd in range(3):
        vals.append(pso(PL, PV, 15.39, cfg, obj=obj, seed=sd)["F"]["f1 f2 f3 f4".split().index(obj)])
    v=np.array(vals); print(f"T1 max {obj}: LP {lp:.4f}  PSO {v.mean():.4f} ± {v.std():.4f}  ({100*v.mean()/lp:.2f}% of LP)  {(time.time()-t0)/3:.1f}s/run")
t0=time.time(); r = mopso(PL, PV, 15.39, cfg, pair=("f1","f4"), seed=0, n_i=200)
print("MOPSO archive", len(r["F"]), "f1 range", r["F"][:,0].min(), r["F"][:,0].max(), f"{time.time()-t0:.1f}s (200 it)")
