import numpy as np, itertools, time
from mg_model import Config, simulate, objectives, check_invariants
from mg_lp import solve, eps_front
t = np.arange(24)
PL = 9000 + 2500*np.sin(np.pi*(t-8)/12).clip(0) + 300*np.cos(t)
PV = 100_000*np.sin(np.pi*(t-6)/12).clip(0)
JE = 10 + 6*np.sin(np.pi*(t-12)/12) ; JE[2:6] = 5.0   # cheap night
rng = np.random.default_rng(0)
PC = rng.uniform(0, 20000, (2000, 24)); PD = rng.uniform(0, 20000, (2000, 24))
for term, pvo, f3m in itertools.product([True, False], [True, False], ["absorbed", "delivered"]):
    cfg = Config(terminal_soc=term, pv_only_bess_export=pvo, f3_mode=f3m)
    s = simulate(PC, PD, PL, PV, cfg); check_invariants(s, PL, PV, cfg)
    f1,f2,f3,f4 = objectives(s, PL, PV, JE, cfg)
    print(f"term={term!s:5} pvonly={pvo!s:5} f3={f3m:9}  max(f2+f3-ΣPV)={np.max(f2+f3-PV.sum()):10.0f}  min e(T)={s['e'][:,-1].min():8.0f}")
print("random-particle invariants OK")
# LP vs simulator consistency
for pvo in [False, True]:
  for tar, lam in [("T1", 15.39), ("T2", JE)]:
    cfg = Config(pv_only_bess_export=pvo)
    for obj in ["f1","f4","f2","f3"]:
        t0=time.time(); r = solve(PL, PV, lam, cfg, maximise=obj); dt=time.time()-t0
        s = simulate(r["c"], r["g"], PL, PV, cfg); check_invariants(s, PL, PV, cfg)
        fs = dict(zip(["f1","f2","f3","f4"], [x[0] for x in objectives(s, PL, PV, lam, cfg)]))
        print(f"pvonly={pvo!s:5} {tar} max {obj}: LP {r[obj]:12.4f}  sim(LP sched) {fs[obj]:12.4f}  e(T)={r['e'][-1]:.0f}  {dt*1000:.0f} ms")
