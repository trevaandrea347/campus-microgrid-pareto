"""
mg_lp.py — exact MILP benchmark (PuLP + HiGHS) for the same model as mg_model.py.

Use it as the "true front" that Zhang et al. had analytically for ZDT1–3:
  * max f1, max f2, max f3, max f4 (single-objective optima)
  * ε-constraint fronts:  max f4  s.t. f1 ≥ ε      (f1–f4 pair)
                          max f3  s.t. f2 ≥ ε      (f2–f3 pair)
and report MOPSO/PSO results as % of these optima.

Binaries (24 + 24 per day, solves in well under a second):
  b(t): 1 = charging hour   →  P_ch ≤ P_max·b,  P_dis ≤ P_max·(1−b)
  u(t): 1 = importing hour  →  P_buy ≤ M_buy·u, P_sell ≤ M_sell·(1−u)
        (binary on TOTAL export: one netted meter; without it the LP would
         sell PV at 8.50 and buy load at JEPX in the same hour whenever
         JEPX < 8.50)
PV → load is fixed at min(P_PV, P_load) to match the simulator's priority.
"""
import numpy as np
import pulp
from mg_model import Config

TERMINAL_EQ = False   # True: e(T) = e(0) instead of e(T) >= e(0)


def build(PL, PV, lam_buy, cfg: Config):
    T = cfg.T
    lam_buy = np.broadcast_to(np.asarray(lam_buy, float), (T,))
    ec, ed, Pm = cfg.ETA_C, cfg.ETA_D, cfg.P_BAT
    pv_load = np.minimum(PV, PL)
    surplus = PV - pv_load
    res_load = PL - pv_load
    M_buy = float(PL.max() + Pm)
    M_sell = float(PV.max() + Pm)

    m = pulp.LpProblem("mg", pulp.LpMaximize)
    R = range(T)

    def var(name, lb=0, ub=None, cat="Continuous"):
        # PuLP ≥ 4 creates variables through the problem; PuLP 2/3 directly
        if hasattr(m, "add_variable"):
            return m.add_variable(name, lowBound=lb, upBound=ub, cat=cat)
        return pulp.LpVariable(name, lowBound=lb, upBound=ub, cat=cat)

    V = lambda n, ub=None, cat="Continuous": {
        t: var(f"{n}_{t}", 0, ub, cat) for t in R}
    v = dict(
        pv_ch=V("pv_ch"), sell_pv=V("sell_pv"), ch_grid=V("ch_grid"),
        dl_oth=V("dl_oth"), dl_pv=V("dl_pv"),        # discharge → load
        ds_oth=V("ds_oth"), ds_pv=V("ds_pv"),        # discharge → grid
        buy=V("buy"), b=V("b", 1, "Binary"), u=V("u", 1, "Binary"),
    )
    e_oth = {t: var(f"eo_{t}", cfg.E_MIN) for t in range(T + 1)}
    e_pv = {t: var(f"ep_{t}", 0) for t in range(T + 1)}
    m += e_oth[0] == cfg.E0
    m += e_pv[0] == 0
    c, g, sell = {}, {}, {}
    for t in R:
        c[t] = v["pv_ch"][t] + v["ch_grid"][t]
        g[t] = v["dl_oth"][t] + v["dl_pv"][t] + v["ds_oth"][t] + v["ds_pv"][t]
        sell[t] = v["sell_pv"][t] + v["ds_oth"][t] + v["ds_pv"][t]
        m += v["pv_ch"][t] + v["sell_pv"][t] == surplus[t]
        m += v["dl_oth"][t] + v["dl_pv"][t] <= res_load[t]
        m += v["buy"][t] == res_load[t] - v["dl_oth"][t] - v["dl_pv"][t] + v["ch_grid"][t]
        m += c[t] <= Pm * v["b"][t]
        m += g[t] <= Pm * (1 - v["b"][t])
        m += v["buy"][t] <= M_buy * v["u"][t]
        m += sell[t] <= M_sell * (1 - v["u"][t])
        m += e_oth[t + 1] == e_oth[t] + ec * v["ch_grid"][t] - (v["dl_oth"][t] + v["ds_oth"][t]) / ed
        m += e_pv[t + 1] == e_pv[t] + ec * v["pv_ch"][t] - (v["dl_pv"][t] + v["ds_pv"][t]) / ed
        m += e_oth[t + 1] + e_pv[t + 1] <= cfg.E_MAX
        if cfg.pv_only_bess_export:
            m += v["ds_oth"][t] == 0
    if cfg.terminal_soc:
        if TERMINAL_EQ:
            m += e_oth[T] + e_pv[T] == cfg.E0
        else:
            m += e_oth[T] + e_pv[T] >= cfg.E0

    f1 = 1 - pulp.lpSum(v["buy"].values()) / float(PL.sum())
    f2 = pulp.lpSum(sell.values())
    if cfg.f3_mode == "absorbed":
        f3 = float(pv_load.sum()) + pulp.lpSum(v["pv_ch"].values())
    else:
        f3 = float(pv_load.sum()) + pulp.lpSum(v["dl_pv"].values())
    f4 = pulp.lpSum(cfg.LAM_SELL * sell[t] - float(lam_buy[t]) * v["buy"][t]
                    - cfg.C_DEG * (c[t] + g[t]) for t in R)
    return m, dict(f1=f1, f2=f2, f3=f3, f4=f4), v, c, g, e_oth, e_pv


def solve(PL, PV, lam_buy, cfg: Config, maximise="f4", constraints=(),
          tiebreak=1e-6, msg=False, time_limit=60, gap=1e-6):
    """
    maximise   : 'f1'|'f2'|'f3'|'f4'
    constraints: iterable of (name, lower_bound), e.g. [('f1', 0.9)]
    tiebreak   : small weight on the other objective of the pair so that
                 the optimum is a Pareto point, not just weakly optimal.
    Returns dict with objective values and hourly schedule.
    """
    m, F, v, c, g, eo, ep = build(PL, PV, lam_buy, cfg)
    partner = {"f1": "f4", "f4": "f1", "f2": "f3", "f3": "f2"}[maximise]
    scale = {"f1": 1.0, "f2": 1 / max(PV.sum(), 1), "f3": 1 / max(PV.sum(), 1),
             "f4": 1 / max(20.0 * PL.sum(), 1)}
    m.setObjective(F[maximise] * scale[maximise]
                   + tiebreak * F[partner] * scale[partner])
    for name, lb in constraints:
        m += F[name] >= lb
    m.solve(pulp.HiGHS(msg=msg, gapRel=gap, timeLimit=time_limit))
    st = pulp.LpStatus[m.status]
    if st != "Optimal":
        return {"status": st}
    val = lambda x: float(pulp.value(x))
    T = cfg.T
    res = {"status": st, **{k: val(f) for k, f in F.items()}}
    res["c"] = np.array([val(c[t]) for t in range(T)])
    res["g"] = np.array([val(g[t]) for t in range(T)])
    res["P_buy"] = np.array([v["buy"][t].value() for t in range(T)])
    res["e"] = np.array([eo[t].value() + ep[t].value() for t in range(T + 1)])
    return res


def eps_front(PL, PV, lam_buy, cfg, pair=("f1", "f4"), n=21):
    """ε-constraint front: maximise pair[1] s.t. pair[0] ≥ ε on n points
    between pair[0] at max-pair[1] and max pair[0]."""
    a, b = pair
    hi = solve(PL, PV, lam_buy, cfg, maximise=a)[a]
    lo = solve(PL, PV, lam_buy, cfg, maximise=b)[a]
    pts = []
    for eps in np.linspace(lo, hi, n):
        r = solve(PL, PV, lam_buy, cfg, maximise=b,
                  constraints=[(a, eps - 1e-9 * max(1, abs(eps)))])
        if r["status"] == "Optimal":
            pts.append((r[a], r[b]))
    return np.array(pts)
