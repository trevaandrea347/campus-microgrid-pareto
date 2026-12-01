"""
mg_model.py — single source of truth for the PV–BESS microgrid model.

Every optimiser script (PSO, MOPSO, LP check, table generator) must import
`simulate` and `objectives` from here instead of keeping its own copy.
(The original code had ~30 different copies of sim_batch; four of them
did not enforce P_ch·P_dis = 0.)

Repair applied inside simulate(), in this order, every hour t:
  1. clip P_ch, P_dis to [0, P_max]; if both > 0 keep the larger (Eq. 3)
  2. SOC window: e(t+1) ∈ [e_lb(t+1), e_max]
       e_lb(t+1) = max(e_min, e0 − (T−1−t)·η_c·P_max)   if terminal_soc
     i.e. the battery may never fall so low that it can no longer get back
     to e0 by t = T at full charging power  ⇒  e(T) ≥ e(0) is guaranteed.
     If e(t) < e_lb(t+1) a charge is forced (from PV first, then grid).
  3. Energy attribution  PV → load → BESS → grid:
       P_PV,load  = min(P_PV, P_load)
       P_PV,ch    = min(P_PV − P_PV,load, P_ch)
       P_sell,PV  = P_PV − P_PV,load − P_PV,ch
       P_ch,grid  = P_ch − P_PV,ch
       P_dis,load = min(P_dis, P_load − P_PV,load)
       P_sell,BESS= P_dis − P_dis,load
       P_buy      = P_load − P_PV,load − P_dis,load + P_ch,grid
     ⇒ P_buy(t)·P_sell(t) = 0 by construction (single netted meter), so
       "Option 3" (no BESS export in an hour with imports) always holds.
  4. Two energy pools in the battery (always tracked, used for f3 and for
     the optional PV-only export rule):
       e_PV   : energy that came from PV today (starts at 0)
       e_oth  : everything else (initial 50 % SOC + grid charging), ≥ e_min
     Discharge to load draws e_oth first, then e_PV.
     If pv_only_bess_export=True, battery export may only draw e_PV
     (blocks cross-hour grid-charge → export arbitrage).

All quantities are kW over Δt = 1 h, i.e. kWh per step.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Config:
    E_CAP: float = 100_000.0      # kWh
    P_BAT: float = 20_000.0       # kW
    ETA_C: float = 0.95
    ETA_D: float = 0.95
    SOC_0: float = 0.50
    SOC_MIN: float = 0.10
    SOC_MAX: float = 0.90
    LAM_SELL: float = 8.50        # ¥/kWh
    C_DEG: float = 6.25           # ¥/kWh of throughput (charge + discharge):
                                  # C_inv/(2·N_cyc·DoD) = 60,000/(2·6,000·0.8)
    terminal_soc: bool = True     # enforce e(T) ≥ e(0)
    pv_only_bess_export: bool = False
    f3_mode: str = "absorbed"     # "absorbed": Σ(P_PV,load + P_PV,ch)
                                  # "delivered": Σ(P_PV,load + PV-origin
                                  #               battery energy served to load)
    T: int = 24

    @property
    def E_MIN(self): return self.SOC_MIN * self.E_CAP
    @property
    def E_MAX(self): return self.SOC_MAX * self.E_CAP
    @property
    def E0(self): return self.SOC_0 * self.E_CAP


def simulate(PC, PD, PL, PV, cfg: Config):
    """
    PC, PD : (N,T) or (T,) raw charge / discharge requests [kW]
    PL, PV : (T,) load and (scaled) PV [kW]
    Returns dict of (N,T) arrays (repaired values) + 'e' (N,T+1) and 'e_pv'.
    Objectives must be computed from these arrays, never from PC/PD.
    """
    PC = np.atleast_2d(np.asarray(PC, float))
    PD = np.atleast_2d(np.asarray(PD, float))
    N, T = PC.shape
    assert T == cfg.T and len(PL) == T and len(PV) == T
    eps = 1e-9
    ec, ed = cfg.ETA_C, cfg.ETA_D

    keys = ["c", "g", "P_buy", "P_sell_PV", "P_sell_BESS", "P_PV_load",
            "P_PV_ch", "P_ch_grid", "P_dis_load", "P_dis_load_PV"]
    out = {k: np.zeros((N, T)) for k in keys}
    e = np.zeros((N, T + 1)); e[:, 0] = cfg.E0
    epv = np.zeros((N, T + 1))                        # PV-origin pool

    for t in range(T):
        et, ept = e[:, t], epv[:, t]
        c = np.clip(PC[:, t], 0.0, cfg.P_BAT)
        g = np.clip(PD[:, t], 0.0, cfg.P_BAT)
        both = (c > 0) & (g > 0)                      # Eq. 3
        cw = c >= g
        g = np.where(both & cw, 0.0, g)
        c = np.where(both & ~cw, 0.0, c)

        # SOC window for e(t+1)
        if cfg.terminal_soc:
            e_lb = max(cfg.E_MIN, cfg.E0 - (T - 1 - t) * ec * cfg.P_BAT)
        else:
            e_lb = cfg.E_MIN
        g = np.minimum(g, np.maximum(et - e_lb, 0.0) * ed)
        c = np.minimum(c, np.maximum(cfg.E_MAX - et, 0.0) / ec)
        need = np.maximum(e_lb - et, 0.0) / ec        # forced charge
        force = need > eps
        c = np.where(force, np.maximum(c, need), c)
        g = np.where(force, 0.0, g)

        # attribution PV → load → BESS → grid
        pv_load = np.minimum(PV[t], PL[t]) * np.ones(N)
        surplus = PV[t] - pv_load
        pv_ch = np.minimum(surplus, c)
        sell_pv = surplus - pv_ch
        ch_grid = c - pv_ch
        res_load = PL[t] - pv_load
        dis_load = np.minimum(g, res_load)
        sell_b = g - dis_load

        # pools: load draws e_PV first, then e_oth
        # stored PV serves the load first (same accounting as the MILP)
        draw_load = dis_load / ed
        draw_pv_load = np.minimum(draw_load, ept)
        draw_oth = draw_load - draw_pv_load
        draw_sell = sell_b / ed
        if cfg.pv_only_bess_export:
            cap = np.maximum(ept - draw_pv_load, 0.0)
            draw_sell = np.minimum(draw_sell, cap)
            sell_b = draw_sell * ed
            g = dis_load + sell_b
            draw_sell_pv = draw_sell
        else:
            # export draws the PV pool first (what's left after load)
            draw_sell_pv = np.minimum(draw_sell,
                                      np.maximum(ept - draw_pv_load, 0.0))
        e[:, t + 1] = et + ec * c - g / ed
        epv[:, t + 1] = ept + ec * pv_ch - draw_pv_load - draw_sell_pv
        epv[:, t + 1] = np.maximum(epv[:, t + 1], 0.0)   # round-off only

        buy = res_load - dis_load + ch_grid
        for k, v in zip(keys, [c, g, buy, sell_pv, sell_b, pv_load, pv_ch,
                               ch_grid, dis_load, draw_pv_load * ed]):
            out[k][:, t] = v

    out["e"], out["e_pv"] = e, epv
    out["P_sell"] = out["P_sell_PV"] + out["P_sell_BESS"]
    return out


def objectives(sim, PL, PV, lam_buy, cfg: Config):
    """f1..f4 (all maximised) from repaired arrays. lam_buy: scalar or (T,)."""
    lam_buy = np.broadcast_to(np.asarray(lam_buy, float), (cfg.T,))
    f1 = 1.0 - sim["P_buy"].sum(1) / PL.sum()
    f2 = sim["P_sell"].sum(1)
    if cfg.f3_mode == "absorbed":
        f3 = (sim["P_PV_load"] + sim["P_PV_ch"]).sum(1)
    elif cfg.f3_mode == "delivered":
        f3 = (sim["P_PV_load"] + sim["P_dis_load_PV"]).sum(1)
    else:
        raise ValueError(cfg.f3_mode)
    f4 = (cfg.LAM_SELL * sim["P_sell"] - lam_buy[None, :] * sim["P_buy"]
          - cfg.C_DEG * (sim["c"] + sim["g"])).sum(1)
    return f1, f2, f3, f4


def check_invariants(sim, PL, PV, cfg: Config, tol=1e-6):
    """Raise AssertionError if the repaired schedule violates the model."""
    c, g, e = sim["c"], sim["g"], sim["e"]
    s = tol * max(1.0, PL.max(), PV.max(), cfg.E_CAP)
    bal = PV + g + sim["P_buy"] - PL - c - sim["P_sell"]
    assert np.abs(bal).max() < s, "power balance"
    assert (np.minimum(c, g) < s).all(), "simultaneous charge/discharge"
    assert (c <= cfg.P_BAT + s).all() and (g <= cfg.P_BAT + s).all(), "P_max"
    assert (e >= cfg.E_MIN - s).all() and (e <= cfg.E_MAX + s).all(), "SOC"
    if cfg.terminal_soc:
        assert (e[:, -1] >= cfg.E0 - s).all(), "terminal SOC"
    assert (np.minimum(sim["P_buy"], sim["P_sell"]) < s).all(), "buy & sell"
    pv_id = sim["P_PV_load"] + sim["P_PV_ch"] + sim["P_sell_PV"] - PV
    assert np.abs(pv_id).max() < s, "PV identity"
    epv = sim["e_pv"]
    assert (epv >= -s).all() and (epv <= e - cfg.E_MIN + s).all(), "PV pool"
    if cfg.pv_only_bess_export:
        # BESS export can never exceed PV energy put into the battery
        assert (sim["P_sell_BESS"].sum(1)
                <= cfg.ETA_C * cfg.ETA_D * sim["P_PV_ch"].sum(1) + s).all(), \
            "BESS export > PV stored"
    return True
