"""
optimisers.py — single-objective PSO and Advanced MOPSO (Zhang et al. 2020)
on top of mg_model.simulate().  Algorithm and parameters are the same as in
the original scripts (c1=c2=2, w 0.9→0.4, N=200, 600 iterations, archive 100,
crowding-distance leader selection, fuzzy best compromise), but:

  * one simulator for every run (no per-script copies)
  * objectives always read the repaired arrays
  * each run gets its own RandomState(seed) — results no longer depend on
    the order in which days are processed (pso_f1_paired / pso_f4_paired
    seeded once at import)
  * optional write_back=True replaces particle positions with the repaired
    schedule (default False = original behaviour)
"""
import numpy as np
from mg_model import Config, simulate, objectives

C1 = C2 = 2.0
W_MAX, W_MIN = 0.9, 0.4
OBJ = {"f1": 0, "f2": 1, "f3": 2, "f4": 3}


def _split(pos, cfg):
    if pos.shape[1] == cfg.T:            # 'net' encoding: x>0 charge, x<0 discharge
        return np.maximum(pos, 0), np.maximum(-pos, 0)
    return pos[:, :cfg.T], pos[:, cfg.T:]


def _eval(pos, PL, PV, lam, cfg):
    s = simulate(*_split(pos, cfg), PL, PV, cfg)
    return np.vstack(objectives(s, PL, PV, lam, cfg)).T, s      # (N,4)


def _write_back(pos, s, cfg):
    if pos.shape[1] == cfg.T:
        pos[:] = s["c"] - s["g"]
    else:
        pos[:, :cfg.T] = s["c"]; pos[:, cfg.T:] = s["g"]


def heuristic_seeds(PL, PV, cfg, encoding, n=11):
    """Rule-based schedules: store a fraction β of each hour's PV surplus and
    cover the same fraction β of each deficit from the battery (β = 0…1).
    The simulator repairs SOC/terminal limits. Used to seed part of the swarm."""
    base = np.clip(PV - PL, -cfg.P_BAT, cfg.P_BAT)          # + charge, − discharge
    S = np.array([b * base for b in np.linspace(0, 1, n)])
    if encoding == "net":
        return S
    return np.hstack([np.maximum(S, 0), np.maximum(-S, 0)])


def _bounds(cfg, encoding):
    if encoding == "net":
        return cfg.T, -cfg.P_BAT, cfg.P_BAT
    return 2 * cfg.T, 0.0, cfg.P_BAT


# ───────────────────────── single-objective PSO ──────────────────────────
def pso(PL, PV, lam, cfg: Config, obj="f4", seed=0, n_p=200, n_i=600,
        write_back=False, encoding="cg", seeded=False):
    rs = np.random.RandomState(seed)
    k = OBJ[obj]; D, lo, hi = _bounds(cfg, encoding)
    pos = rs.uniform(lo, hi, (n_p, D)); vel = np.zeros((n_p, D))
    if seeded:
        H = heuristic_seeds(PL, PV, cfg, encoding); pos[:len(H)] = H
    F, s = _eval(pos, PL, PV, lam, cfg)
    if write_back: _write_back(pos, s, cfg)
    pb, pbF = pos.copy(), F.copy()
    gi = int(np.argmax(pbF[:, k])); gb, gbF = pb[gi].copy(), pbF[gi].copy()
    hist = np.empty(n_i)
    for it in range(n_i):
        w = W_MAX - (W_MAX - W_MIN) * it / n_i
        r1, r2 = rs.rand(n_p, D), rs.rand(n_p, D)
        vel = w * vel + C1 * r1 * (pb - pos) + C2 * r2 * (gb - pos)
        pos = np.clip(pos + vel, lo, hi)
        F, s = _eval(pos, PL, PV, lam, cfg)
        if write_back: _write_back(pos, s, cfg)
        imp = F[:, k] > pbF[:, k]
        pb[imp], pbF[imp] = pos[imp], F[imp]
        gi = int(np.argmax(pbF[:, k]))
        if pbF[gi, k] > gbF[k]: gb, gbF = pb[gi].copy(), pbF[gi].copy()
        hist[it] = gbF[k]
    return dict(pos=gb, F=gbF, hist=hist)


# ───────────────────────────── MOPSO ────────────────────────────────────
def _dom(a, b):            # maximise both
    return np.all(a >= b) and np.any(a > b)


def _crowding(P):
    n = len(P); cd = np.zeros(n)
    for j in range(P.shape[1]):
        o = np.argsort(P[:, j]); r = P[o[-1], j] - P[o[0], j]
        if r < 1e-12: continue
        cd[o[0]] += 1e9; cd[o[-1]] += 1e9
        cd[o[1:-1]] += (P[o[2:], j] - P[o[:-2], j]) / r
    return cd


def _nondominated(P):
    n = len(P); keep = np.ones(n, bool)
    for i in range(n):
        if keep[i]:
            dom = np.all(P >= P[i], 1) & np.any(P > P[i], 1)
            if dom[keep].any(): keep[i] = False
    return keep


def _update_archive(apos, aP, npos, nP, n_arc, ks, G=None):
    G = G or (lambda F: F[:, ks])
    cp = np.vstack([apos, npos]) if len(apos) else npos.copy()
    cP = np.vstack([aP, nP]) if len(aP) else nP.copy()
    k = _nondominated(G(cP)); cp, cP = cp[k], cP[k]
    if len(cP) > n_arc:
        idx = np.argsort(_crowding(G(cP)))[-n_arc:]; cp, cP = cp[idx], cP[idx]
    return cp, cP


def fuzzy_best(P, tie=None):
    """Eq. (fuzzy) of Zhang et al.; if several members share the best score
    (e.g. a collapsed archive) the one with the largest `tie` value is taken
    (we pass f1, i.e. the fewest grid imports)."""
    rng = P.max(0) - P.min(0); rng[rng < 1e-12] = 1
    eta = ((P - P.min(0)) / rng).mean(1)
    best = np.flatnonzero(eta >= eta.max() - 1e-9)
    if tie is not None and len(best) > 1:
        return int(best[np.argmax(tie[best])])
    return int(best[0])


def spacing(P):
    if len(P) < 2: return 0.0
    rng = P.max(0) - P.min(0); rng[rng < 1e-12] = 1
    Z = (P - P.min(0)) / rng
    d = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
    return float(d.min(1).std())


def mopso(PL, PV, lam, cfg: Config, pair=("f1", "f4"), seed=0, n_p=200,
          n_i=600, n_arc=100, write_back=False, encoding="cg", seeded=False,
          mutation=0.0):
    rs = np.random.RandomState(seed)
    ks = [OBJ[p] for p in pair]; D, lo, hi = _bounds(cfg, encoding)
    # exact ties in (f2, f3) are common (e.g. no PV surplus: f2 = 0, f3 = ΣPV for
    # every schedule); break them towards fewer imports with a negligible
    # 1e-3 kWh-per-unit-f1 term so the archive does not fill with arbitrary
    # battery cycling.  Reported objective values are unaffected.
    tb = 1e-3 if 0 not in ks else 0.0
    G = lambda F: F[:, ks] + tb * F[:, [0]]
    pos = rs.uniform(lo, hi, (n_p, D)); vel = np.zeros((n_p, D))
    if seeded:
        H = heuristic_seeds(PL, PV, cfg, encoding); pos[:len(H)] = H
    F, s = _eval(pos, PL, PV, lam, cfg)
    if write_back: _write_back(pos, s, cfg)
    pb, pbF = pos.copy(), F.copy()
    apos, aF = _update_archive(np.empty((0, D)), np.empty((0, 4)), pos, F, n_arc, ks, G)
    for it in range(n_i):
        w = W_MAX - (W_MAX - W_MIN) * it / n_i
        cd = _crowding(G(aF)); cd = np.clip(np.where(np.isinf(cd), 1e9, cd), 0, None)
        gi = rs.randint(len(aF)) if cd.sum() < 1e-12 else rs.choice(len(aF), p=cd / cd.sum())
        gb = apos[gi]
        r1, r2 = rs.rand(n_p, D), rs.rand(n_p, D)
        vel = w * vel + C1 * r1 * (pb - pos) + C2 * r2 * (gb - pos)
        pos = np.clip(pos + vel, lo, hi)
        if mutation > 0:   # Coello et al. (2004) MOPSO mutation, rate decays to 0
            pm_t = (1 - it / n_i) ** (5 / mutation)
            mut = rs.rand(n_p) < pm_t
            if mut.any():
                dim = rs.randint(D, size=mut.sum())
                rng = (hi - lo) * pm_t
                rows = np.where(mut)[0]
                pos[rows, dim] = np.clip(pos[rows, dim] + rs.uniform(-rng, rng, mut.sum()), lo, hi)
        F, s = _eval(pos, PL, PV, lam, cfg)
        if write_back: _write_back(pos, s, cfg)
        for i in range(n_p):
            a, b = G(F[i:i+1])[0], G(pbF[i:i+1])[0]
            if _dom(a, b) or (not _dom(b, a) and rs.rand() < 0.5):
                pb[i], pbF[i] = pos[i], F[i]
        apos, aF = _update_archive(apos, aF, pos, F, n_arc, ks, G)
    o = np.argsort(aF[:, ks[0]])
    apos, aF = apos[o], aF[o]
    return dict(pos=apos, F=aF, fb=fuzzy_best(G(aF), tie=aF[:, 0]), sp=spacing(aF[:, ks]))
