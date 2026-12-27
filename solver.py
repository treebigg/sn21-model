"""Per-entry argmax of the expected SN21 entry score (score_entry_v2).

The quantile models give each (episode, horizon, metric) seven knots. A pool of
out-of-fold outcomes, each written as a position on its own knots, is replayed on a
new entry's knots: that gives N joint pseudo-outcomes (cost, conversions, efficiency,
with the same "not measured" pattern as real results). The nine submitted numbers are
then chosen by coordinate ascent on the exact score averaged over those outcomes.
Shared by the trainer and the container: numpy only, no randomness.
"""
import numpy as np

LV = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
EPS = 0.02
QS = (0.1, 0.5, 0.9)


def encode(R, a):
    """Outcome a (n,) as a position on sorted knots R (n,7): [0,6] inside, <0 / >6 in the tails."""
    n, K = R.shape
    c = np.full(n, np.nan)
    ok = ~np.isnan(a)
    lo = a < R[:, 0]
    hi = a > R[:, -1]
    c[ok & lo] = -((R[:, 0] - a) / np.maximum(R[:, 2] - R[:, 0], EPS))[ok & lo]
    c[ok & hi] = (K - 1 + (a - R[:, -1]) / np.maximum(R[:, -1] - R[:, -3], EPS))[ok & hi]
    mid = ok & ~lo & ~hi
    idx = np.clip((R[:, 1:] <= a[:, None]).sum(1), 0, K - 2)
    r0 = np.take_along_axis(R, idx[:, None], 1)[:, 0]
    r1 = np.take_along_axis(R, idx[:, None] + 1, 1)[:, 0]
    frac = np.where(r1 > r0, (a - r0) / np.where(r1 > r0, r1 - r0, 1.0), 0.5)
    c[mid] = (idx + np.clip(frac, 0, 1))[mid]
    return c


def decode(R, c):
    """Positions c (N,) replayed on knots R (n,7) -> (n,N) outcomes."""
    n, K = R.shape
    cc = np.nan_to_num(c, nan=3.0)
    i = np.clip(np.floor(cc), 0, K - 2).astype(int)
    fr = np.clip(cc - i, 0, 1)
    out = R[:, i] + fr[None, :] * (R[:, i + 1] - R[:, i])
    lo, hi = cc < 0, cc > K - 1
    if lo.any():
        out[:, lo] = R[:, [0]] + cc[None, lo] * np.maximum(R[:, [2]] - R[:, [0]], EPS)
    if hi.any():
        out[:, hi] = R[:, [-1]] + (cc[None, hi] - (K - 1)) * np.maximum(R[:, [-1]] - R[:, [-3]], EPS)
    out = np.maximum(out, -1.0)
    out[:, np.isnan(c)] = np.nan
    return out


def _wq(a, pres, levels):
    """Row-wise quantiles of a (n,N) over present samples -> (n,len(levels))."""
    x = np.where(pres, a, np.nan)
    allnan = ~pres.any(1)
    x[allnan] = 0.0
    return np.nanquantile(x, levels, axis=1).T


C10 = [0.02, 0.04, 0.07, 0.10, 0.13, 0.17, 0.21, 0.26, 0.31, 0.37, 0.44]
C50 = [0.26, 0.32, 0.37, 0.41, 0.45, 0.50, 0.55, 0.59, 0.63, 0.68, 0.74]
C90 = [1 - v for v in C10]


def solve(R, pool, passes=2, return_obj=False):
    """R (n,3,7) sorted knots, pool (N,3) positions (NaN = result not measured).
    Returns P (n,3,3) maximising the mean entry score over the replayed outcomes."""
    n = R.shape[0]
    A = np.stack([decode(R[:, k], pool[:, k]) for k in range(3)], 2)      # (n,N,3)
    pres = ~np.isnan(A)
    a = np.where(pres, A, 0.0)
    npres = np.maximum(pres.sum(2), 1)
    scale = np.maximum((np.abs(a) * pres).sum(2) / npres, 0.01)
    full = pres[:, :, 2]
    ae = a[:, :, 2]
    st = np.where(np.abs(ae) < 0.005, 0, np.sign(ae))
    P = np.stack([_wq(a[:, :, k], pres[:, :, k], QS) for k in range(3)], 1)   # (n,3,3)
    for k in range(3):       # a metric never present in the pool: fall back to the knots
        dead = ~pres[:, :, k].any(1)
        P[dead, k] = R[dead, k][:, [1, 3, 5]]

    def pin_m(k, Pk):
        d = a[:, :, k][:, :, None] - Pk[:, None, :]
        q = np.array(QS)[None, None, :]
        return (np.maximum(q * d, (q - 1) * d).sum(2)) * pres[:, :, k]

    def cov_m(k, Pk):
        x = a[:, :, k]
        c = ((Pk[:, [0]] <= x) & (x <= Pk[:, [2]])).astype(float)
        return np.maximum(0.0, c - 0.5 * np.minimum(1.0, np.maximum(0.0, Pk[:, [2]] - Pk[:, [0]]))) * pres[:, :, k]

    def eff_terms(p50):
        sp = np.where(np.abs(p50) < 0.005, 0, np.sign(p50))[:, None]
        d = np.where(sp != st, 0.0, np.where(sp == 0, 0.5, 1.0))
        g = np.maximum(0.0, 1.0 - np.abs(p50[:, None] - ae) / 0.40)
        return d, g

    pins = [pin_m(k, P[:, k]) for k in range(3)]
    covs = [cov_m(k, P[:, k]) for k in range(3)]
    dr, gl = eff_terms(P[:, 2, 1])

    def total(pins_, covs_, dr_, gl_):
        L = (pins_[0] + pins_[1] + pins_[2]) / (3 * npres)
        qn = np.maximum(0.0, 1.0 - L / scale)
        cv = (covs_[0] + covs_[1] + covs_[2]) / npres
        s = np.where(full, (0.5 * qn + 0.1 * cv + 0.15 * dr_ + 0.15 * gl_) / 0.9, (0.5 * qn + 0.1 * cv) / 0.6)
        return np.clip(s, 0, 1).mean(1)

    best = total(pins, covs, dr, gl)
    rows = np.arange(n)
    for _ in range(passes):
        for k in range(3):
            if not pres[:, :, k].any():
                continue
            for j, levels in ((1, C50), (0, C10), (2, C90)):
                cand = _wq(a[:, :, k], pres[:, :, k], levels)
                if k == 2 and j == 1:
                    cand = np.concatenate([cand, np.full((n, 1), 0.006), np.full((n, 1), -0.006)], 1)
                if j == 0:
                    cand = np.minimum(cand, P[:, k, [1]])
                elif j == 2:
                    cand = np.maximum(cand, P[:, k, [1]])
                else:
                    cand = np.clip(cand, P[:, k, [0]], P[:, k, [2]])
                for ci in range(cand.shape[1]):
                    Pk = P[:, k].copy()
                    Pk[:, j] = cand[:, ci]
                    pk, ck = pin_m(k, Pk), cov_m(k, Pk)
                    d2, g2 = eff_terms(Pk[:, 1]) if (k == 2 and j == 1) else (dr, gl)
                    pl, cl = list(pins), list(covs)
                    pl[k], cl[k] = pk, ck
                    val = total(pl, cl, d2, g2)
                    up = val > best + 1e-12
                    if up.any():
                        P[up, k, j] = cand[up, ci]
                        best = np.where(up, val, best)
                        pins[k] = np.where(up[:, None], pk, pins[k])
                        covs[k] = np.where(up[:, None], ck, covs[k])
                        if k == 2 and j == 1:
                            dr = np.where(up[:, None], d2, dr)
                            gl = np.where(up[:, None], g2, gl)
    P = np.round(P, 6)
    return (P, best) if return_obj else P


def solve_chunks(R, pool, chunk=1500, passes=2):
    return np.concatenate([solve(R[i:i + chunk], pool, passes) for i in range(0, len(R), chunk)], 0) if len(R) else np.zeros((0, 3, 3))


# ---------------------------------------------------------------- solve on explicit outcome samples
L10 = [0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.36, 0.43, 0.50]
L50 = [0.10, 0.18, 0.26, 0.32, 0.38, 0.44, 0.50, 0.56, 0.62, 0.68, 0.74, 0.82, 0.90]
L90 = [1 - v for v in L10]
STARTS = [(0.10, 0.50, 0.90), (0.25, 0.50, 0.75), (0.40, 0.50, 0.60), (0.05, 0.05, 0.05), (0.15, 0.15, 0.15),
          (0.30, 0.30, 0.30), (0.50, 0.50, 0.50), (0.70, 0.70, 0.70), (0.85, 0.85, 0.85), (0.05, 0.20, 0.50), (0.50, 0.80, 0.95)]


class _Obj:
    """Exact entry score averaged over outcome samples A (n,N,3), NaN = not measured."""

    def __init__(self, A):
        self.pres = ~np.isnan(A)
        self.a = np.where(self.pres, A, 0.0)
        self.npres = np.maximum(self.pres.sum(2), 1)
        self.scale = np.maximum((np.abs(self.a) * self.pres).sum(2) / self.npres, 0.01)
        self.full = self.pres[:, :, 2]
        self.ae = self.a[:, :, 2]
        self.st = np.where(np.abs(self.ae) < 0.005, 0, np.sign(self.ae))
        self.valid = self.pres.any(2)
        self.nvalid = np.maximum(self.valid.sum(1), 1)

    def pin(self, k, Pk):
        x = self.a[:, :, k]
        out = np.zeros_like(x)
        for j, q in enumerate(QS):
            d = x - Pk[:, [j]]
            out += np.maximum(q * d, (q - 1) * d)
        return out * self.pres[:, :, k]

    def cov(self, k, Pk):
        x = self.a[:, :, k]
        c = ((Pk[:, [0]] <= x) & (x <= Pk[:, [2]])).astype(float)
        return np.maximum(0.0, c - 0.5 * np.minimum(1.0, np.maximum(0.0, Pk[:, [2]] - Pk[:, [0]]))) * self.pres[:, :, k]

    def eff(self, p50):
        sp = np.where(np.abs(p50) < 0.005, 0, np.sign(p50))[:, None]
        d = np.where(sp != self.st, 0.0, np.where(sp == 0, 0.5, 1.0))
        g = np.maximum(0.0, 1.0 - np.abs(p50[:, None] - self.ae) / 0.40)
        return d, g

    def total(self, pins, covs, dr, gl):
        L = (pins[0] + pins[1] + pins[2]) / (3 * self.npres)
        qn = np.maximum(0.0, 1.0 - L / self.scale)
        cv = (covs[0] + covs[1] + covs[2]) / self.npres
        s = np.where(self.full, (0.5 * qn + 0.1 * cv + 0.15 * dr + 0.15 * gl) / 0.9, (0.5 * qn + 0.1 * cv) / 0.6)
        return (np.clip(s, 0, 1) * self.valid).sum(1) / self.nvalid


def solve_samples(A, passes=2, return_obj=False):
    """A (n,N,3) outcome samples -> P (n,3,3) maximising the mean exact entry score."""
    n = A.shape[0]
    o = _Obj(A)
    P = np.zeros((n, 3, 3))
    rows = np.arange(n)
    # metric by metric: best of several starting shapes, the other metrics at their plain quantiles
    base = np.stack([_wq(o.a[:, :, k], o.pres[:, :, k], QS) for k in range(3)], 1)
    P[:] = base
    pins = [o.pin(k, P[:, k]) for k in range(3)]
    covs = [o.cov(k, P[:, k]) for k in range(3)]
    dr, gl = o.eff(P[:, 2, 1])
    best = o.total(pins, covs, dr, gl)

    def try_(k, Pk, best, pins, covs, dr, gl):
        pk, ck = o.pin(k, Pk), o.cov(k, Pk)
        d2, g2 = o.eff(Pk[:, 1]) if k == 2 else (dr, gl)
        pl, cl = list(pins), list(covs)
        pl[k], cl[k] = pk, ck
        val = o.total(pl, cl, d2, g2)
        up = val > best + 1e-12
        if up.any():
            P[up, k] = Pk[up]
            best = np.where(up, val, best)
            pins[k] = np.where(up[:, None], pk, pins[k])
            covs[k] = np.where(up[:, None], ck, covs[k])
            if k == 2:
                dr = np.where(up[:, None], d2, dr)
                gl = np.where(up[:, None], g2, gl)
        return best, dr, gl

    for k in range(3):
        if not o.pres[:, :, k].any():
            continue
        for st in STARTS[1:]:
            best, dr, gl = try_(k, _wq(o.a[:, :, k], o.pres[:, :, k], st), best, pins, covs, dr, gl)
    for _ in range(passes):
        for k in range(3):
            if not o.pres[:, :, k].any():
                continue
            for j, levels in ((0, L10), (1, L50), (2, L90)):
                cand = _wq(o.a[:, :, k], o.pres[:, :, k], levels)
                if k == 2 and j == 1:
                    cand = np.concatenate([cand, np.full((n, 1), 0.006), np.full((n, 1), -0.006)], 1)
                for ci in range(cand.shape[1]):
                    Pk = P[:, k].copy()
                    v = cand[:, ci]
                    if j == 0:
                        v = np.minimum(v, Pk[:, 1])
                    elif j == 2:
                        v = np.maximum(v, Pk[:, 1])
                    else:
                        v = np.clip(v, Pk[:, 0], Pk[:, 2])
                    Pk[:, j] = v
                    best, dr, gl = try_(k, Pk, best, pins, covs, dr, gl)
    P = np.round(P, 6)
    return (P, best) if return_obj else P


def decode_rows(R, c):
    """Like decode, but every row has its own positions: R (n,7), c (n,N) -> (n,N)."""
    K = R.shape[1]
    cc = np.nan_to_num(c, nan=3.0)
    i = np.clip(np.floor(cc), 0, K - 2).astype(int)
    fr = np.clip(cc - i, 0, 1)
    r0 = np.take_along_axis(R, i, 1)
    r1 = np.take_along_axis(R, i + 1, 1)
    out = r0 + fr * (r1 - r0)
    lo, hi = cc < 0, cc > K - 1
    out = np.where(lo, R[:, [0]] + cc * np.maximum(R[:, [2]] - R[:, [0]], EPS), out)
    out = np.where(hi, R[:, [-1]] + (cc - (K - 1)) * np.maximum(R[:, [-1]] - R[:, [-3]], EPS), out)
    out = np.maximum(out, -1.0)
    return np.where(np.isnan(c), np.nan, out)


# ---------------------------------------------------------------- v2 fast exact weighted solver (SN21 #1)
_L10_V2 = np.array([0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.36, 0.43, 0.50], dtype=np.float64)
_L50_V2 = np.array([0.10, 0.16, 0.22, 0.28, 0.34, 0.39, 0.44, 0.48, 0.52, 0.56, 0.61, 0.66, 0.72, 0.78, 0.84, 0.90], dtype=np.float64)
_L90_V2 = 1.0 - _L10_V2
_EFF_ABS = np.array([-0.25, -0.18, -0.12, -0.08, -0.05, -0.03, -0.015, -0.006, 0.0,
                     0.006, 0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25], dtype=np.float32)
_ALL_LV = np.unique(np.concatenate([
    np.array([0.1, 0.5, 0.9]), _L10_V2, _L50_V2, _L90_V2,
    np.array([v for st in STARTS for v in st]),
]))
_IDX_BASE = np.searchsorted(_ALL_LV, [0.1, 0.5, 0.9])
_IDX_STARTS = [np.searchsorted(_ALL_LV, st) for st in STARTS[1:]]
_IDX_L10 = np.searchsorted(_ALL_LV, _L10_V2)
_IDX_L50 = np.searchsorted(_ALL_LV, _L50_V2)
_IDX_L90 = np.searchsorted(_ALL_LV, _L90_V2)


def _precompute_wquants(x, w, all_levels):
    """Row-wise weighted quantiles over positive-weight entries only (batch/chunk-size invariant, deterministic)."""
    n = x.shape[0]
    out = np.zeros((n, len(all_levels)), dtype=np.float32)
    for i in range(n):
        nz = w[i] > 0.0
        if not nz.any():
            continue
        xi = x[i, nz]
        wi = w[i, nz].astype(np.float64)
        o = np.argsort(xi, kind="stable")
        xs = xi[o]
        cw = np.cumsum(wi[o], dtype=np.float64)
        tot = cw[-1]
        if tot > 0.0:
            out[i] = np.interp(all_levels, cw / tot, xs)
    return out


def pack_unique_ids(ids, A_pool, R_pool=None, R_query=None, tau=None, gamma=1.0, max_keep=320, sd=None):
    """Deduplicate neighbour ids (n, N_raw) -> padded (A_u (n, U, 3), W_u (n, U)) with knot-distance kernel.
    Uses stable argsort for 100% deterministic cross-architecture tie-breaking."""
    n = ids.shape[0]
    u_list, w_list = [], []
    if tau is not None and R_pool is not None and R_query is not None:
        if sd is None:
            sd = np.maximum(np.nanstd(R_pool, axis=0), 0.05)
        Rn_p = np.nan_to_num(R_pool / sd[None, :], 0.0).astype(np.float32)
        Rn_q = np.nan_to_num(R_query / sd[None, :], 0.0).astype(np.float32)
        inv2t2 = np.float32(1.0 / (2.0 * float(tau) * float(tau)))
    else:
        Rn_p = Rn_q = None

    for i in range(n):
        u, cnt = np.unique(ids[i], return_counts=True)
        w = cnt.astype(np.float64)
        if gamma != 1.0:
            w = w ** gamma
        if Rn_p is not None:
            diff = Rn_p[u] - Rn_q[i][None, :]
            d2 = np.mean(diff * diff, axis=1, dtype=np.float64)
            w = w * np.exp(-d2 * float(inv2t2))
        if max_keep and len(u) > max_keep:
            top = np.argsort(-w, kind="stable")[:max_keep]
            u = u[top]
            w = w[top]
        u_list.append(u)
        w_list.append(w)

    max_u = max(len(u) for u in u_list) if n else 0
    A_u = np.full((n, max_u, 3), np.nan, dtype=np.float32)
    W_u = np.zeros((n, max_u), dtype=np.float32)
    for i, (u, w) in enumerate(zip(u_list, w_list)):
        m = len(u)
        A_u[i, :m] = A_pool[u]
        W_u[i, :m] = w
    return A_u, W_u


def solve_weighted(A, W_s=None, passes=2, fine_eff=True, local_zoom=True):
    """A (n, N, 3) outcomes (NaN=missing), W_s (n, N) >= 0 sample weights -> P (n, 3, 3) float64."""
    A32 = np.asarray(A, dtype=np.float32)
    n = A32.shape[0]
    pres = ~np.isnan(A32)
    a = np.where(pres, A32, np.float32(0.0))
    npres = np.maximum(pres.sum(2), 1).astype(np.float32)
    scale = np.maximum((np.abs(a) * pres).sum(2) / npres, np.float32(0.01))
    full = pres[:, :, 2]
    ae = a[:, :, 2]
    st = np.where(np.abs(ae) < np.float32(0.005), np.int8(0), np.sign(ae).astype(np.int8))
    valid = pres.any(2)
    ws = valid.astype(np.float32) if W_s is None else (np.asarray(W_s, dtype=np.float32) * valid)
    ws_n = ws / np.maximum(ws.sum(1, keepdims=True), np.float32(1e-12))

    Qtab = [_precompute_wquants(a[:, :, k], ws * pres[:, :, k], _ALL_LV) for k in range(3)]

    f01, f05, f09 = np.float32(0.1), np.float32(0.5), np.float32(0.9)
    inv_3npres = np.float32(1.0) / (np.float32(3.0) * npres)
    inv_npres = np.float32(1.0) / npres
    inv_scale = np.float32(1.0) / scale
    inv_040 = np.float32(1.0 / 0.40)
    w_qf, w_cf, w_df, w_gf = np.float32(0.5 / 0.9), np.float32(0.1 / 0.9), np.float32(0.15 / 0.9), np.float32(0.15 / 0.9)
    w_qp, w_cp = np.float32(0.5 / 0.6), np.float32(0.1 / 0.6)

    def pin(k, Pk):
        x = a[:, :, k]
        d0 = x - Pk[:, 0:1]
        d1 = x - Pk[:, 1:2]
        d2 = x - Pk[:, 2:3]
        out = (np.maximum(f01 * d0, (f01 - np.float32(1.0)) * d0)
               + np.maximum(f05 * d1, (f05 - np.float32(1.0)) * d1)
               + np.maximum(f09 * d2, (f09 - np.float32(1.0)) * d2))
        return out * pres[:, :, k]

    def cov(k, Pk):
        x = a[:, :, k]
        c = ((Pk[:, 0:1] <= x) & (x <= Pk[:, 2:3])).astype(np.float32)
        pen = f05 * np.minimum(np.float32(1.0), np.maximum(np.float32(0.0), Pk[:, 2:3] - Pk[:, 0:1]))
        return np.maximum(np.float32(0.0), c - pen) * pres[:, :, k]

    def eff(p50):
        sp = np.where(np.abs(p50) < np.float32(0.005), np.int8(0), np.sign(p50).astype(np.int8))[:, None]
        d = np.where(sp != st, np.float32(0.0), np.where(sp == 0, f05, np.float32(1.0)))
        g = np.maximum(np.float32(0.0), np.float32(1.0) - np.abs(p50[:, None] - ae) * inv_040)
        return d, g

    def total(pins, covs, dr, gl):
        L = (pins[0] + pins[1] + pins[2]) * inv_3npres
        qn = np.maximum(np.float32(0.0), np.float32(1.0) - L * inv_scale)
        cv = (covs[0] + covs[1] + covs[2]) * inv_npres
        s = np.where(full, w_qf * qn + w_cf * cv + w_df * dr + w_gf * gl, w_qp * qn + w_cp * cv)
        return (np.clip(s, np.float32(0.0), np.float32(1.0)) * ws_n).sum(1, dtype=np.float64)

    P = np.stack([Qtab[k][:, _IDX_BASE] for k in range(3)], 1).astype(np.float32)
    pins = [pin(k, P[:, k]) for k in range(3)]
    covs = [cov(k, P[:, k]) for k in range(3)]
    dr, gl = eff(P[:, 2, 1])
    best = total(pins, covs, dr, gl)

    def try_(k, Pk, best, pins, covs, dr, gl):
        pk, ck = pin(k, Pk), cov(k, Pk)
        d2, g2 = eff(Pk[:, 1]) if k == 2 else (dr, gl)
        pl, cl = list(pins), list(covs)
        pl[k], cl[k] = pk, ck
        val = total(pl, cl, d2, g2)
        up = val > best + 1e-10
        if up.any():
            P[up, k] = Pk[up]
            best = np.where(up, val, best)
            pins[k] = np.where(up[:, None], pk, pins[k])
            covs[k] = np.where(up[:, None], ck, covs[k])
            if k == 2:
                dr = np.where(up[:, None], d2, dr)
                gl = np.where(up[:, None], g2, gl)
        return best, dr, gl

    for k in range(3):
        if not pres[:, :, k].any():
            continue
        for si in _IDX_STARTS:
            best, dr, gl = try_(k, Qtab[k][:, si], best, pins, covs, dr, gl)

    for _ in range(passes):
        for k in range(3):
            if not pres[:, :, k].any():
                continue
            for j, idxs in ((1, _IDX_L50), (0, _IDX_L10), (2, _IDX_L90)):
                cand = Qtab[k][:, idxs]
                if k == 2 and j == 1 and fine_eff:
                    cand = np.concatenate([cand, np.broadcast_to(_EFF_ABS[None, :], (n, len(_EFF_ABS)))], 1)
                for ci in range(cand.shape[1]):
                    Pk = P[:, k].copy()
                    v = cand[:, ci]
                    if j == 0:
                        Pk[:, 0] = np.minimum(v, Pk[:, 1])
                    elif j == 2:
                        Pk[:, 2] = np.maximum(v, Pk[:, 1])
                    else:
                        Pk[:, 1] = v
                        Pk[:, 0] = np.minimum(Pk[:, 0], v)
                        Pk[:, 2] = np.maximum(Pk[:, 2], v)
                    best, dr, gl = try_(k, Pk, best, pins, covs, dr, gl)
            if local_zoom:
                lo_d = P[:, k, 1] - P[:, k, 0]
                hi_d = P[:, k, 2] - P[:, k, 1]
                for fac in (np.float32(0.75), np.float32(0.88), np.float32(0.94),
                            np.float32(1.07), np.float32(1.16), np.float32(1.30)):
                    Pk = P[:, k].copy()
                    Pk[:, 0] = P[:, k, 1] - fac * lo_d
                    Pk[:, 2] = P[:, k, 1] + fac * hi_d
                    best, dr, gl = try_(k, Pk, best, pins, covs, dr, gl)
                for step in (np.float32(-0.04), np.float32(-0.02), np.float32(-0.008),
                             np.float32(0.008), np.float32(0.02), np.float32(0.04)):
                    Pk = P[:, k].copy()
                    v = Pk[:, 1] + step
                    Pk[:, 1] = v
                    Pk[:, 0] = np.minimum(Pk[:, 0], v)
                    Pk[:, 2] = np.maximum(Pk[:, 2], v)
                    best, dr, gl = try_(k, Pk, best, pins, covs, dr, gl)
    return np.round(P.astype(np.float64), 6)
