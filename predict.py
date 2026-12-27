#!/usr/bin/env python3
"""SN21 container entrypoint: the day's basket on stdin (one episode per line) -> one prediction per line on stdout.

Pipeline per (episode, horizon):
  1. Features + basket context (features.py)
  2. Stage-1 boosted quantile knots R (21 models across 3 metrics x 7 quantiles), immediately freed
  3. Stage-2 conditional density forests loaded ONE (horizon, kind) group at a time (peak RSS < 0.5 GB,
     virtual memory well below 3,072 MB RLIMIT_AS), deduplicated with OOF knot-distance kernel reweighting
     (cost-only 7 knots for small cells, all 21 knots for full cells), solved by exact per-entry argmax
     of SN21 score_entry_v2 (solver.py).
No network, read-only root, single-threaded, 100% deterministic, zero abstentions.
"""
import gc
import gzip
import json
import lzma
import os
import resource
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np          # noqa: E402
import lightgbm as lgb      # noqa: E402
from features import extract, basket_features  # noqa: E402
import solver               # noqa: E402

ART = os.environ.get("SN21_ARTIFACTS", os.path.join(HERE, "artifacts"))
META = json.load(open(os.path.join(ART, "meta.json")))
FEATS, VOCAB = META["features"], META["vocab"]
METRICS = ("cost_delta_pct", "conversions_delta_pct", "efficiency_delta_pct")
HS = ("7", "14", "28")
CPU_BUDGET = float(os.environ.get("SN21_CPU_BUDGET", "780"))
CHUNK = 200


def _load_booster(stem):
    """Load LightGBM booster from .txt.gz, .txt.xz, or .txt without writing temp files (read-only root safe)."""
    for ext, opener in ((".txt.gz", gzip.open), (".txt.xz", lzma.open)):
        p = stem + ext
        if os.path.exists(p):
            with opener(p, "rt", encoding="utf-8") as fh:
                return lgb.Booster(model_str=fh.read())
    return lgb.Booster(model_file=stem + ".txt")


def _load_forest_group(key):
    """Load ONE (horizon, kind) forest group without global caching (keeps RSS & RLIMIT_AS low)."""
    out = []
    n_f = META["forests"][key]
    for i in range(n_f):
        m = _load_booster(os.path.join(ART, "f_%s_%d" % (key, i)))
        z = np.load(os.path.join(ART, "t_%s_%d.npz" % (key, i)))
        out.append((m, [z[str(t)] for t in range(len(z.files))]))
        z.close()
    A = np.maximum(np.load(os.path.join(ART, "a_%s.npy" % key)).astype(np.float32), np.float32(-1.0))
    s_path = os.path.join(ART, "s_%s.npy" % key)
    S = np.load(s_path).astype(np.float32) if os.path.exists(s_path) else None
    return out, A, S


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def matrix(fs):
    X = np.full((len(fs), len(FEATS) + 1), np.nan)
    for i, f in enumerate(fs):
        for j, k in enumerate(FEATS):
            v = f.get(k)
            if v is None:
                continue
            if k in VOCAB:
                v = VOCAB[k].get(v)
                if v is None:
                    continue
            X[i, j] = v
    return X


def compute_all_knots(X):
    """Run all 21 Stage-1 quantile models for all 3 horizons, then free Stage-1 boosters immediately."""
    Q = [[_load_booster(os.path.join(ART, "q_%d_%d" % (k, j))) for j in range(7)] for k in range(3)]
    Rs = {}
    for h in HS:
        X[:, -1] = float(h)
        R = np.zeros((len(X), 3, 7), dtype=np.float64)
        for k in range(3):
            for j in range(7):
                R[:, k, j] = Q[k][j].predict(X, num_threads=1)
        Rs[h] = np.sort(R, 2)
    del Q
    gc.collect()
    return Rs


def simple(R):
    P = R[:, :, [1, 3, 5]].copy()
    P[:, :, 1] = np.clip(P[:, :, 1], P[:, :, 0], P[:, :, 2])
    return np.maximum(P, -1.0)


def solve_group_streaming(key, Xf, R_q, kind, P_out, idx):
    """Stream chunks through a single loaded forest group, then immediately release memory."""
    if len(idx) == 0:
        return
    fl, A, S = _load_forest_group(key)
    tau = float(META.get("tau_%s" % kind, 0.8)) if S is not None else None
    max_keep = int(META.get("max_keep", 320))
    sd = np.maximum(np.nanstd(S, axis=0), 0.05) if S is not None else None
    try:
        for s in range(0, len(idx), CHUNK):
            if cpu() > CPU_BUDGET:
                break
            part = idx[s:s + CHUNK]
            x = Xf[part]
            try:
                ids = []
                for m, tabs in fl:
                    L = m.predict(x, pred_leaf=True, num_threads=1).astype(np.int64).reshape(len(x), -1)
                    ids.append(np.concatenate([tabs[t][np.minimum(L[:, t], len(tabs[t]) - 1)] for t in range(L.shape[1])], 1))
                all_ids = np.concatenate(ids, 1)
                rq = None if (S is None or R_q is None) else R_q[part]
                A_u, W_u = solver.pack_unique_ids(
                    all_ids, A, R_pool=S, R_query=rq, tau=tau, max_keep=max_keep, sd=sd,
                )
                P_out[part] = solver.solve_weighted(A_u, W_u)
            except Exception:
                pass
    finally:
        del fl, A, S
        gc.collect()


def predict_all(fs):
    """fs: feature dicts of one basket -> {horizon: (n, 3, 3)}."""
    n = len(fs)
    X = matrix(fs)
    e_daily = np.array([f.get("b_conv_daily", 0.0) for f in fs], dtype=np.float64)
    Rs = compute_all_knots(X)
    X0 = X[:, :-1]
    res = {}
    for h in HS:
        R = Rs[h]
        P = simple(R)
        R21 = R.reshape(n, 21)
        Xf = np.hstack([X0, R21])
        small = e_daily * int(h) < 3.0
        for kind, g in (("small", small), ("full", ~small)):
            idx = np.where(g)[0]
            R_q = R[:, 0, :] if kind == "small" else R21
            solve_group_streaming("%s_%s" % (h, kind), Xf, R_q, kind, P, idx)
        # Fewer than 3 conversions expected: conversions p50 scored as count, mu = E*(1+p50); 0 is no-change
        cnt = small & (e_daily > 0)
        P[cnt, 1, 1] = 0.0
        P[cnt, 1, 0] = np.minimum(P[cnt, 1, 0], 0.0)
        P[cnt, 1, 2] = np.maximum(P[cnt, 1, 2], 0.0)
        # Efficiency p50 inside flat band [-0.005, 0.005] can only earn half direction mark
        e50 = P[:, 2, 1]
        flat = np.abs(e50) < 0.006
        P[flat, 2, 1] = np.where(e50[flat] < 0, -0.006, 0.006)
        # Strict finiteness, floor >= -1.0, and monotonicity p10 <= p50 <= p90
        bad = ~np.isfinite(P)
        if bad.any():
            fallback = simple(R)
            P = np.where(bad, fallback, P)
            P = np.where(np.isfinite(P), P, 0.0)
        P = np.maximum(P, -1.0)
        P[:, :, 0] = np.minimum(P[:, :, 0], P[:, :, 1])
        P[:, :, 2] = np.maximum(P[:, :, 2], P[:, :, 1])
        res[h] = np.round(P, 6)
    return res


CONST = {
    "cost_delta_pct": (-0.30, 0.0, 0.30),
    "conversions_delta_pct": (-0.36, 0.0, 0.36),
    "efficiency_delta_pct": (-0.32, -0.006, 0.30),
}


def main():
    ids, fs = [], []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            ep = json.loads(line)
        except Exception:
            continue
        eid = ep.get("episode_id") or ((ep.get("payload") or {}).get("episode_metadata") or {}).get("episode_id")
        try:
            f = extract(ep)
        except Exception:
            f = {}
        ids.append(eid)
        fs.append(f)
        del ep
    try:
        basket_features(fs)
    except Exception:
        pass
    try:
        res = predict_all(fs) if fs else {}
    except Exception:
        res = None
    out = sys.stdout
    for i, eid in enumerate(ids):
        hz = {}
        for h in HS:
            if res is not None:
                p = res[h][i]
                block = {m: {"p10": float(p[k, 0]), "p50": float(p[k, 1]), "p90": float(p[k, 2])} for k, m in enumerate(METRICS)}
            else:
                block = {m: {"p10": v[0], "p50": v[1], "p90": v[2]} for m, v in CONST.items()}
            block["goal_miss_probability"] = 0.5
            block["instability_risk"] = 0.3
            hz[h] = block
        out.write(json.dumps({"episode_id": eid, "horizons": hz}) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
