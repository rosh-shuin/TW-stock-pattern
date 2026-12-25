import math

import numpy as np


def normal_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def clustered_batch(c, w, b, z):
    c = np.atleast_2d(c).astype(np.float64)
    w = np.atleast_2d(w).astype(np.float64)
    n = c.sum(axis=1)
    wins = w.sum(axis=1)
    base = c @ b
    safe = np.maximum(n, 1.0)
    p = wins / safe
    q = base / safe
    groups = (c > 0).sum(axis=1)
    adj = groups / np.maximum(groups - 1, 1)
    resid_p = w - p[:, None] * c
    var_p = (resid_p ** 2).sum(axis=1) / safe ** 2 * adj
    resid_e = (w - b[None, :] * c) - (p - q)[:, None] * c
    var_e = (resid_e ** 2).sum(axis=1) / safe ** 2 * adj
    se_p = np.sqrt(np.maximum(var_p, 0.0))
    se_e = np.sqrt(np.maximum(var_e, 0.0))
    return {"n": n, "wins": wins, "p": p, "q": q, "dates": groups, "se_p": se_p, "se_e": se_e,
            "lb_p": p - z * se_p, "lb_e": (p - q) - z * se_e}


def two_way(y, base, date_id, stock_id, threshold=0.5):
    n = len(y)
    if n == 0:
        return None
    p = float(y.mean())
    q = float(base.mean())
    out = {"n": n, "p": p, "q": q, "dates": int(len(np.unique(date_id))), "stocks": int(len(np.unique(stock_id)))}
    for key, resid in (("p", y - p), ("e", (y - base) - (p - q))):
        by_date = np.bincount(date_id, weights=resid)
        by_stock = np.bincount(stock_id, weights=resid)
        v_date = float((by_date ** 2).sum())
        v_stock = float((by_stock ** 2).sum())
        v_obs = float((resid ** 2).sum())
        var = (v_date + v_stock - v_obs) / n ** 2
        var = max(var, v_date / n ** 2, v_stock / n ** 2)
        out[f"se_{key}"] = math.sqrt(max(var, 0.0))
    out["z_p"] = (p - threshold) / out["se_p"] if out["se_p"] > 0 else 0.0
    out["z_e"] = (p - q) / out["se_e"] if out["se_e"] > 0 else 0.0
    out["pval_p"] = normal_sf(out["z_p"])
    out["pval_e"] = normal_sf(out["z_e"])
    out["pval"] = max(out["pval_p"], out["pval_e"])
    return out


def benjamini_hochberg(pvalues, q):
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = q * np.arange(1, m + 1) / m
    passed = ranked <= thresholds
    keep = np.zeros(m, dtype=bool)
    if passed.any():
        cutoff = np.nonzero(passed)[0].max()
        keep[order[: cutoff + 1]] = True
    return keep


def wilson(wins, n, z=1.96):
    if n <= 0:
        return (math.nan, math.nan)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def beta_summary(a, b, threshold=0.5):
    mean = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    sd = math.sqrt(var)
    prob_above = normal_sf((threshold - mean) / sd) if sd > 0 else float(mean > threshold)
    return {"mean": mean, "lo": max(0.0, mean - 1.645 * sd), "hi": min(1.0, mean + 1.645 * sd), "p_above": prob_above}
