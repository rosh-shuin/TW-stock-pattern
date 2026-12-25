import warnings

import numpy as np

from . import settings
from .discover import labels_for, population
from .library import ACTIVE
from .literals import FeatureBank
from .stats import beta_summary, normal_sf
from .util import parse_day


def _prior(entry, breakeven):
    hold = entry.get("holdout", {})
    p = float(hold.get("p", breakeven))
    m = min(float(hold.get("dates", 0)), settings.PRIOR_DATES_CAP)
    return 1.0 + p * m, 1.0 + (1.0 - p) * m


def forward_moves(grid):
    T, S = grid.T, grid.S
    moves = {}
    for h in settings.HORIZONS:
        f = np.full((T, S), np.nan, dtype=np.float64)
        f[:T - h] = np.where(grid.seg[h:] == grid.seg[:T - h], grid.P[h:] - grid.P[:T - h], np.nan)
        moves[h] = f
    longest = max(settings.HORIZONS)
    low = np.full((T, S), np.nan)
    high = np.full((T, S), np.nan)
    for k in range(1, longest + 1):
        d = np.where(grid.seg[k:] == grid.seg[:T - k], grid.P[k:] - grid.P[:T - k], np.nan)
        low[:T - k] = np.fmin(low[:T - k], d)
        high[:T - k] = np.fmax(high[:T - k], d)
    full = np.isfinite(moves[longest])
    low[~full], high[~full] = np.nan, np.nan
    return moves, low, high


def _horizon_tables(grid, pops, moves, low, high):
    tables = {}
    longest = max(settings.HORIZONS)
    for kind in ("entry", "exit"):
        if kind == "entry":
            values = {h: np.expm1(m) - settings.ROUND_TRIP_COST for h, m in moves.items()}
            adverse = np.expm1(np.minimum(low, 0.0))
            good = values[longest] > 0
        else:
            values = {h: np.expm1(m) for h, m in moves.items()}
            adverse = np.expm1(np.maximum(high, 0.0))
            good = values[longest] < 0
        pop = pops[kind] & np.isfinite(values[longest])
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            base_median = np.nanmedian(np.where(pop, values[longest], np.nan), axis=1)
            base_good = np.nanmean(np.where(pop, good, np.nan), axis=1)
        tables[kind] = {"values": values, "adverse": adverse, "good": good, "base_median": base_median,
                        "base_good": base_good}
    return tables


def _horizon(table, mask, start, kind):
    longest = max(settings.HORIZONS)
    rows = np.zeros(mask.shape[0], dtype=bool)
    rows[start:] = True
    out = {"ret": {}}
    for h, values in table["values"].items():
        obs = mask & rows[:, None] & np.isfinite(values)
        out["ret"][str(h)] = float(np.median(values[obs])) if obs.any() else None
    obs = mask & rows[:, None] & np.isfinite(table["values"][longest])
    t_idx = np.nonzero(obs)[0]
    out["n"] = int(obs.sum())
    if not out["n"]:
        return out
    adverse = table["adverse"][obs]
    out["good"] = float(table["good"][obs].mean())
    out["base_median"] = float(np.nanmean(table["base_median"][t_idx]))
    out["base_good"] = float(np.nanmean(table["base_good"][t_idx]))
    out["adverse_median"] = float(np.median(adverse))
    out["adverse_tail"] = float(np.quantile(adverse, 0.1 if kind == "entry" else 0.9))
    return out


def update(grid, library, today=None):
    today = parse_day(today or str(grid.dates[-1]))
    bank = FeatureBank(grid)
    cache = {}
    labels = {kind: labels_for(grid, kind) for kind in ("entry", "exit")}
    pops = {kind: population(grid, kind) for kind in ("entry", "exit")}
    last = grid.T - 1
    bases = {}
    for kind in ("entry", "exit"):
        known = pops[kind] & np.isfinite(labels[kind])
        count = known.sum(axis=1)
        bases[kind] = np.where(known, labels[kind], 0.0).sum(axis=1) / np.maximum(count, 1)
    moves, low, high = forward_moves(grid)
    tables = _horizon_tables(grid, pops, moves, low, high)
    starts = {kind: grid.index_of(v["holdout_range"][0])
              for kind, v in ((library.get("runs") or [{}])[-1].get("summary") or {}).items() if v.get("holdout_range")}
    matches = {}
    for entry in library.get("patterns", []):
        if entry.get("status") not in ACTIVE:
            continue
        kind = entry["kind"]
        breakeven = settings.BREAKEVEN[kind]
        mask = pops[kind].copy()
        for lid in entry["literals"]:
            if lid not in cache:
                cache[lid] = bank.matrix(lid)
            mask &= cache[lid]
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        y = labels[kind]
        start = grid.index_of(entry.get("live_start") or str(grid.dates[-1]))
        live_rows = np.zeros(grid.T, dtype=bool)
        live_rows[start:] = True
        resolved = mask & np.isfinite(y) & live_rows[:, None]
        rows = np.nonzero(resolved.any(axis=1))[0]
        fractions = [float(np.mean(y[t][resolved[t]])) for t in rows]
        a0, b0 = _prior(entry, breakeven)
        wins = float(np.sum(fractions))
        posterior = beta_summary(a0 + wins, b0 + len(fractions) - wins, breakeven)
        edges = np.asarray(fractions) - bases[kind][rows]
        edge_mean = float(edges.mean()) if len(edges) else None
        edge_se = float(edges.std(ddof=1) / np.sqrt(len(edges))) if len(edges) > 1 else None
        edge_pos = (normal_sf(-edge_mean / edge_se) if edge_se else float(edge_mean > 0)) if edge_mean is not None else None
        occurrences = int((mask & live_rows[:, None]).sum())
        entry["live"] = {"dates_resolved": len(fractions), "outcomes": int(resolved.sum()),
                         "occurrences": occurrences, "date_win_mean": (wins / len(fractions)) if fractions else None,
                         "date_base_mean": float(bases[kind][rows].mean()) if len(rows) else None,
                         "posterior": posterior, "edge": {"mean": edge_mean, "se": edge_se, "p_positive": edge_pos},
                         "as_of": str(today)}
        status = entry.get("status")
        enough = len(fractions) >= settings.CONFIRM_MIN_DATES
        if enough and (posterior["p_above"] < settings.RETIRE_PROB or edge_pos < settings.RETIRE_PROB):
            entry["status"] = "retired"
            entry["retired_on"] = str(today)
        elif (status == "probation" and entry.get("probation_until") and today >= parse_day(entry["probation_until"])
              and enough and posterior["mean"] > breakeven and edge_mean > 0):
            entry["status"] = "confirmed"
            entry["confirmed_on"] = str(today)
        start = starts.get(kind, grid.index_of(entry.get("live_start") or str(grid.dates[-1])))
        entry["horizon"] = {"from": grid.date_str(min(start, grid.T - 1)), **_horizon(tables[kind], mask, start, kind)}
        hit_cols = np.nonzero(mask[last])[0]
        entry["today"] = {"date": str(today), "stocks": [str(grid.codes[j]) for j in hit_cols]}
        matches[entry["id"]] = [
            {"code": str(grid.codes[j]), "name": grid.names.get(str(grid.codes[j]), ""),
             "market": grid.markets.get(str(grid.codes[j]), ""), "close": float(grid.close[last, j]),
             "disposal": bool(grid.disp[last, j])}
            for j in hit_cols
        ]
    library["patterns"] = [entry for entry in library.get("patterns", [])
                           if not (entry.get("status") == "retired" and not entry.get("probation_since"))]
    library["live_as_of"] = str(today)
    return library, matches
