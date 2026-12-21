from datetime import date

import numpy as np

from . import settings
from .discover import labels_for, population
from .library import ACTIVE
from .literals import FeatureBank
from .stats import beta_summary
from .util import parse_day


def _prior(entry):
    hold = entry.get("holdout", {})
    p = float(hold.get("p", 0.5))
    m = min(float(hold.get("dates", 0)), settings.PRIOR_DATES_CAP)
    return 1.0 + p * m, 1.0 + (1.0 - p) * m


def update(grid, library, today=None):
    today = parse_day(today or str(grid.dates[-1]))
    bank = FeatureBank(grid)
    cache = {}
    labels = {kind: labels_for(grid, kind) for kind in ("entry", "exit")}
    pops = {kind: population(grid, kind) for kind in ("entry", "exit")}
    last = grid.T - 1
    matches = {}
    for entry in library.get("patterns", []):
        if entry.get("status") not in ACTIVE:
            continue
        kind = entry["kind"]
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
        a0, b0 = _prior(entry)
        wins = float(np.sum(fractions))
        posterior = beta_summary(a0 + wins, b0 + len(fractions) - wins)
        occurrences = int((mask & live_rows[:, None]).sum())
        entry["live"] = {"dates_resolved": len(fractions), "outcomes": int(resolved.sum()),
                         "occurrences": occurrences, "date_win_mean": (wins / len(fractions)) if fractions else None,
                         "posterior": posterior, "as_of": str(today)}
        status = entry.get("status")
        if len(fractions) >= settings.CONFIRM_MIN_DATES and posterior["p_above_half"] < settings.RETIRE_PROB:
            entry["status"] = "retired"
            entry["retired_on"] = str(today)
        elif (status == "probation" and entry.get("probation_until") and today >= parse_day(entry["probation_until"])
              and len(fractions) >= settings.CONFIRM_MIN_DATES and posterior["mean"] > 0.5):
            entry["status"] = "confirmed"
            entry["confirmed_on"] = str(today)
        hit_cols = np.nonzero(mask[last])[0]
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
