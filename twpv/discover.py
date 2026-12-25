import numpy as np

from . import settings
from .bits import BitIndex
from .labels import entry_labels, exit_labels
from .literals import FeatureBank, describe, info, literal_ids
from .search import BeamSearch
from .stats import benjamini_hochberg, two_way, wilson


class InsufficientData(RuntimeError):
    pass


def population(grid, kind):
    return grid.elig if kind == "entry" else grid.exit_pop


def labels_for(grid, kind):
    return entry_labels(grid) if kind == "entry" else exit_labels(grid)


def split_rows(mask, T, cap):
    rows = np.nonzero(mask.any(axis=1))[0]
    if len(rows) == 0:
        raise InsufficientData("no eligible observations")
    first = int(rows.min())
    end = T - 1 - cap
    usable = end - first + 1 - settings.EMBARGO
    hold = int(round(usable * settings.HOLDOUT_FRACTION))
    train = usable - hold
    if train < settings.MIN_TRAIN_ROWS or hold < settings.MIN_HOLDOUT_ROWS:
        raise InsufficientData(f"need more history: train rows {train}, holdout rows {hold}")
    return (first, first + train), (first + train + settings.EMBARGO, end + 1)


def permute_within_dates(y, mask, seed):
    rng = np.random.default_rng(seed)
    out = y.copy()
    for t in range(y.shape[0]):
        cols = np.nonzero(mask[t])[0]
        if len(cols) > 1:
            out[t, cols] = rng.permutation(y[t, cols])
    return out


def _row_mask(shape, rows):
    mask = np.zeros(shape, dtype=bool)
    mask[rows[0]:rows[1]] = True
    return mask


def _literal_words(bank, index, ids, log):
    words = np.zeros((len(ids), index.n_words), dtype=np.uint64)
    for i, lid in enumerate(ids):
        words[i] = index.gather_pack(bank.matrix(lid))
        if (i + 1) % 200 == 0:
            log(f"  literals packed: {i + 1}/{len(ids)}")
    return words


def _holdout_stats(bank, index, patterns, grid, threshold):
    needed = sorted({lid for pattern in patterns for lid in pattern})
    packed = {lid: index.gather_pack(bank.matrix(lid)) for lid in needed}
    base = index.baseline[index.date_of_obs]
    results = []
    for pattern in patterns:
        words = packed[pattern[0]].copy()
        for lid in pattern[1:]:
            words &= packed[lid]
        hit = index.unpack(words)
        if not hit.any():
            results.append(None)
            continue
        stats = two_way(index.y[hit], base[hit], index.date_of_obs[hit], index.s[hit], threshold)
        lo, hi = wilson(stats["p"] * stats["n"], stats["n"])
        stats["wilson_lo"], stats["wilson_hi"] = lo, hi
        stats["ci_lo"] = stats["p"] - 1.96 * stats["se_p"]
        stats["ci_hi"] = stats["p"] + 1.96 * stats["se_p"]
        stats["edge_lo"] = (stats["p"] - stats["q"]) - 1.96 * stats["se_e"]
        stats["margin_lo"] = min(stats["ci_lo"] - threshold, stats["edge_lo"])
        results.append(stats)
    return results


def run_kind(grid, kind, y=None, null_seed=None, log=print):
    pop = population(grid, kind)
    breakeven = settings.BREAKEVEN[kind]
    y = labels_for(grid, kind) if y is None else y
    usable = pop & np.isfinite(y)
    cap = settings.ENTRY_CAP if kind == "entry" else settings.EXIT_CAP
    train_rows, hold_rows = split_rows(usable, grid.T, cap)
    if null_seed is not None:
        y = permute_within_dates(y, usable, null_seed)
    train_mask = usable & _row_mask(usable.shape, train_rows)
    hold_mask = usable & _row_mask(usable.shape, hold_rows)
    bank = FeatureBank(grid)
    ids = literal_ids(kind)
    metas = [info(lid) for lid in ids]
    train = BitIndex(train_mask, y)
    log(f"[{kind}{' null' if null_seed is not None else ''}] train obs {train.n}, dates {len(train.dates)}, base rate {train.y.mean():.3f}")
    words = _literal_words(bank, train, ids, log)
    span_range = settings.ENTRY_SPAN if kind == "entry" else settings.EXIT_SPAN
    search = BeamSearch(train, ids, words, metas, span_range, breakeven, log)
    archive = search.run()
    chosen = search.candidates(archive, settings.HOLDOUT_CANDIDATES)
    del words
    patterns = [tuple(ids[i] for i in key) for key, _, _ in chosen]
    holdout = BitIndex(hold_mask, y)
    tag = f"{kind}{' null' if null_seed is not None else ''}"
    log(f"[{tag}] holdout obs {holdout.n}, dates {len(holdout.dates)}, base rate {holdout.y.mean():.3f}, candidates {len(patterns)}")
    hold_stats = _holdout_stats(bank, holdout, patterns, grid, breakeven)
    pvals = []
    for stats in hold_stats:
        ok = stats is not None and stats["n"] >= settings.MIN_HOLDOUT_OBS and stats["dates"] >= settings.MIN_HOLDOUT_DATES
        pvals.append(stats["pval"] if ok else 1.0)
    passed = benjamini_hochberg(pvals, settings.FDR_Q)
    tested = [s for s in hold_stats
              if s is not None and s["n"] >= settings.MIN_HOLDOUT_OBS and s["dates"] >= settings.MIN_HOLDOUT_DATES]
    check = {"tested": len(tested), "above_base": sum(s["p"] > s["q"] for s in tested),
             "above_breakeven": sum(s["p"] > breakeven for s in tested),
             "above_both": sum(s["p"] > max(s["q"], breakeven) for s in tested),
             "nominal": sum(s["pval"] < settings.WATCH_P for s in tested)}
    official, watch = [], []
    for (key, record, span), pattern, stats, bh in zip(chosen, patterns, hold_stats, passed):
        if stats is None or stats["n"] < settings.MIN_HOLDOUT_OBS or stats["dates"] < settings.MIN_HOLDOUT_DATES:
            continue
        if min(record["p"], stats["p"]) <= breakeven or record["p"] <= record["q"] or stats["p"] <= stats["q"]:
            continue
        if not bh and stats["pval"] >= settings.WATCH_P:
            continue
        item = {
            "id": ("E:" if kind == "entry" else "X:") + "&".join(sorted(pattern)),
            "kind": kind,
            "literals": sorted(pattern),
            "text": describe(sorted(pattern, key=lambda lid: (info(lid)["span"], lid))),
            "span": int(span),
            "train": {key_: record[key_] for key_ in ("n", "p", "q", "dates", "lb_p", "lb_e", "score")},
            "holdout": {key_: stats[key_] for key_ in ("n", "p", "q", "dates", "stocks", "se_p", "se_e", "pval",
                                                         "pval_p", "pval_e", "ci_lo", "ci_hi", "edge_lo",
                                                         "margin_lo", "wilson_lo", "wilson_hi")},
        }
        (official if bh else watch).append(item)
    official.sort(key=lambda item: -item["holdout"]["margin_lo"])
    watch.sort(key=lambda item: -item["holdout"]["margin_lo"])
    return {
        "kind": kind,
        "breakeven": breakeven,
        "train_range": [grid.date_str(train_rows[0]), grid.date_str(train_rows[1] - 1)],
        "holdout_range": [grid.date_str(hold_rows[0]), grid.date_str(hold_rows[1] - 1)],
        "live_start": grid.date_str(min(hold_rows[1], grid.T - 1)),
        "train_base": float(train.y.mean()),
        "holdout_base": float(holdout.y.mean()),
        "candidates": len(patterns),
        "holdout_check": check,
        "official": official,
        "watch": watch,
    }


def discover_all(grid, with_null=True, seed=20261221, log=print):
    results = {}
    for kind in ("entry", "exit"):
        y = labels_for(grid, kind)
        real = run_kind(grid, kind, y=y, log=log)
        if with_null:
            null = run_kind(grid, kind, y=y, null_seed=seed, log=log)
            real["null"] = {"official": len(null["official"]), "watch": len(null["watch"]),
                            "candidates": null["candidates"], "seed": seed}
        results[kind] = real
    return results
