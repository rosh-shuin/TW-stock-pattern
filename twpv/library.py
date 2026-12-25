from datetime import timedelta

from . import settings, store
from .util import parse_day

ACTIVE = ("confirmed", "probation", "watch")


def load(path=None):
    return store.load_json(path or settings.LIBRARY_FILE, empty())


def empty():
    return {"criterion": settings.CRITERION, "updated": None, "runs": [], "patterns": []}


def save(library, path=None):
    store.save_json(library, path or settings.LIBRARY_FILE)


def _freeze(entry, item, result):
    entry["live_start"] = result["live_start"]
    entry["train"] = item["train"]
    entry["holdout"] = item["holdout"]
    entry["live"] = {}


def merge(library, results, run_day):
    run_day = parse_day(run_day)
    patterns = {item["id"]: item for item in library.get("patterns", [])}
    seen = set()
    for kind, result in results.items():
        for cls in ("official", "watch"):
            for item in result.get(cls, []):
                seen.add(item["id"])
                old = patterns.get(item["id"])
                if old is None:
                    entry = {"id": item["id"], "kind": kind, "literals": item["literals"], "text": item["text"],
                             "span": item["span"], "first_seen": str(run_day), "status": None}
                    _freeze(entry, item, result)
                else:
                    entry = dict(old)
                entry["latest"] = {"date": str(run_day), "class": cls, "train": item["train"], "holdout": item["holdout"]}
                entry["last_discovery"] = str(run_day)
                entry["missed_runs"] = 0
                status = entry.get("status")
                if status == "retired":
                    entry["rediscovered"] = int(entry.get("rediscovered", 0)) + 1
                elif cls == "official" and status in (None, "watch"):
                    if status == "watch":
                        _freeze(entry, item, result)
                    entry["status"] = "probation"
                    entry["probation_since"] = str(run_day)
                    entry["probation_until"] = str(run_day + timedelta(days=settings.PROBATION_DAYS))
                elif cls == "watch" and status is None:
                    entry["status"] = "watch"
                patterns[item["id"]] = entry
    for key in list(patterns):
        if key in seen:
            continue
        entry = patterns[key]
        entry["missed_runs"] = int(entry.get("missed_runs", 0)) + 1
        if entry.get("status") == "watch" and entry["missed_runs"] >= settings.WATCH_MISSES:
            del patterns[key]
    runs = list(library.get("runs", []))
    runs.append({
        "date": str(run_day),
        "summary": {kind: {"official": len(result.get("official", [])), "watch": len(result.get("watch", [])),
                           "candidates": result.get("candidates"), "breakeven": result.get("breakeven"), "train_range": result.get("train_range"),
                           "holdout_range": result.get("holdout_range"), "train_base": result.get("train_base"),
                           "holdout_check": result.get("holdout_check"),
                           "holdout_base": result.get("holdout_base"), "null": result.get("null")}
                    for kind, result in results.items()},
    })
    return {"criterion": settings.CRITERION, "updated": str(run_day), "runs": runs[-settings.KEEP_RUNS:],
            "patterns": sorted(patterns.values(), key=lambda e: e["id"])}
