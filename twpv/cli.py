import argparse
import sys
import time
from datetime import timedelta

from . import library as lib
from . import settings, store
from .collect import collect
from .discover import InsufficientData, discover_all
from .fetch import Fetcher
from .grid import Grid
from .live import update
from .report import build, write
from .util import parse_day, taipei_now


def _deadline(minutes):
    return time.monotonic() + minutes * 60 if minutes else None


def _publish(grid, library):
    disposals = store.load_disposals()
    library, matches = update(grid, library)
    lib.save(library)
    report = build(library, matches, grid, disposals)
    write(report)
    entry = sum(1 for r in report["entry"])
    exit_ = sum(1 for r in report["exit"])
    print(f"report {report['as_of']}: {entry} entry patterns, {exit_} exit patterns, "
          f"{len(report['disposal_active'])} stocks under disposition")


def _grid():
    panel = store.load_panel()
    if panel.empty:
        print("no panel data yet; run: python -m twpv backfill")
        return None
    return Grid(panel, store.load_disposals())


INCOMPLETE = 75
NOT_ENOUGH_DATA = 3


def _finished(stopped, end):
    return stopped is None or (stopped["kind"] == "not_ready" and stopped["day"] == str(end))


def _discover_into(grid, library, skip_null):
    try:
        results = discover_all(grid, with_null=not skip_null)
    except InsufficientData as exc:
        print(f"discovery skipped: {exc}")
        return library, False
    return lib.merge(library, results, str(grid.dates[-1])), True


def cmd_backfill(args):
    start = parse_day(args.start or settings.BACKFILL_START)
    end = parse_day(args.end) if args.end else taipei_now().date()
    fetcher = Fetcher(deadline=_deadline(args.max_minutes))
    _, stopped = collect(fetcher, start, end)
    print(f"requests sent: {fetcher.count}")
    if _finished(stopped, end):
        print("backfill complete")
        return 0
    print("backfill not finished; run the same command again to resume")
    return INCOMPLETE


def cmd_daily(args):
    panel = store.load_panel()
    today = taipei_now().date()
    if not args.skip_fetch:
        start = (panel["date"].max().date() + timedelta(days=1)) if not panel.empty else parse_day(settings.BACKFILL_START)
        fetcher = Fetcher(deadline=_deadline(args.max_minutes))
        _, stopped = collect(fetcher, start, today)
        if not _finished(stopped, today):
            print(f"warning: data collection stopped at {stopped['day']}; the report uses data through the last complete day")
    grid = _grid()
    if grid is None:
        return 1
    library = lib.load()
    last_run = (library.get("runs") or [{}])[-1].get("date")
    if args.no_discover:
        print("discovery skipped by option")
    elif last_run == str(grid.dates[-1]) and not args.force:
        print(f"discovery already ran on data through {last_run}; no new trading day")
    else:
        library, _ = _discover_into(grid, library, args.skip_null)
    _publish(grid, library)
    return 0


def cmd_discover(args):
    grid = _grid()
    if grid is None:
        return 1
    library, ran = _discover_into(grid, lib.load(), args.skip_null)
    _publish(grid, library)
    return 0 if ran else NOT_ENOUGH_DATA


def cmd_report(args):
    grid = _grid()
    if grid is None:
        return 1
    _publish(grid, lib.load())
    return 0


def cmd_selftest(args):
    from .synthetic import synthetic_panel
    panel, _ = synthetic_panel(n_stocks=args.stocks, n_days=args.days, seed=args.seed)
    grid = Grid(panel)
    results = discover_all(grid, with_null=True)
    entry = results["entry"]

    def injected(item):
        lits = set(item["literals"])
        for k in range(settings.ENTRY_SPAN[1]):
            surge = {f"vr@{k}>=1", f"vr@{k}>=1.6"} & lits
            push = {f"ret@{k}>=1", f"ret@{k}>=2", f"body@{k}>=1", f"body@{k}>=2"} & lits
            if surge and push:
                return True
        return False

    hits = [item for item in entry["official"] if injected(item)]
    print(f"entry official {len(entry['official'])}, matching the injected volume-surge bar {len(hits)}, "
          f"null official {entry['null']['official']}; exit official {len(results['exit']['official'])}, "
          f"exit null official {results['exit']['null']['official']}")
    for item in entry["official"][:5]:
        h = item["holdout"]
        print(f"  {item['text']} | holdout {h['p']:.3f} [{h['ci_lo']:.3f}, {h['ci_hi']:.3f}] base {h['q']:.3f} n={h['n']}")
    ok = bool(hits) and entry["null"]["official"] == 0 and results["exit"]["null"]["official"] == 0
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return 0 if ok else 2


def main(argv=None):
    parser = argparse.ArgumentParser(prog="twpv")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("backfill")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--max-minutes", type=float, default=0)
    p.set_defaults(func=cmd_backfill)
    p = sub.add_parser("daily")
    p.add_argument("--skip-fetch", action="store_true")
    p.add_argument("--no-discover", action="store_true")
    p.add_argument("--skip-null", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--max-minutes", type=float, default=150)
    p.set_defaults(func=cmd_daily)
    p = sub.add_parser("discover")
    p.add_argument("--skip-null", action="store_true")
    p.set_defaults(func=cmd_discover)
    p = sub.add_parser("report")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("selftest")
    p.add_argument("--stocks", type=int, default=400)
    p.add_argument("--days", type=int, default=900)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_selftest)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
