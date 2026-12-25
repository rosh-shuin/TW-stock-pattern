import argparse
import time
from datetime import timedelta

from . import library as lib
from . import report, settings, store
from .collect import collect
from .discover import InsufficientData, discover_all
from .fetch import Fetcher
from .grid import Grid
from .live import update
from .util import parse_day, taipei_now

CONTINUE = 75


def main(argv=None):
    parser = argparse.ArgumentParser(prog="twpv")
    parser.add_argument("--max-minutes", type=float, default=300)
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    today = taipei_now().date()
    panel, stopped = store.load_panel(), None
    if not args.skip_fetch:
        start = panel["date"].max().date() + timedelta(days=1) if not panel.empty else parse_day(settings.BACKFILL_START)
        panel, stopped = collect(Fetcher(deadline=time.monotonic() + args.max_minutes * 60), start, today)
    finished = stopped is None or stopped.get("day") == str(today)
    if panel.empty or (today - panel["date"].max().date()).days > settings.CAUGHT_UP_DAYS:
        report.write(panel, stopped)
        return _exit_code(stopped, finished)
    disposals = store.load_disposals()
    grid = Grid(panel, disposals)
    library = lib.load()
    force = args.force
    if library.get("criterion") != settings.CRITERION:
        print(f"criterion changed {library.get('criterion')} -> {settings.CRITERION}: rebuilding the library")
        library, force = lib.empty(), True
    last_run = (library.get("runs") or [{}])[-1].get("date")
    if force or last_run != str(grid.dates[-1]):
        try:
            library = lib.merge(library, discover_all(grid), str(grid.dates[-1]))
        except InsufficientData as exc:
            print(f"discovery skipped: {exc}")
    library, matches = update(grid, library)
    lib.save(library)
    report.write(panel, None if finished else stopped, library, matches, grid, disposals)
    print(f"report written for {grid.dates[-1]}")
    return _exit_code(stopped, finished)


def _exit_code(stopped, finished):
    if stopped and stopped["kind"] == "budget":
        return CONTINUE
    return 0 if finished else 1
