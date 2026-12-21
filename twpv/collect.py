from datetime import timedelta

import pandas as pd

from . import settings, store
from .build import NotReady, build_day, next_ref_map
from .fetch import BudgetExhausted, FetchError
from .sources import Sources


def _events_by_day(events):
    table = {}
    if events is None or events.empty:
        return table
    for day, code, ref in zip(events["date"], events["code"], events["ref"]):
        table.setdefault(day, {})[code] = float(ref)
    return table


def _prev_map(panel, day):
    if panel.empty:
        return {}
    earlier = panel[panel["date"] < pd.Timestamp(day)]
    if earlier.empty:
        return {}
    last = earlier["date"].max()
    return next_ref_map(earlier[earlier["date"] == last])


def refresh_reference_data(src, start, end, log=print):
    events = src.events(start - timedelta(days=10), end)
    merged_events = store.merge_unique(store.load_events(), events, ["date", "code"])
    store.save_events(merged_events)
    disposals = src.disposals(start - timedelta(days=45), end + timedelta(days=21))
    merged_disposals = store.merge_unique(store.load_disposals(), disposals, ["market", "code", "start", "end"])
    store.save_disposals(merged_disposals)
    log(f"reference data: {len(merged_events)} adjustment events, {len(merged_disposals)} disposal records")
    return merged_events, merged_disposals


def collect(fetcher, start, end, log=print, flush_every=20):
    src = Sources(fetcher)
    events, _ = refresh_reference_data(src, start, end, log)
    by_day = _events_by_day(events)
    panel = store.load_panel()
    have = set(panel["date"].dt.date) if not panel.empty else set()
    days = []
    cursor = start
    while cursor <= end:
        if cursor.weekday() != 6 and cursor not in have:
            days.append(cursor)
        cursor += timedelta(days=1)
    prev = _prev_map(panel, days[0]) if days else {}
    pending, built, stopped = [], 0, None
    for day in days:
        try:
            frame = build_day(src, day, by_day.get(day, {}), prev)
        except NotReady as exc:
            stopped = {"kind": "not_ready", "day": str(day), "message": str(exc)}
            break
        except BudgetExhausted as exc:
            stopped = {"kind": "budget", "day": str(day), "message": str(exc)}
            break
        except FetchError as exc:
            stopped = {"kind": "fetch", "day": str(day), "message": str(exc)}
            break
        if frame is None:
            continue
        pending.append(frame)
        prev = next_ref_map(frame)
        built += 1
        if len(pending) >= flush_every:
            panel = store.merge_panel(panel, pending)
            store.save_panel(panel)
            log(f"saved through {day} ({built} trading days built, {fetcher.count} requests)")
            pending = []
    if pending:
        panel = store.merge_panel(panel, pending)
        store.save_panel(panel)
    if stopped:
        log(f"stopped at {stopped['day']}: {stopped['message']}")
    log(f"panel: {panel['date'].nunique() if not panel.empty else 0} trading days, {len(panel)} rows, built {built} new days")
    return panel, stopped
