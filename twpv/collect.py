from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pandas as pd

from . import store
from .fetch import BudgetExhausted, FetchError
from .sources import Sources, parse_baskets, parse_mi_index, parse_otc, parse_shares, tpex_state, twse_state
from .util import is_final


class NotReady(RuntimeError):
    pass


def _ok(obj, state, label, day):
    status = state(obj)
    if status == "ok":
        return True
    if status == "empty" and is_final(day):
        return False
    raise NotReady(f"{label} not ready for {day}")


def _finish(frame, ref, adjusted, market):
    frame["ref"] = ref
    frame["event"] = np.where(adjusted, 1, 0).astype("int8")
    frame.loc[frame["close"].notna() & frame["ref"].isna(), "event"] = 2
    frame["market"] = market
    return frame


def _twse(src, day, events_today, frame):
    parts = []
    single = src.block_single(day)
    if _ok(single, twse_state, "BFIAUU", day):
        parts.append(parse_shares(single, "成交股數", label="BFIAUU"))
    baskets = src.basket_list(day)
    if _ok(baskets, twse_state, "BFIAUU basket", day):
        for item in parse_baskets(baskets):
            detail = src.basket_detail(day, item)
            if _ok(detail, twse_state, "BFIAUU basket detail", day):
                parts.append(parse_shares(detail, "成交量", label="BFIAUU 組合明細"))
    fixed = src.fixed_price(day)
    if _ok(fixed, twse_state, "BFT41U", day):
        parts.append(parse_shares(fixed, "成交數量", "成交筆數", 1000.0, label="BFT41U"))
    for label, fetch in (("TWT53U", src.odd_after), ("TWTC7U", src.odd_intraday)):
        obj = fetch(day)
        if _ok(obj, twse_state, label, day):
            parts.append(parse_shares(obj, "成交股數", "成交筆數", label=label))
    parts = [part for part in parts if not part.empty]
    removed = pd.concat(parts).groupby("code").sum() if parts else pd.DataFrame(columns=["shares", "n"])
    frame = frame.join(removed, on="code")
    frame["vol"] = (frame["vol_total"] - frame["shares"].fillna(0.0)).clip(lower=0.0)
    frame["trades"] = (frame["trades_total"] - frame["n"].fillna(0.0)).clip(lower=0.0)
    adjusted_ref = frame["code"].map(events_today).astype(float)
    adjusted = adjusted_ref.notna()
    ref = (frame["close"] - frame["sign"] * frame["chg"]).where(~adjusted, adjusted_ref)
    return _finish(frame, ref, adjusted, "TSE")


def _tpex(otc, day, prev_next_ref):
    if not _ok(otc, tpex_state, "TPEx otc", day):
        raise NotReady(f"TPEx otc empty on trading day {day}")
    frame = parse_otc(otc)
    prev = frame["code"].map(prev_next_ref).astype(float)
    adjusted = frame["ex"] & prev.notna()
    ref = (frame["close"] - frame["chg"]).where(~adjusted, prev)
    return _finish(frame, ref, adjusted, "OTC")


def build_day(src, day, events_today, prev_next_ref, pool):
    mi = src.mi_index(day)
    base = parse_mi_index(mi) if _ok(mi, twse_state, "MI_INDEX", day) else None
    if base is None or base.empty:
        return None
    otc = pool.submit(src.otc, day)
    try:
        tse = _twse(src, day, events_today, base)
    finally:
        otc_obj = otc.result()
    frame = pd.concat([tse, _tpex(otc_obj, day, prev_next_ref)], ignore_index=True)
    frame["date"] = pd.Timestamp(day)
    return frame.reindex(columns=store.PANEL_COLUMNS)


def _next_refs(frame):
    part = frame[frame["next_ref"].notna()]
    return dict(zip(part["code"], part["next_ref"]))


def collect(fetcher, start, end, log=print, flush_every=20):
    src = Sources(fetcher)
    panel = store.load_panel()
    built, pending, stopped = 0, [], None
    try:
        events = store.merge(store.load_events(), src.events(start - timedelta(days=10), end), ["date", "code"])
        store.save_events(events)
        disposals = store.merge(store.load_disposals(), src.disposals(start - timedelta(days=45), end + timedelta(days=21)),
                                ["market", "code", "start", "end"])
        store.save_disposals(disposals)
        by_day = {}
        for day, code, ref in zip(events["date"], events["code"], events["ref"]):
            by_day.setdefault(day, {})[code] = float(ref)
        have = set(panel["date"].dt.date) if not panel.empty else set()
        days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
        days = [day for day in days if day.weekday() != 6 and day not in have]
        before = panel[panel["date"] < pd.Timestamp(days[0])] if days and not panel.empty else panel.iloc[:0]
        prev = _next_refs(before[before["date"] == before["date"].max()]) if not before.empty else {}
        with ThreadPoolExecutor(max_workers=1) as pool:
            for day in days:
                frame = build_day(src, day, by_day.get(day, {}), prev, pool)
                if frame is None:
                    continue
                pending.append(frame)
                prev = _next_refs(frame)
                built += 1
                if len(pending) >= flush_every:
                    panel = store.merge(panel, pd.concat(pending), ["date", "code"], ["date", "code"])
                    store.save_panel(panel)
                    log(f"saved through {day}: {built} new trading days, {fetcher.count} requests")
                    pending = []
    except NotReady as exc:
        stopped = {"kind": "not_ready", "day": str(exc).split()[-1], "message": str(exc)}
    except BudgetExhausted as exc:
        stopped = {"kind": "budget", "message": str(exc)}
    except FetchError as exc:
        stopped = {"kind": "fetch", "message": str(exc)}
    if pending:
        panel = store.merge(panel, pd.concat(pending), ["date", "code"], ["date", "code"])
        store.save_panel(panel)
    log(f"panel: {panel['date'].nunique() if not panel.empty else 0} trading days, {len(panel)} rows; "
        f"{built} new days, {fetcher.count} requests" + (f"; stopped: {stopped['message']}" if stopped else ""))
    return panel, stopped
