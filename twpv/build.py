import math

import numpy as np
import pandas as pd

from .sources import (parse_basket_detail, parse_basket_list, parse_block_single, parse_daily_quotes,
                      parse_fixed_price, parse_mi_index, parse_odd, parse_otc, tpex_status, twse_status)
from .util import is_final

PANEL_COLUMNS = ["date", "code", "name", "market", "open", "high", "low", "close", "ref", "vol", "trades",
                 "bid_p", "bid_v", "ask_p", "ask_v", "event", "next_ref", "vol_total"]


class NotReady(RuntimeError):
    pass


def _attach(frame, part, prefix):
    shares, count = f"{prefix}_shares", f"{prefix}_n"
    if part is None or part.empty:
        frame[shares] = 0.0
        frame[count] = 0.0
        return frame
    part = part.rename(columns={"shares": shares, "n": count})
    frame = frame.merge(part, on="code", how="left")
    frame[shares] = frame[shares].fillna(0.0)
    frame[count] = frame[count].fillna(0.0)
    return frame


def _require(obj, label, day, allow_empty=False):
    status = None if obj is None else twse_status(obj)
    if status == "ok":
        return True
    if allow_empty and status == "empty" and is_final(day):
        return False
    raise NotReady(f"{label} not ready for {day}")


def twse_rows(src, day, events_today):
    mi = src.mi_index(day)
    if mi is None or twse_status(mi) != "ok":
        if mi is not None and twse_status(mi) == "empty" and is_final(day):
            return None
        raise NotReady(f"MI_INDEX not ready for {day}")
    base = parse_mi_index(mi)
    if base.empty:
        return None
    single = src.block_single(day)
    has_single = _require(single, "BFIAUU single", day, allow_empty=True)
    baskets = src.basket_list(day)
    has_baskets = _require(baskets, "BFIAUU basket", day, allow_empty=True)
    fixed = src.fixed_price(day)
    _require(fixed, "BFT41U", day)
    odd_after = src.odd_after(day)
    _require(odd_after, "TWT53U", day)
    odd_intra = src.odd_intraday(day)
    _require(odd_intra, "TWTC7U", day)

    block_parts = [parse_block_single(single)] if has_single else []
    if has_baskets:
        for basket in parse_basket_list(baskets):
            detail = src.basket_detail(day, basket)
            _require(detail, "BFIAUU basket detail", day)
            block_parts.append(parse_basket_detail(detail))
    block_parts = [part for part in block_parts if not part.empty]
    block = (pd.concat(block_parts).groupby("code", as_index=False).sum()
             if block_parts else pd.DataFrame(columns=["code", "shares", "n"]))

    frame = _attach(base, block, "block")
    frame = _attach(frame, parse_fixed_price(fixed), "fixed")
    frame = _attach(frame, parse_odd(odd_after), "odda")
    frame = _attach(frame, parse_odd(odd_intra), "oddi")
    removed = frame["block_shares"] + frame["fixed_shares"] + frame["odda_shares"] + frame["oddi_shares"]
    removed_n = frame["block_n"] + frame["fixed_n"] + frame["odda_n"] + frame["oddi_n"]
    frame["vol"] = (frame["vol_total"] - removed).clip(lower=0.0)
    frame["trades"] = (frame["trades_total"] - removed_n).clip(lower=0.0)

    sign = frame["sign"].astype(float)
    ref = frame["close"] - sign * frame["chg"]
    event = np.zeros(len(frame), dtype=np.int8)
    traded = frame["close"].notna().to_numpy()
    lookup = frame["code"].map(events_today) if events_today else pd.Series(np.nan, index=frame.index)
    has_event = lookup.notna().to_numpy()
    ref = ref.where(~has_event, lookup)
    event[has_event] = 1
    unknown = traded & ~np.isfinite(ref.to_numpy(dtype=float))
    event[unknown] = 2
    frame["ref"] = ref
    frame["event"] = event
    frame["market"] = "TSE"
    frame["next_ref"] = np.nan
    return frame


def tpex_rows(src, day, prev_next_ref):
    otc = src.otc(day)
    if otc is None or tpex_status(otc) != "ok":
        raise NotReady(f"TPEx otc not ready for {day}")
    base = parse_otc(otc)
    quotes = src.daily_quotes(day)
    if quotes is None or tpex_status(quotes) != "ok":
        raise NotReady(f"TPEx dailyQuotes not ready for {day}")
    nxt = parse_daily_quotes(quotes)
    frame = base.merge(nxt[["code", "next_ref", "vol_all"]], on="code", how="left")
    ref_from_change = frame["close"] - frame["chg"]
    prev = frame["code"].map(prev_next_ref) if prev_next_ref else pd.Series(np.nan, index=frame.index)
    prev = prev.where(prev > 0)
    ref = prev.where(prev.notna(), ref_from_change)
    traded = frame["close"].notna().to_numpy()
    event = np.zeros(len(frame), dtype=np.int8)
    both = prev.notna() & ref_from_change.notna()
    adjusted = (prev.notna() & ref_from_change.isna()) | (both & ((prev / ref_from_change - 1.0).abs() > 0.002))
    event[adjusted.to_numpy()] = 1
    event[traded & ~np.isfinite(ref.to_numpy(dtype=float))] = 2
    frame["ref"] = ref
    frame["event"] = event
    frame["market"] = "OTC"
    frame["vol_total"] = frame["vol_all"]
    return frame


def build_day(src, day, events_today, prev_next_ref):
    tse = twse_rows(src, day, events_today)
    if tse is None:
        return None
    otc = tpex_rows(src, day, prev_next_ref)
    frame = pd.concat([tse, otc], ignore_index=True)
    frame["date"] = pd.Timestamp(day)
    return frame.reindex(columns=PANEL_COLUMNS)


def next_ref_map(frame):
    part = frame[(frame["market"] == "OTC") & frame["next_ref"].notna()]
    return dict(zip(part["code"], part["next_ref"]))
