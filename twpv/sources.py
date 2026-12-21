import pandas as pd

from .fetch import FetchError
from .store import DISPOSAL_COLUMNS, EVENT_COLUMNS
from .util import (change_sign, clean_name, field_map, in_universe, month_ranges, roc_date, roc_period, slash,
                   text, to_float, ymd)

TWSE = "https://www.twse.com.tw/rwd/zh"
TPEX = "https://www.tpex.org.tw/www/zh-tw"


def twse_state(obj):
    stat = str(obj.get("stat", ""))
    if stat.upper() == "OK":
        return "ok"
    if "沒有符合" in stat or "查詢日期" in stat or "不存在" in stat:
        return "empty"
    return "bad"


def tpex_state(obj):
    if str(obj.get("stat", "")).lower() != "ok":
        return "bad"
    return "ok" if any(table.get("data") for table in obj.get("tables") or []) else "empty"


def _tables(obj):
    if obj.get("fields"):
        yield field_map(obj["fields"]), obj.get("data") or []
    for table in obj.get("tables") or []:
        yield field_map(table.get("fields")), table.get("data") or []


class FormatError(FetchError):
    pass


def _matching(obj, label, ident, need=()):
    found = False
    for f, data in _tables(obj):
        if all(key in f for key in ident):
            missing = [key for key in need if key not in f]
            if missing:
                raise FormatError(f"{label} 缺少欄位：{'、'.join(missing)}")
            found = True
            yield f, data
    if not found and any(data for _, data in _tables(obj)):
        raise FormatError(f"{label} 找不到預期的表格")


def _code(row, f, key):
    return str(row[f[key]]).strip()


MI_FIELDS = ("證券名稱", "成交股數", "成交筆數", "開盤價", "最高價", "最低價", "漲跌", "漲跌價差", "最後揭示買價",
             "最後揭示買量", "最後揭示賣價", "最後揭示賣量")
OTC_FIELDS = ("名稱", "開盤", "最高", "最低", "漲跌", "成交股數", "成交筆數", "最後買價", "最後買量", "最後賣價",
              "最後賣量", "次日漲停價", "次日跌停價")


def parse_mi_index(obj):
    out = []
    for f, data in _matching(obj, "MI_INDEX", ("證券代號", "收盤價"), MI_FIELDS):
        for row in data:
            code, name = _code(row, f, "證券代號"), clean_name(row[f["證券名稱"]])
            if in_universe(code, name):
                out.append({"code": code, "name": name, "vol_total": to_float(row[f["成交股數"]]),
                            "trades_total": to_float(row[f["成交筆數"]]), "open": to_float(row[f["開盤價"]]),
                            "high": to_float(row[f["最高價"]]), "low": to_float(row[f["最低價"]]),
                            "close": to_float(row[f["收盤價"]]), "sign": change_sign(row[f["漲跌"]]),
                            "chg": to_float(row[f["漲跌價差"]]), "bid_p": to_float(row[f["最後揭示買價"]]),
                            "bid_v": to_float(row[f["最後揭示買量"]]), "ask_p": to_float(row[f["最後揭示賣價"]]),
                            "ask_v": to_float(row[f["最後揭示賣量"]])})
    return pd.DataFrame(out)


def parse_shares(obj, share_key, count_key=None, scale=1.0, label="TWSE"):
    rows = []
    for f, data in _matching(obj, label, ("證券代號", share_key), (count_key,) if count_key else ()):
        for row in data:
            code = _code(row, f, "證券代號")
            if in_universe(code):
                count = to_float(row[f[count_key]]) if count_key else 1.0
                rows.append((code, to_float(row[f[share_key]]) * scale, count))
    frame = pd.DataFrame(rows, columns=["code", "shares", "n"])
    return frame.groupby("code", as_index=False).sum() if not frame.empty else frame


def parse_baskets(obj):
    out = []
    for f, data in _matching(obj, "BFIAUU 組合", ("資料內容",)):
        key = f["資料內容"]
        for row in data:
            item = row[key] if len(row) > key else None
            if isinstance(item, dict) and item.get("buyNo"):
                out.append({"sub": item.get("sub"), "stockType": item.get("stockType"), "buyNo": item.get("buyNo")})
    return out


def parse_otc(obj):
    out = []
    for f, data in _matching(obj, "TPEx otc", ("代號", "收盤"), OTC_FIELDS):
        for row in data:
            code, name = _code(row, f, "代號"), clean_name(row[f["名稱"]])
            if not in_universe(code, name):
                continue
            up, down = to_float(row[f["次日漲停價"]]), to_float(row[f["次日跌停價"]])
            next_ref = (up + down) / 2 if up > 0 and 0.75 < down / up < 0.88 else float("nan")
            out.append({"code": code, "name": name, "open": to_float(row[f["開盤"]]), "high": to_float(row[f["最高"]]),
                        "low": to_float(row[f["最低"]]), "close": to_float(row[f["收盤"]]),
                        "chg": to_float(row[f["漲跌"]]), "ex": "除" in text(row[f["漲跌"]]),
                        "vol": to_float(row[f["成交股數"]]), "trades": to_float(row[f["成交筆數"]]),
                        "bid_p": to_float(row[f["最後買價"]]), "bid_v": to_float(row[f["最後買量"]]),
                        "ask_p": to_float(row[f["最後賣價"]]), "ask_v": to_float(row[f["最後賣量"]]),
                        "next_ref": next_ref})
    return pd.DataFrame(out)


def parse_events(obj, date_key, ref_key):
    out = []
    for f, data in _matching(obj, f"除權息/減資（{date_key}）", ("股票代號", date_key), (ref_key,)):
        for row in data:
            code, day, ref = _code(row, f, "股票代號"), roc_date(row[f[date_key]]), to_float(row[f[ref_key]])
            if day and in_universe(code) and ref > 0:
                out.append({"date": day, "code": code, "ref": ref})
    return pd.DataFrame(out, columns=EVENT_COLUMNS)


def parse_disposals(obj, market):
    out = []
    for f, data in _matching(obj, f"{market} 處置", ("證券代號",), ("證券名稱", "公布日期", "處置措施")):
        period = f.get("處置起訖時間", f.get("處置起迄時間"))
        reason = f.get("處置原因", f.get("處置條件"))
        if period is None:
            raise FormatError(f"{market} 處置 缺少欄位：處置起訖時間")
        for row in data:
            code, name = _code(row, f, "證券代號"), clean_name(row[f["證券名稱"]])
            start, end = roc_period(row[period])
            if start and in_universe(code, name):
                out.append({"market": market, "code": code, "name": name, "announced": roc_date(row[f["公布日期"]]),
                            "start": start, "end": end, "reason": text(row[reason]) if reason is not None else "",
                            "measure": text(row[f["處置措施"]])})
    return pd.DataFrame(out, columns=DISPOSAL_COLUMNS)


class Sources:
    def __init__(self, fetcher):
        self.f = fetcher

    def twse(self, path):
        return self.f.get(f"{TWSE}/{path}", "twse", lambda obj: twse_state(obj) != "bad")

    def tpex(self, path):
        return self.f.get(f"{TPEX}/{path}", "tpex", lambda obj: tpex_state(obj) != "bad")

    def mi_index(self, day):
        return self.twse(f"afterTrading/MI_INDEX?date={ymd(day)}&type=ALLBUT0999&response=json")

    def block_single(self, day):
        return self.twse(f"block/BFIAUU?date={ymd(day)}&selectType=S&response=json")

    def basket_list(self, day):
        return self.twse(f"block/BFIAUU?date={ymd(day)}&selectType=M&response=json")

    def basket_detail(self, day, item):
        return self.twse(f"block/BFIAUU?sub={item['sub']}&stockType={item['stockType']}&buyNo={item['buyNo']}"
                         f"&date={ymd(day)}&response=json")

    def fixed_price(self, day):
        return self.twse(f"afterTrading/BFT41U?date={ymd(day)}&selectType=ALL&response=json")

    def odd_after(self, day):
        return self.twse(f"afterTrading/TWT53U?date={ymd(day)}&selectType=ALLBUT0999&response=json")

    def odd_intraday(self, day):
        return self.twse(f"afterTrading/TWTC7U?date={ymd(day)}&selectType=ALLBUT0999&response=json")

    def otc(self, day):
        return self.tpex(f"afterTrading/otc?date={slash(day)}&type=EW&response=json")

    def events(self, start, end):
        frames = []
        for a, b in month_ranges(start, end):
            span = f"startDate={ymd(a)}&endDate={ymd(b)}&response=json"
            frames.append(parse_events(self.twse(f"exRight/TWT49U?{span}"), "資料日期", "除權息參考價"))
            frames.append(parse_events(self.twse(f"reducation/TWTAUU?{span}"), "恢復買賣日期", "恢復買賣參考價"))
        frames = [frame for frame in frames if not frame.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EVENT_COLUMNS)

    def disposals(self, start, end):
        frames = []
        for a, b in month_ranges(start, end):
            frames.append(parse_disposals(self.twse(f"announcement/punish?startDate={ymd(a)}&endDate={ymd(b)}&response=json"), "TSE"))
            frames.append(parse_disposals(self.tpex(f"bulletin/disposal?startDate={slash(a)}&endDate={slash(b)}&response=json"), "OTC"))
        frames = [frame for frame in frames if not frame.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=DISPOSAL_COLUMNS)
