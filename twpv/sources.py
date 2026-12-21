import math
from datetime import timedelta

import pandas as pd

from .fetch import FetchError
from .util import (change_sign, clean_name, field_map, in_universe, is_final, month_ranges, roc_date,
                   roc_period, slash, taipei_now, to_float, to_int, ymd)

TWSE = "https://www.twse.com.tw/rwd/zh"
TPEX = "https://www.tpex.org.tw/www/zh-tw"


def twse_status(obj):
    stat = str(obj.get("stat", ""))
    if stat.upper() == "OK":
        return "ok"
    if "沒有符合" in stat or "查詢日期" in stat or "不存在" in stat:
        return "empty"
    return "bad"


def mi_index_status(obj):
    status = twse_status(obj)
    if status == "ok" and _mi_table(obj) is None:
        return "bad"
    return status


def tpex_status(obj):
    if str(obj.get("stat", "")).lower() != "ok":
        return "bad"
    rows = sum(len(table.get("data") or []) for table in obj.get("tables") or [])
    return "ok" if rows else "empty"


def tpex_range_status(obj):
    return "ok" if str(obj.get("stat", "")).lower() == "ok" else "bad"


def _mi_table(obj):
    for table in obj.get("tables") or []:
        fields = field_map(table.get("fields"))
        if "證券代號" in fields and "收盤價" in fields and table.get("data"):
            return fields, table["data"]
    for key, value in obj.items():
        if key.startswith("fields") and isinstance(value, list):
            fields = field_map(value)
            data = obj.get("data" + key[len("fields"):])
            if "證券代號" in fields and "收盤價" in fields and data:
                return fields, data
    return None


def _rows(table):
    return table.get("data") or []


def _code(value):
    return str(value).strip()


def parse_mi_index(obj):
    found = _mi_table(obj)
    if found is None:
        return pd.DataFrame()
    f, data = found
    out = []
    for row in data:
        code = _code(row[f["證券代號"]])
        name = clean_name(row[f["證券名稱"]])
        if not in_universe(code, name):
            continue
        out.append({
            "code": code,
            "name": name,
            "vol_total": to_float(row[f["成交股數"]]),
            "trades_total": to_float(row[f["成交筆數"]]),
            "open": to_float(row[f["開盤價"]]),
            "high": to_float(row[f["最高價"]]),
            "low": to_float(row[f["最低價"]]),
            "close": to_float(row[f["收盤價"]]),
            "sign": change_sign(row[f["漲跌"]]),
            "chg": to_float(row[f["漲跌價差"]]),
            "bid_p": to_float(row[f["最後揭示買價"]]),
            "bid_v": to_float(row[f["最後揭示買量"]]),
            "ask_p": to_float(row[f["最後揭示賣價"]]),
            "ask_v": to_float(row[f["最後揭示賣量"]]),
        })
    return pd.DataFrame(out)


def _sum_by_code(pairs):
    frame = pd.DataFrame(pairs, columns=["code", "shares", "n"])
    if frame.empty:
        return frame
    return frame.groupby("code", as_index=False).agg(shares=("shares", "sum"), n=("n", "sum"))


def parse_block_single(obj):
    pairs = []
    f = field_map(obj.get("fields"))
    if "證券代號" not in f:
        return _sum_by_code(pairs)
    for row in _rows(obj):
        code = _code(row[f["證券代號"]])
        if in_universe(code):
            pairs.append((code, to_float(row[f["成交股數"]]), 1))
    return _sum_by_code(pairs)


def parse_basket_list(obj):
    out = []
    f = field_map(obj.get("fields"))
    key = f.get("資料內容")
    if key is None:
        return out
    for row in _rows(obj):
        item = row[key] if len(row) > key else None
        if isinstance(item, dict) and item.get("buyNo"):
            out.append({"sub": item.get("sub"), "stockType": item.get("stockType"), "buyNo": item.get("buyNo")})
    return out


def parse_basket_detail(obj):
    pairs = []
    f = field_map(obj.get("fields"))
    if "證券代號" not in f or "成交量" not in f:
        return _sum_by_code(pairs)
    for row in _rows(obj):
        code = _code(row[f["證券代號"]])
        if in_universe(code):
            pairs.append((code, to_float(row[f["成交量"]]), 1))
    return _sum_by_code(pairs)


def parse_fixed_price(obj):
    pairs = []
    f = field_map(obj.get("fields"))
    if "證券代號" not in f:
        return _sum_by_code(pairs)
    for row in _rows(obj):
        code = _code(row[f["證券代號"]])
        if in_universe(code):
            pairs.append((code, to_float(row[f["成交數量"]]) * 1000.0, to_float(row[f["成交筆數"]])))
    return _sum_by_code(pairs)


def parse_odd(obj):
    pairs = []
    f = field_map(obj.get("fields"))
    if "證券代號" not in f:
        return _sum_by_code(pairs)
    for row in _rows(obj):
        code = _code(row[f["證券代號"]])
        if in_universe(code):
            pairs.append((code, to_float(row[f["成交股數"]]), to_float(row[f["成交筆數"]])))
    return _sum_by_code(pairs)


def parse_exright(obj):
    out = []
    f = field_map(obj.get("fields"))
    if "股票代號" not in f:
        return pd.DataFrame(out, columns=["date", "code", "ref", "kind"])
    for row in _rows(obj):
        code = _code(row[f["股票代號"]])
        day = roc_date(row[f["資料日期"]])
        ref = to_float(row[f["除權息參考價"]])
        if day and in_universe(code) and ref > 0:
            out.append({"date": day, "code": code, "ref": ref, "kind": "exright"})
    return pd.DataFrame(out, columns=["date", "code", "ref", "kind"])


def parse_capred(obj):
    out = []
    f = field_map(obj.get("fields"))
    if "股票代號" not in f:
        return pd.DataFrame(out, columns=["date", "code", "ref", "kind"])
    for row in _rows(obj):
        code = _code(row[f["股票代號"]])
        day = roc_date(row[f["恢復買賣日期"]])
        ref = to_float(row[f["恢復買賣參考價"]])
        if day and in_universe(code) and ref > 0:
            out.append({"date": day, "code": code, "ref": ref, "kind": "capred"})
    return pd.DataFrame(out, columns=["date", "code", "ref", "kind"])


DISPOSAL_COLUMNS = ["market", "code", "name", "announced", "start", "end", "reason", "measure"]


def parse_punish(obj):
    out = []
    f = field_map(obj.get("fields"))
    if "證券代號" not in f:
        return pd.DataFrame(out, columns=DISPOSAL_COLUMNS)
    for row in _rows(obj):
        code = _code(row[f["證券代號"]])
        name = clean_name(row[f["證券名稱"]])
        start, end = roc_period(row[f["處置起迄時間"]])
        if start and in_universe(code, name):
            out.append({"market": "TSE", "code": code, "name": name, "announced": roc_date(row[f["公布日期"]]),
                        "start": start, "end": end, "reason": str(row[f["處置條件"]]).strip(),
                        "measure": str(row[f["處置措施"]]).strip()})
    return pd.DataFrame(out, columns=DISPOSAL_COLUMNS)


def parse_tpex_disposal(obj):
    out = []
    for table in obj.get("tables") or []:
        f = field_map(table.get("fields"))
        if "證券代號" not in f:
            continue
        period_key = "處置起訖時間" if "處置起訖時間" in f else "處置起迄時間"
        for row in _rows(table):
            code = _code(row[f["證券代號"]])
            name = clean_name(row[f["證券名稱"]])
            start, end = roc_period(row[f[period_key]])
            if start and in_universe(code, name):
                out.append({"market": "OTC", "code": code, "name": name, "announced": roc_date(row[f["公布日期"]]),
                            "start": start, "end": end, "reason": str(row[f.get("處置原因", f[period_key])]).strip(),
                            "measure": str(row[f["處置措施"]]).strip()})
    return pd.DataFrame(out, columns=DISPOSAL_COLUMNS)


def parse_otc(obj):
    out = []
    for table in obj.get("tables") or []:
        f = field_map(table.get("fields"))
        if "代號" not in f or "收盤" not in f:
            continue
        for row in _rows(table):
            code = _code(row[f["代號"]])
            name = clean_name(row[f["名稱"]])
            if not in_universe(code, name):
                continue
            out.append({
                "code": code,
                "name": name,
                "open": to_float(row[f["開盤"]]),
                "high": to_float(row[f["最高"]]),
                "low": to_float(row[f["最低"]]),
                "close": to_float(row[f["收盤"]]),
                "chg": to_float(row[f["漲跌"]]),
                "vol": to_float(row[f["成交股數"]]),
                "trades": to_float(row[f["成交筆數"]]),
                "bid_p": to_float(row[f["最後買價"]]),
                "bid_v": to_float(row[f["最後買量"]]),
                "ask_p": to_float(row[f["最後賣價"]]),
                "ask_v": to_float(row[f["最後賣量"]]),
            })
    return pd.DataFrame(out)


def parse_daily_quotes(obj):
    out = []
    for table in obj.get("tables") or []:
        f = field_map(table.get("fields"))
        if "代號" not in f or "次日參考價" not in f:
            continue
        for row in _rows(table):
            code = _code(row[f["代號"]])
            name = clean_name(row[f["名稱"]])
            if not in_universe(code, name):
                continue
            out.append({"code": code, "next_ref": to_float(row[f["次日參考價"]]),
                        "vol_all": to_float(row[f["成交股數"]]), "close_all": to_float(row[f["收盤"]])})
    return pd.DataFrame(out, columns=["code", "next_ref", "vol_all", "close_all"])


class Sources:
    def __init__(self, fetcher):
        self.f = fetcher

    def _twse(self, key, url, day, classify=twse_status):
        return self.f.get(key, url, "twse", classify, is_final(day))

    def mi_index(self, day):
        return self._twse(f"twse/mi_index/{day.year}/{ymd(day)}",
                          f"{TWSE}/afterTrading/MI_INDEX?date={ymd(day)}&type=ALLBUT0999&response=json",
                          day, mi_index_status)

    def block_single(self, day):
        return self._twse(f"twse/bfiauu_s/{day.year}/{ymd(day)}",
                          f"{TWSE}/block/BFIAUU?date={ymd(day)}&selectType=S&response=json", day)

    def basket_list(self, day):
        return self._twse(f"twse/bfiauu_m/{day.year}/{ymd(day)}",
                          f"{TWSE}/block/BFIAUU?date={ymd(day)}&selectType=M&response=json", day)

    def basket_detail(self, day, basket):
        sub, stock_type, buy_no = basket["sub"], basket["stockType"], basket["buyNo"]
        return self._twse(f"twse/bfiauu_d/{day.year}/{ymd(day)}_{sub}_{stock_type}_{buy_no}",
                          f"{TWSE}/block/BFIAUU?sub={sub}&stockType={stock_type}&buyNo={buy_no}&date={ymd(day)}&response=json",
                          day)

    def fixed_price(self, day):
        return self._twse(f"twse/bft41u/{day.year}/{ymd(day)}",
                          f"{TWSE}/afterTrading/BFT41U?date={ymd(day)}&selectType=ALL&response=json", day)

    def odd_after(self, day):
        return self._twse(f"twse/twt53u/{day.year}/{ymd(day)}",
                          f"{TWSE}/afterTrading/TWT53U?date={ymd(day)}&selectType=ALLBUT0999&response=json", day)

    def odd_intraday(self, day):
        return self._twse(f"twse/twtc7u/{day.year}/{ymd(day)}",
                          f"{TWSE}/afterTrading/TWTC7U?date={ymd(day)}&selectType=ALLBUT0999&response=json", day)

    def otc(self, day):
        return self.f.get(f"tpex/otc/{day.year}/{ymd(day)}",
                          f"{TPEX}/afterTrading/otc?date={slash(day)}&type=EW&response=json",
                          "tpex", tpex_status, is_final(day))

    def daily_quotes(self, day):
        return self.f.get(f"tpex/dailyquotes/{day.year}/{ymd(day)}",
                          f"{TPEX}/afterTrading/dailyQuotes?date={slash(day)}&id=&response=json",
                          "tpex", tpex_status, is_final(day))

    def _range(self, key, url, host, classify, start, end):
        complete = end < taipei_now().date() - timedelta(days=3)
        try:
            return self.f.get(key, url, host, classify, complete, refresh=not complete)
        except FetchError as exc:
            self.f.log(f"warning: {exc}; using cached copy if any")
            return self.f.cached(key)

    def events(self, start, end):
        frames = []
        for a, b in month_ranges(start, end):
            tag = f"{ymd(a)}_{ymd(b)}"
            ex = self._range(f"twse/twt49u/{tag}", f"{TWSE}/exRight/TWT49U?startDate={ymd(a)}&endDate={ymd(b)}&response=json",
                             "twse", twse_status, a, b)
            cr = self._range(f"twse/twtauu/{tag}", f"{TWSE}/reducation/TWTAUU?startDate={ymd(a)}&endDate={ymd(b)}&response=json",
                             "twse", twse_status, a, b)
            if ex:
                frames.append(parse_exright(ex))
            if cr:
                frames.append(parse_capred(cr))
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame(columns=["date", "code", "ref", "kind"])
        return pd.concat(frames, ignore_index=True).drop_duplicates(["date", "code"], keep="last")

    def disposals(self, start, end):
        frames = []
        for a, b in month_ranges(start, end):
            tag = f"{ymd(a)}_{ymd(b)}"
            tw = self._range(f"twse/punish/{tag}", f"{TWSE}/announcement/punish?startDate={ymd(a)}&endDate={ymd(b)}&response=json",
                             "twse", twse_status, a, b)
            tp = self._range(f"tpex/disposal/{tag}", f"{TPEX}/bulletin/disposal?startDate={slash(a)}&endDate={slash(b)}&response=json",
                             "tpex", tpex_range_status, a, b)
            if tw:
                frames.append(parse_punish(tw))
            if tp:
                frames.append(parse_tpex_disposal(tp))
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            return pd.DataFrame(columns=DISPOSAL_COLUMNS)
        return pd.concat(frames, ignore_index=True).drop_duplicates(["market", "code", "start", "end"])
