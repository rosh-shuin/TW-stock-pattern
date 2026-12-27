"""因子對照實驗的資料補抓（只在 factor-experiment 分支執行）。

日資料（2021-12-01 起，依主專案價量資料的交易日）：
  twse_insti  證交所 三大法人買賣超日報 fund/T86（股）
  twse_margin 證交所 融資融券彙總 marginTrading/MI_MARGN（張→股）
  twse_sbl    證交所 信用額度總量管制餘額表 marginTrading/TWT93U（借券賣出，股）
  tpex_insti  櫃買 三大法人買賣明細 insti/dailyTrade（股）
  tpex_margin 櫃買 上櫃股票融資融券餘額 margin/balance（張→股）
  tpex_sbl    櫃買 信用額度總量管制餘額表 margin/sbl（借券賣出，股）
月資料：
  revenue     公開資訊觀測站 每月營業收入彙總（上市 sii、上櫃 otc，本國 _0 與外國 _1），2020-12 起

用法：python experiments/factor_data.py fetch --source twse_insti --max-minutes 320
欄位順序都先核對，跟探測時的格式不同就停下來（不猜）。
"""
import argparse
import json
import re
import sys
import time
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twpv import store  # noqa: E402
from twpv.fetch import BudgetExhausted, Fetcher  # noqa: E402
from twpv.sources import TPEX, TWSE, tpex_state, twse_state  # noqa: E402
from twpv.util import in_universe, slash, to_float, ymd  # noqa: E402

OUT = ROOT / "factor_data"
START = "2021-12-01"
REV_START = (2020, 12)
MOPS = "https://mopsov.twse.com.tw/nas/t21"
MOPS_INTERVAL = 3.0
DONE, CONTINUE = 0, 75
COLUMNS = {
    "insti": ["date", "code", "f_net", "fd_net", "it_net", "dl_net", "total_net"],
    "margin": ["date", "code", "m_buy", "m_sell", "m_redeem", "m_bal", "s_sell", "s_buy", "s_redeem", "s_bal", "offset"],
    "sbl": ["date", "code", "sbl_sell", "sbl_return", "sbl_adjust", "sbl_bal"],
    "revenue": ["ym", "code", "rev", "rev_prev", "rev_ly", "mom", "yoy", "cum", "cum_ly", "cum_yoy"],
}


class FormatError(RuntimeError):
    pass


def _fields(fields):
    return [re.sub(r"\s+", "", str(f or "")) for f in fields or []]


def _num(value):
    return to_float(value)


T86 = {"f_net": "外陸資買賣超股數(不含外資自營商)", "fd_net": "外資自營商買賣超股數", "it_net": "投信買賣超股數",
       "dl_net": "自營商買賣超股數", "total_net": "三大法人買賣超股數"}
MI_MARGN = ["代號", "名稱", "買進", "賣出", "現金償還", "前日餘額", "今日餘額", "次一營業日限額", "買進", "賣出", "現券償還",
            "前日餘額", "今日餘額", "次一營業日限額", "資券互抵", "註記"]
TWT93U = ["代號", "名稱", "前日餘額", "賣出", "買進", "現券", "今日餘額", "次一營業日限額", "前日餘額", "當日賣出", "當日還券",
          "當日調整", "當日餘額", "次一營業日可限額", "備註"]
TPEX_INSTI = ["代號", "名稱"] + ["買進股數", "賣出股數", "買賣超股數"] * 7 + ["三大法人買賣超股數合計"]
TPEX_MARGIN = ["代號", "名稱", "前資餘額(張)", "資買", "資賣", "現償", "資餘額", "資屬證金", "資使用率(%)", "資限額",
               "前券餘額(張)", "券賣", "券買", "券償", "券餘額", "券屬證金", "券使用率(%)", "券限額", "資券相抵(張)", "備註"]
TPEX_SBL = ["股票代號", "股票名稱", "前日餘額", "賣出", "買進", "現券", "當日餘額", "限額", "前日餘額", "當日賣出", "當日還券",
            "當日調整數額", "當日餘額", "次一營業日可借券賣出限額", "備註"]


def _rows(day, data, picks, scale=1.0):
    out = []
    for row in data:
        code = str(row[0]).strip()
        if in_universe(code):
            out.append([day, code] + [_num(row[i]) * scale for i in picks])
    return out


def _table(obj, title):
    for table in obj.get("tables") or []:
        if title in str(table.get("title") or ""):
            return table
    return None


def _check(name, got, want):
    if got != want:
        raise FormatError(f"{name} 欄位與探測時不同：{got}")


def parse_twse_insti(obj, day):
    fields = _fields(obj.get("fields"))
    if not fields and twse_state(obj) == "empty":
        return []
    missing = [name for name in T86.values() if name not in fields]
    if missing or fields[0] != "證券代號":
        raise FormatError(f"T86 缺少欄位：{missing or fields[:1]}")
    return _rows(day, obj.get("data") or [], [fields.index(name) for name in T86.values()])


def parse_twse_margin(obj, day):
    table = _table(obj, "融資融券彙總")
    if table is None:
        if twse_state(obj) == "ok" and obj.get("tables"):
            raise FormatError("MI_MARGN 找不到融資融券彙總表")
        return []
    _check("MI_MARGN", _fields(table.get("fields")), MI_MARGN)
    return _rows(day, table.get("data") or [], (2, 3, 4, 6, 9, 8, 10, 12, 14), 1000.0)


def parse_twse_sbl(obj, day):
    fields = _fields(obj.get("fields"))
    if not fields and twse_state(obj) == "empty":
        return []
    _check("TWT93U", fields, TWT93U)
    return _rows(day, obj.get("data") or [], (9, 10, 11, 12))


def parse_tpex_insti(obj, day):
    table = _table(obj, "三大法人買賣明細")
    if table is None or not table.get("data"):
        return []
    _check("TPEx 三大法人", _fields(table.get("fields")), TPEX_INSTI)
    data = table["data"]
    ok = 0
    for row in data:
        v = [_num(x) for x in row[2:]]
        ok += (abs(v[8] - v[2] - v[5]) < 1 and abs(v[20] - v[14] - v[17]) < 1 and abs(v[21] - v[8] - v[11] - v[20]) < 1)
    if ok < 0.99 * len(data):
        raise FormatError(f"TPEx 三大法人 欄位關係不符（{ok}/{len(data)}）")
    return _rows(day, data, (4, 7, 13, 22, 23))


def parse_tpex_margin(obj, day):
    table = _table(obj, "融資融券餘額")
    if table is None or not table.get("data"):
        return []
    _check("TPEx 融資融券", _fields(table.get("fields")), TPEX_MARGIN)
    return _rows(day, table["data"], (3, 4, 5, 6, 11, 12, 13, 14, 18), 1000.0)


def parse_tpex_sbl(obj, day):
    table = _table(obj, "信用額度總量管制餘額")
    if table is None or not table.get("data"):
        return []
    _check("TPEx 借券", _fields(table.get("fields")), TPEX_SBL)
    return _rows(day, table["data"], (9, 10, 11, 12))


SOURCES = {
    "twse_insti": ("twse", "insti", parse_twse_insti, lambda d: f"fund/T86?date={ymd(d)}&selectType=ALLBUT0999&response=json"),
    "twse_margin": ("twse", "margin", parse_twse_margin,
                    lambda d: f"marginTrading/MI_MARGN?date={ymd(d)}&selectType=ALL&response=json"),
    "twse_sbl": ("twse", "sbl", parse_twse_sbl, lambda d: f"marginTrading/TWT93U?date={ymd(d)}&response=json"),
    "tpex_insti": ("tpex", "insti", parse_tpex_insti,
                   lambda d: f"insti/dailyTrade?type=Daily&sect=EW&date={slash(d)}&response=json"),
    "tpex_margin": ("tpex", "margin", parse_tpex_margin, lambda d: f"margin/balance?date={slash(d)}&response=json"),
    "tpex_sbl": ("tpex", "sbl", parse_tpex_sbl, lambda d: f"margin/sbl?date={slash(d)}&response=json"),
}


def trading_days():
    panel = store.load_panel()
    days = sorted(pd.to_datetime(panel["date"]).dt.date.unique())
    return [d for d in days if d >= date.fromisoformat(START)]


def _paths(source):
    folder = OUT / source
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "data.parquet", folder / "done.json"


def fetch_daily(source, max_minutes=None, days=None, fetcher=None):
    host, kind, parse, path = SOURCES[source]
    deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
    fetcher = fetcher or Fetcher(deadline=deadline)
    data_file, done_file = _paths(source)
    have = pd.read_parquet(data_file) if data_file.exists() else pd.DataFrame(columns=COLUMNS[kind])
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    days = days if days is not None else trading_days()
    todo = [d for d in days if d.isoformat() not in done]
    base, accept = (TWSE, lambda o: twse_state(o) != "bad") if host == "twse" else (TPEX, lambda o: tpex_state(o) != "bad")
    rows, empty, started, code = [], [], time.time(), DONE
    print(f"{source}: {len(done)} days done, {len(todo)} to fetch", flush=True)
    try:
        for i, day in enumerate(todo):
            got = parse(fetcher.get(f"{base}/{path(day)}", host, accept), day.isoformat())
            if not got:
                empty.append(day.isoformat())
            rows.extend(got)
            done.add(day.isoformat())
            if (i + 1) % 100 == 0:
                print(f"{source}: {i + 1}/{len(todo)} days, {len(rows):,} rows, {time.time() - started:.0f}s", flush=True)
    except BudgetExhausted:
        code = CONTINUE
    finally:
        frame = pd.DataFrame(rows, columns=COLUMNS[kind])
        frame = pd.concat([have, frame], ignore_index=True) if len(have) else frame
        frame = frame.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)
        frame.to_parquet(data_file, index=False)
        done_file.write_text(json.dumps(sorted(done)))
        print(f"{source}: saved {len(frame):,} rows over {frame['date'].nunique()} days; "
              f"empty days this run {len(empty)} {empty[:10]}", flush=True)
    return code


def months_until(last_day):
    y, m = REV_START
    out = []
    end = (last_day.year, last_day.month)
    while (y, m) < end:
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


REV_HEADER = ["公司代號", "公司名稱", "當月營收", "上月營收", "去年當月營收", "上月比較增減(%)", "去年同月增減(%)",
              "當月累計營收", "去年累計營收", "前期比較增減(%)", "備註"]


def parse_revenue(html, ym):
    rows = []
    try:
        tables = pd.read_html(StringIO(html))
    except ValueError:
        return rows
    for table in tables:
        if not isinstance(table.columns, pd.MultiIndex):
            continue
        header = [re.sub(r"\s+", "", str(c[-1])) for c in table.columns]
        if "公司代號" not in header:
            continue
        _check(f"月營收 {ym}", header[:10], REV_HEADER[:10])  # 較早的月份沒有「備註」欄
        for row in table.itertuples(index=False):
            code = str(row[0]).strip()
            if re.fullmatch(r"\d{4}", code) and in_universe(code):
                rows.append([ym, code] + [_num(row[i]) for i in range(2, 10)])
    return rows


def fetch_revenue(max_minutes=None, session=None, last_day=None):
    deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
    session = session or requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0 Safari/537.36"})
    data_file, done_file = _paths("revenue")
    have = pd.read_parquet(data_file) if data_file.exists() else pd.DataFrame(columns=COLUMNS["revenue"])
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    last_day = last_day or trading_days()[-1]
    rows, code = [], DONE
    try:
        for y, m in months_until(last_day):
            for market in ("sii", "otc"):
                for kind in (0, 1):
                    key = f"{y:04d}-{m:02d}/{market}/{kind}"
                    if key in done:
                        continue
                    if deadline and time.monotonic() > deadline:
                        code = CONTINUE
                        raise BudgetExhausted("time budget reached")
                    url = f"{MOPS}/{market}/t21sc03_{y - 1911}_{m}_{kind}.html"
                    for attempt in range(6):
                        time.sleep(MOPS_INTERVAL)
                        try:
                            r = session.get(url, timeout=60)
                        except requests.RequestException as exc:
                            print(f"retry {url}: {exc!r}", flush=True)
                            time.sleep(15 * (attempt + 1))
                            continue
                        if r.status_code in (200, 404):
                            break
                        print(f"retry {url}: HTTP {r.status_code}", flush=True)
                        time.sleep(15 * (attempt + 1))
                    else:
                        raise RuntimeError(f"{url} failed")
                    got = [] if r.status_code == 404 else parse_revenue(r.content.decode("cp950", errors="replace"),
                                                                        f"{y:04d}-{m:02d}")
                    if kind == 0 and not got:
                        raise FormatError(f"{url} 沒有任何公司營收")
                    rows.extend(got)
                    done.add(key)
            print(f"revenue: {y}-{m:02d} done, {len(rows):,} rows this run", flush=True)
    except BudgetExhausted:
        code = CONTINUE
    finally:
        frame = pd.DataFrame(rows, columns=COLUMNS["revenue"])
        frame = pd.concat([have, frame], ignore_index=True) if len(have) else frame
        frame = frame.drop_duplicates(["ym", "code"], keep="first").sort_values(["ym", "code"]).reset_index(drop=True)
        frame.to_parquet(data_file, index=False)
        done_file.write_text(json.dumps(sorted(done)))
        print(f"revenue: saved {len(frame):,} rows, {frame['ym'].nunique()} months", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fetch"])
    parser.add_argument("--source", choices=list(SOURCES) + ["revenue"], required=True)
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args()
    if args.source == "revenue":
        sys.exit(fetch_revenue(args.max_minutes))
    sys.exit(fetch_daily(args.source, args.max_minutes))


if __name__ == "__main__":
    main()
