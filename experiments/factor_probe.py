"""一次性探測：確認三大法人、融資融券、借券賣出、月營收的免費官方端點與格式（只在 factor-experiment 分支執行）。"""
import json
import re
import time
from io import StringIO

import pandas as pd
import requests

S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                                "Chrome/131.0 Safari/537.36",
                  "Accept": "application/json, text/plain, */*", "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.6"})
DAYS = ["2021-12-01", "2024-06-03", "2026-12-24"]


def get(url):
    time.sleep(2.5)
    t0 = time.time()
    try:
        r = S.get(url, timeout=60)
    except Exception as exc:  # noqa: BLE001
        print(f"\n### {url}\n  error {exc!r}"[:400])
        return None
    print(f"\n### {url}\n  HTTP {r.status_code} {r.headers.get('content-type')} {len(r.content)} bytes {time.time() - t0:.1f}s")
    return r


def show_json(url):
    r = get(url)
    if r is None:
        return
    try:
        obj = r.json()
    except ValueError:
        print("  not json:", r.text[:300].replace("\n", " "))
        return
    print("  keys", list(obj)[:20], "| stat", obj.get("stat"), "| date", obj.get("date"), "| title", obj.get("title"))
    for key in ("fields", "groups", "notes"):
        if key in obj:
            print(f"  {key}", json.dumps(obj[key], ensure_ascii=False)[:900])
    if "data" in obj:
        print("  rows", len(obj["data"]), json.dumps(obj["data"][:2], ensure_ascii=False)[:900])
    for i, table in enumerate(obj.get("tables") or []):
        print(f"  table {i} title={table.get('title')} rows={len(table.get('data') or [])}")
        print("    fields", json.dumps(table.get("fields"), ensure_ascii=False)[:900])
        if table.get("groups"):
            print("    groups", json.dumps(table.get("groups"), ensure_ascii=False)[:500])
        print("    first", json.dumps((table.get("data") or [])[:2], ensure_ascii=False)[:900])


def scan_page(url):
    r = get(url)
    if r is None or r.status_code != 200:
        return
    html = r.text
    found = set(re.findall(r"/www/zh-tw/[A-Za-z0-9_/\-]+", html))
    scripts = re.findall(r'<script[^>]+src="([^"]+)"', html)
    print("  api paths in page:", sorted(found)[:40], "| scripts", scripts[:12])
    for src in scripts[:12]:
        full = src if src.startswith("http") else "https://www.tpex.org.tw" + (src if src.startswith("/") else "/" + src)
        js = get(full)
        if js is not None and js.status_code == 200:
            hits = sorted(set(re.findall(r"""['"`](/?www/zh-tw/[A-Za-z0-9_/\-]+|/?[a-z]+/[A-Za-z0-9_]+\?[^'"`]{0,60})['"`]""", js.text)))
            print("    js hits", hits[:40])
            for m in re.finditer(r".{0,80}(3itrade|sbl|transactions|margin/)[^\n]{0,80}", js.text):
                print("    ctx", m.group(0)[:200].replace("\n", " "))
                break


def show_html_tables(url):
    r = get(url)
    if r is None or r.status_code != 200:
        return
    for enc in ("utf-8", "cp950", "big5"):
        try:
            text = r.content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    print("  encoding", enc, "| head", re.sub(r"\s+", " ", text[:200]))
    try:
        tables = pd.read_html(StringIO(text))
    except ValueError as exc:
        print("  no tables", exc)
        return
    sizes = sorted(((t.shape[0], i) for i, t in enumerate(tables)), reverse=True)
    print("  tables", len(tables), "largest", sizes[:5])
    for _, i in sizes[:2]:
        t = tables[i]
        print("   columns", [str(c)[:60] for c in t.columns][:14])
        print("   rows", t.head(3).astype(str).values.tolist())


def show_text(url):
    r = get(url)
    if r is None:
        return
    for enc in ("utf-8", "cp950", "big5"):
        try:
            print("  head", r.content.decode(enc)[:700].replace("\r", ""))
            return
        except UnicodeDecodeError:
            continue


def main():
    for day in DAYS:
        ymd, slash = day.replace("-", ""), day.replace("-", "/")
        show_json(f"https://www.twse.com.tw/rwd/zh/fund/T86?date={ymd}&selectType=ALLBUT0999&response=json")
        show_json(f"https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?date={ymd}&selectType=ALL&response=json")
        show_json(f"https://www.twse.com.tw/rwd/zh/marginTrading/TWT93U?date={ymd}&response=json")
        for path in (f"insti/3itrade?type=Daily&sect=EW&date={slash}&response=json",
                     f"insti/dailyTrade?type=Daily&sect=EW&date={slash}&response=json",
                     f"margin/transactions?date={slash}&response=json",
                     f"margin/balance?date={slash}&response=json",
                     f"margin/sbl?date={slash}&response=json"):
            show_json(f"https://www.tpex.org.tw/www/zh-tw/{path}")
    for page in ("major-institutional/3itrade/day.html", "margin-trading/transactions.html", "margin-trading/sbl.html"):
        scan_page(f"https://www.tpex.org.tw/zh-tw/mainboard/trading/{page}")
    for host in ("https://mopsov.twse.com.tw", "https://mops.twse.com.tw"):
        for year, month in ((110, 11), (113, 6), (115, 11)):
            for market in ("sii", "otc"):
                show_html_tables(f"{host}/nas/t21/{market}/t21sc03_{year}_{month}_0.html")
        show_text(f"{host}/server-java/FileDownLoad?step=9&fileName=t21sc03_115_11.csv&filePath=/home/html/nas/t21/sii/")
    show_json("https://openapi.twse.com.tw/v1/opendata/t187ap05_L")


if __name__ == "__main__":
    main()
