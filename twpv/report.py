import hashlib
import math
from collections import Counter

from . import settings
from .util import parse_day

STATUS = {"confirmed": "正式", "probation": "試用期", "watch": "觀察"}
ORDER = {"confirmed": 0, "probation": 1, "watch": 2}
LISTED = ("confirmed", "probation")
MARKET = {"TSE": "上市", "OTC": "上櫃"}
TITLES = {"entry": "進場型態（勝率 = 先漲 2 單位、才跌 1 單位的比例；1 單位 = 4 倍日波動）",
          "exit": "出場型態（勝率 = 先跌 1 單位、才漲 0.5 單位的比例）"}
RULE = ("入選條件：驗證期勝率同時顯著高於損益兩平（{be}）與同期、同母體的基準勝率（FDR 10%），"
        "通過者先進試用期，試用期滿且追蹤期仍成立才轉正式；名義上顯著（p < 0.05）但未通過 FDR 者列為觀察，只追蹤、不列股票。")


def short_id(pattern_id):
    return pattern_id[0] + "-" + hashlib.sha1(pattern_id.encode("utf-8")).hexdigest()[:8]


def _pct(value):
    return "—" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{100 * value:.1f}%"


def _status_block(panel, stopped):
    if panel.empty:
        return "## 資料狀態\n\n尚未收集到資料。\n"
    first, last = panel["date"].min().date(), panel["date"].max().date()
    lines = [f"## 資料狀態\n\n已收集 {first} ~ {last}，共 {panel['date'].nunique()} 個交易日、{panel['code'].nunique()} 檔股票。"]
    if stopped:
        lines.append(f"本次收集未完成：{stopped['message']}")
    return "\n".join(lines) + "\n"


def _disposals(disposals, day):
    if disposals is None or disposals.empty:
        return "無。\n"
    frame = disposals[disposals["end"] >= day].sort_values(["start", "market", "code"])
    if frame.empty:
        return "無。\n"
    lines = ["| 狀態 | 市場 | 代號 | 名稱 | 處置期間 | 原因 |", "|---|---|---|---|---|---|"]
    for row in frame.itertuples():
        state = "處置中" if row.start <= day else "即將開始"
        lines.append(f"| {state} | {MARKET.get(row.market, row.market)} | {row.code} | {row.name} | "
                     f"{row.start} ~ {row.end} | {row.reason} |")
    return "\n".join(lines) + "\n"


def _patterns(entries, matches):
    rows = [entry for entry in entries if matches.get(entry["id"])]
    if not rows:
        return "今天沒有股票符合任何型態。\n"
    rows.sort(key=lambda e: (ORDER[e["status"]], -(e["holdout"].get("margin_lo") or 0)))
    lines = ["| 編號 | 狀態 | 條件 | 驗證期勝率（基準） | 追蹤期勝率（基準，日數） | 今日符合 |", "|---|---|---|---|---|---|"]
    for entry in rows:
        hold, live = entry["holdout"], entry.get("live") or {}
        post = live.get("posterior") or {}
        tracked = (f"{_pct(post.get('mean'))}（{_pct(live.get('date_base_mean'))}，{live['dates_resolved']}）"
                   if live.get("dates_resolved") else "—")
        stocks = "、".join(f"{m['code']} {m['name']}" + ("（處置中）" if m["disposal"] else "") for m in matches[entry["id"]])
        lines.append(f"| {short_id(entry['id'])} | {STATUS[entry['status']]} | {entry['text']} | "
                     f"{_pct(hold.get('p'))}（{_pct(hold.get('q'))}） | {tracked} | {stocks} |")
    return "\n".join(lines) + "\n"


def write(panel, stopped, library=None, matches=None, grid=None, disposals=None):
    parts = []
    if grid is not None:
        day = parse_day(str(grid.dates[-1]))
        parts.append(f"# 台股價量型態日報 {day}\n")
    else:
        parts.append("# 台股價量型態日報\n")
    parts.append(_status_block(panel, stopped))
    if grid is not None:
        active = [e for e in library.get("patterns", []) if e.get("status") in LISTED]
        parts.append(f"今日可評估進場 {int(grid.elig[-1].sum())} 檔；已走出波段、可評估出場 {int(grid.exit_pop[-1].sum())} 檔。\n")
        parts.append("## 處置股\n")
        parts.append(_disposals(disposals, day))
        for kind in ("entry", "exit"):
            parts.append(f"## {TITLES[kind]}\n")
            parts.append(RULE.format(be=_pct(settings.BREAKEVEN[kind])) + "\n")
            parts.append(_patterns([e for e in active if e["kind"] == kind], matches))
        counts = Counter((e["kind"], e["status"]) for e in library.get("patterns", []))
        summary = "；".join(f"{'進場' if kind == 'entry' else '出場'} 正式 {counts[(kind, 'confirmed')]}、試用期 "
                           f"{counts[(kind, 'probation')]}、觀察 {counts[(kind, 'watch')]}、淘汰 {counts[(kind, 'retired')]}"
                           for kind in ("entry", "exit"))
        run = (library.get("runs") or [{}])[-1]
        parts.append(f"## 型態庫\n\n{summary}。完整清單與統計見 `library/patterns.json`。\n")
        if run:
            found = "；".join(f"{'進場' if k == 'entry' else '出場'}通過 {v.get('official', 0)}、觀察 {v.get('watch', 0)}"
                              for k, v in (run.get("summary") or {}).items())
            null = "；".join(f"{'進場' if k == 'entry' else '出場'}通過 {v.get('null', {}).get('official', '—')}、"
                             f"觀察 {v.get('null', {}).get('watch', '—')}"
                             for k, v in (run.get("summary") or {}).items())
            parts.append(f"最近一次探勘：{run.get('date')}（400 個候選）：{found}。"
                         f"陰性對照（同一天內打亂標籤）：{null}；通過數應為 0。\n")
        parts.append("驗證期：找型態時沒用到、隔開 120 個交易日後的資料；追蹤期：驗證期之後的資料，"
                     "包含型態被找到之後才出現的訊號。括號內為同期、同母體的基準勝率。\n")
    settings.REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    settings.REPORT_FILE.write_text("\n".join(parts), encoding="utf-8")
