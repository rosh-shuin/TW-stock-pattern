import hashlib
import html
from datetime import timedelta

import numpy as np

from . import settings, store
from .util import parse_day

STATUS_NAMES = {"confirmed": "正式", "probation": "試用期", "watch": "觀察", "retired": "淘汰"}
MARKET_NAMES = {"TSE": "上市", "OTC": "上櫃"}


def short_id(pattern_id):
    prefix = "E" if pattern_id.startswith("E:") else "X"
    return prefix + "-" + hashlib.sha1(pattern_id.encode("utf-8")).hexdigest()[:8]


def _pct(value):
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{100 * value:.1f}%"


def _stock(item):
    tag = "（處置中）" if item.get("disposal") else ""
    return f"{item['code']} {item['name']}{tag}"


def disposal_lists(disposals, last_day):
    if disposals is None or disposals.empty:
        return [], []
    frame = disposals.copy()
    active = frame[(frame["start"] <= last_day) & (frame["end"] >= last_day)]
    upcoming = frame[frame["start"] > last_day]
    def rows(part):
        part = part.sort_values(["start", "market", "code"])
        return [{"market": MARKET_NAMES.get(m, m), "code": c, "name": n, "start": str(s), "end": str(e),
                 "announced": str(a), "reason": r} for m, c, n, s, e, a, r in
                zip(part["market"], part["code"], part["name"], part["start"], part["end"], part["announced"], part["reason"])]
    return rows(active), rows(upcoming)


def _pattern_row(entry, matches):
    hold = entry.get("holdout", {})
    train = entry.get("train", {})
    live = entry.get("live", {}) or {}
    post = live.get("posterior") or {}
    return {
        "short_id": short_id(entry["id"]),
        "id": entry["id"],
        "kind": entry["kind"],
        "status": entry.get("status"),
        "status_name": STATUS_NAMES.get(entry.get("status"), entry.get("status")),
        "text": entry["text"],
        "span": entry["span"],
        "train_p": train.get("p"), "train_base": train.get("q"), "train_n": train.get("n"), "train_dates": train.get("dates"),
        "holdout_p": hold.get("p"), "holdout_lo": hold.get("ci_lo"), "holdout_hi": hold.get("ci_hi"),
        "holdout_base": hold.get("q"), "holdout_n": hold.get("n"), "holdout_dates": hold.get("dates"),
        "holdout_pval": hold.get("pval"),
        "live_mean": post.get("mean"), "live_lo": post.get("lo"), "live_hi": post.get("hi"),
        "live_dates": live.get("dates_resolved"), "live_prob_above_half": post.get("p_above_half"),
        "first_seen": entry.get("first_seen"), "live_start": entry.get("live_start"),
        "matches": matches.get(entry["id"], []),
    }


def build(library, matches, grid, disposals):
    last_day = parse_day(str(grid.dates[-1]))
    active, upcoming = disposal_lists(disposals, last_day)
    rows = [_pattern_row(entry, matches) for entry in library.get("patterns", [])
            if entry.get("status") in ("confirmed", "probation", "watch")]
    order = {"confirmed": 0, "probation": 1, "watch": 2}
    rows.sort(key=lambda r: (order.get(r["status"], 9), -(r["holdout_lo"] or 0)))
    tse = sum(1 for code in grid.codes if grid.markets.get(str(code)) == "TSE")
    return {
        "as_of": str(last_day),
        "stocks": {"TSE": tse, "OTC": len(grid.codes) - tse},
        "eligible_today": {"entry": int(grid.elig[-1].sum()), "exit": int(grid.exit_pop[-1].sum())},
        "disposal_active": active,
        "disposal_upcoming": upcoming,
        "entry": [r for r in rows if r["kind"] == "entry"],
        "exit": [r for r in rows if r["kind"] == "exit"],
        "last_run": (library.get("runs") or [None])[-1],
        "settings": {"swing_unit_sigma": settings.SWING_UNIT, "entry": [settings.ENTRY_UP, settings.ENTRY_DOWN, settings.ENTRY_CAP],
                     "exit": [settings.EXIT_DOWN, settings.EXIT_UP, settings.EXIT_CAP], "fdr_q": settings.FDR_Q},
    }


def _table(rows, kind_word):
    if not rows:
        return "目前沒有符合條件的型態。\n"
    total = len(rows)
    rows = rows[:settings.REPORT_ROWS]
    lines = ["| 編號 | 狀態 | 條件 | 天數 | 訓練期勝率（基準） | 驗證期勝率 95%CI（基準） | 追蹤期勝率 90%區間（日數） | 今日符合 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        stocks = "、".join(_stock(m) for m in r["matches"][:20]) or "—"
        if len(r["matches"]) > 20:
            stocks += f" 等 {len(r['matches'])} 檔"
        live = "—" if not r["live_dates"] else f"{_pct(r['live_mean'])}（{_pct(r['live_lo'])}–{_pct(r['live_hi'])}，{r['live_dates']} 日）"
        lines.append(
            f"| {r['short_id']} | {r['status_name']} | {r['text']} | {r['span']} | {_pct(r['train_p'])}（{_pct(r['train_base'])}） | "
            f"{_pct(r['holdout_p'])} [{_pct(r['holdout_lo'])}, {_pct(r['holdout_hi'])}]（{_pct(r['holdout_base'])}） | {live} | {stocks} |")
    if total > len(rows):
        lines.append("")
        lines.append(f"共 {total} 個{kind_word}型態，此處列出前 {len(rows)} 個；完整清單見 reports/latest.json。")
    return "\n".join(lines) + "\n"


def _disposal_table(rows):
    if not rows:
        return "無。\n"
    lines = ["| 市場 | 代號 | 名稱 | 處置期間 | 公布日 | 原因 |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['market']} | {r['code']} | {r['name']} | {r['start']} ~ {r['end']} | {r['announced']} | {r['reason']} |")
    return "\n".join(lines) + "\n"


def to_markdown(report):
    run = report.get("last_run") or {}
    parts = [
        f"# 台股價量型態日報 {report['as_of']}\n",
        f"資料：上市 {report['stocks']['TSE']} 檔、上櫃 {report['stocks']['OTC']} 檔；今日可評估進場 {report['eligible_today']['entry']} 檔、"
        f"已走出波段（出場評估）{report['eligible_today']['exit']} 檔。\n",
        "訓練期：用來找型態的資料；驗證期：隔開 120 個交易日後、找型態時沒用到的資料；"
        "追蹤期：驗證期之後的資料（含型態被找到之後才出現的訊號），每天隨新結果更新。"
        "勝率括號內為同一時期、同一母體的基準勝率。\n",
        "## 處置股（處置中）\n", _disposal_table(report["disposal_active"]),
        "## 處置股（已公告、尚未開始）\n", _disposal_table(report["disposal_upcoming"]),
        "## 進場型態（勝率 = 先漲 2 單位再跌 1 單位的比例；1 單位 = 4 倍日波動）\n",
        "### 正式與試用期\n", _table([r for r in report["entry"] if r["status"] != "watch"], "進場"),
        "### 觀察名單（點估計 > 50%，未通過多重檢定）\n", _table([r for r in report["entry"] if r["status"] == "watch"], "進場"),
        "## 出場型態（勝率 = 先跌 1 單位再漲 0.5 單位的比例）\n",
        "### 正式與試用期\n", _table([r for r in report["exit"] if r["status"] != "watch"], "出場"),
        "### 觀察名單\n", _table([r for r in report["exit"] if r["status"] == "watch"], "出場"),
    ]
    if run:
        parts.append(f"## 最近一次探勘 {run.get('date')}\n")
        for kind, s in (run.get("summary") or {}).items():
            null = s.get("null") or {}
            parts.append(
                f"- {('進場' if kind == 'entry' else '出場')}：訓練期 {s.get('train_range')}、驗證期 {s.get('holdout_range')}；"
                f"候選 {s.get('candidates')}，正式 {s.get('official')}、觀察 {s.get('watch')}；"
                f"陰性對照（同日內打亂標籤）正式 {null.get('official', '未執行')}、觀察 {null.get('watch', '未執行')}\n")
    return "".join(part if part.endswith("\n") else part + "\n" for part in parts)


def to_html(markdown_text, title):
    body = []
    in_table = False
    for line in markdown_text.splitlines():
        if line.startswith("|"):
            cells = [html.escape(cell.strip()) for cell in line.strip("|").split("|")]
            if all(set(cell) <= {"-"} for cell in cells):
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                body.append("<tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr>")
            else:
                body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("### "):
            body.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("## "):
            body.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.strip():
            body.append(f"<p>{html.escape(line)}</p>")
    if in_table:
        body.append("</table>")
    style = ("body{font-family:system-ui,'Noto Sans TC',sans-serif;margin:16px;line-height:1.5;color:#1f2328}"
             "table{border-collapse:collapse;margin:8px 0 20px;font-size:14px;width:100%}"
             "th,td{border:1px solid #d0d7de;padding:6px 8px;vertical-align:top;text-align:left}"
             "th{background:#f6f8fa}h1{font-size:22px}h2{font-size:18px;margin-top:28px}h3{font-size:16px}")
    return (f"<!DOCTYPE html><html lang=\"zh-Hant\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
            f"content=\"width=device-width,initial-scale=1\"><title>{html.escape(title)}</title><style>{style}</style></head>"
            f"<body>{''.join(body)}</body></html>")


def write(report, reports_dir=None, docs_dir=None, history_dir=None):
    reports_dir = reports_dir or settings.REPORTS_DIR
    docs_dir = docs_dir or settings.DOCS_DIR
    history_dir = history_dir or settings.HISTORY_DIR
    markdown_text = to_markdown(report)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "latest.md").write_text(markdown_text, encoding="utf-8")
    store.save_json(report, reports_dir / "latest.json")
    store.save_json(report, history_dir / f"{report['as_of']}.json")
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "index.html").write_text(to_html(markdown_text, f"台股價量型態 {report['as_of']}"), encoding="utf-8")
    return markdown_text
