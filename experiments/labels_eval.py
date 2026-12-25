"""固定週期標籤對照實驗（只在 label-experiment 分支執行，不屬於每日流程）。

問題：把進場標籤從「先漲 2x、才跌 1x」改成「5 日／10 日扣成本後報酬 > 0」，
能不能找到在追蹤期仍然賺錢的進場型態？

事先固定的做法：
- 母體、型態語言、搜尋（beam search、400 個候選）、訓練／隔離／驗證期切分、BH FDR 10%、陰性對照，
  全部沿用每日流程的進場設定；切分用同一個 120 日上限，所以驗證期與現行進場完全相同。
- 標籤：L5 = 5 日後報酬扣來回成本 0.585% 仍 > 0；L10 同理用 10 日。
- 判準 B 的對應：驗證期勝率同時顯著高於 50% 與同日基準。
- 主要結果在追蹤期（驗證期之後，到資料最後一個算得出報酬的交易日）：通過型態的聯集，
  每筆訊號扣成本後報酬的平均，和 0 以及同日整個進場母體的平均比較；日期與股票兩向群聚標準誤；
  兩個標籤各一個檢定，Bonferroni α = 0.025。
- 現行關卡標籤的進場型態為 0 個，等同不交易（報酬 0）。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twpv import settings, store  # noqa: E402
from twpv.discover import run_kind  # noqa: E402
from twpv.grid import Grid  # noqa: E402
from twpv.literals import FeatureBank  # noqa: E402
from twpv.stats import two_way  # noqa: E402

HORIZONS = (5, 10)
ALPHA = 0.05 / len(HORIZONS)
NULL_SEED = 20261221
RESULTS = ROOT / "experiments" / "results"


def net_returns(grid, h):
    out = np.full((grid.T, grid.S), np.nan)
    same = grid.seg[h:] == grid.seg[: grid.T - h]
    out[: grid.T - h] = np.where(same, np.expm1(grid.P[h:] - grid.P[: grid.T - h]) - settings.ROUND_TRIP_COST, np.nan)
    return out


def labels(net):
    return np.where(np.isfinite(net), (net > 0).astype(np.float32), np.nan).astype(np.float32)


def window_stats(mask, net, grid, start, end):
    rows = np.zeros(grid.T, dtype=bool)
    rows[start:end + 1] = True
    pop = grid.elig & rows[:, None] & np.isfinite(net)
    count = pop.sum(axis=1)
    base = np.where(count > 0, np.where(pop, net, 0.0).sum(axis=1) / np.maximum(count, 1), np.nan)
    base_win = np.where(count > 0, (pop & (net > 0)).sum(axis=1) / np.maximum(count, 1), np.nan)
    t, j = np.nonzero(mask & pop)
    if len(t) == 0:
        return {"n": 0}
    r = net[t, j]
    st = two_way(r, base[t], t, j, threshold=0.0)
    return {"n": int(len(r)), "dates": st["dates"], "stocks": st["stocks"], "mean": st["p"], "base_mean": st["q"],
            "se": st["se_p"], "se_edge": st["se_e"], "pval_vs_zero": st["pval_p"], "pval_vs_base": st["pval_e"],
            "pval": st["pval"], "median": float(np.median(r)), "win": float((r > 0).mean()),
            "base_win": float(np.mean(base_win[t]))}


def masks(grid, items):
    bank, cache, out = FeatureBank(grid), {}, []
    for item in items:
        mask = grid.elig.copy()
        for lid in item["literals"]:
            if lid not in cache:
                cache[lid] = bank.matrix(lid)
            mask &= cache[lid]
        out.append(mask)
    return out


def main():
    grid = Grid(store.load_panel(), store.load_disposals())
    settings.BREAKEVEN["entry"] = 0.5
    report = {"cost": settings.ROUND_TRIP_COST, "alpha": ALPHA, "last_date": grid.date_str(grid.T - 1), "labels": {}}
    for h in HORIZONS:
        net = net_returns(grid, h)
        y = labels(net)
        real = run_kind(grid, "entry", y=y, log=print)
        null = run_kind(grid, "entry", y=y, null_seed=NULL_SEED, log=print)
        h0, h1 = (grid.index_of(day) for day in real["holdout_range"])
        start, end = h1 + 1, grid.T - 1 - h
        official = real["official"]
        pattern_masks = masks(grid, official)
        union = np.zeros((grid.T, grid.S), dtype=bool)
        for m in pattern_masks:
            union |= m
        per_pattern = [window_stats(m, net, grid, start, end) for m in pattern_masks]
        tracked = [p for p in per_pattern if p["n"]]
        track = window_stats(union, net, grid, start, end)
        hold = window_stats(union, net, grid, h0, h1)
        verdict = bool(track.get("n") and track["pval"] < ALPHA)
        report["labels"][f"L{h}"] = {
            "horizon": h, "train_range": real["train_range"], "holdout_range": real["holdout_range"],
            "track_range": [grid.date_str(start), grid.date_str(end)] if end >= start else None,
            "train_base": real["train_base"], "holdout_base": real["holdout_base"],
            "official": len(official), "watch": len(real["watch"]), "holdout_check": real["holdout_check"],
            "null_official": len(null["official"]), "null_watch": len(null["watch"]),
            "union_holdout": hold, "union_track": track,
            "patterns_tracked": len(tracked),
            "patterns_beating_base": sum(p["mean"] > p["base_mean"] for p in tracked),
            "patterns_positive": sum(p["mean"] > 0 for p in tracked),
            "better_than_current": verdict,
            "top_patterns": [{"text": item["text"], "holdout_p": item["holdout"]["p"], "holdout_q": item["holdout"]["q"],
                              "track": stats} for item, stats in list(zip(official, per_pattern))[:10]],
        }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "labels_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float),
                                                 encoding="utf-8")
    text = render(report)
    (RESULTS / "labels_report.md").write_text(text, encoding="utf-8")
    print(text)


def _pct(x, signed=False):
    if x is None:
        return "—"
    return f"{100 * x:+.2f}%" if signed else f"{100 * x:.1f}%"


def render(r):
    lines = ["# 固定週期標籤對照實驗", "",
             f"成本：來回 {100 * r['cost']:.3f}%（手續費以牌告價計）；主要檢定 α = {r['alpha']:.3f}（Bonferroni，2 個標籤）。資料到 {r['last_date']}。", ""]
    for key, v in r["labels"].items():
        c = v["holdout_check"]
        lines += [f"## {key}：{v['horizon']} 日扣成本報酬 > 0", "",
                  f"- 訓練期 {v['train_range'][0]} ~ {v['train_range'][1]}（基準勝率 {_pct(v['train_base'])}）；"
                  f"驗證期 {v['holdout_range'][0]} ~ {v['holdout_range'][1]}（{_pct(v['holdout_base'])}）；"
                  f"追蹤期 {v['track_range'][0] + ' ~ ' + v['track_range'][1] if v['track_range'] else '—'}。",
                  f"- 驗證期 400 個候選：高於同日基準 {c['above_base']}、高於 50% {c['above_breakeven']}、兩者皆高 {c['above_both']}、"
                  f"兩項 p < 0.05 {c['nominal']}；通過 FDR {v['official']} 個（陰性對照 {v['null_official']} 個）。"]
        for name, s in (("驗證期（入選所用，偏樂觀）", v["union_holdout"]), ("追蹤期（主要結果）", v["union_track"])):
            if not s.get("n"):
                lines.append(f"- 通過型態聯集，{name}：沒有訊號。")
                continue
            lines.append(f"- 通過型態聯集，{name}：{s['n']} 筆、{s['dates']} 天；扣成本報酬平均 {_pct(s['mean'], True)}"
                         f"（同日母體 {_pct(s['base_mean'], True)}），中位數 {_pct(s['median'], True)}，"
                         f"勝率 {_pct(s['win'])}（同日 {_pct(s['base_win'])}）；p（對 0）{s['pval_vs_zero']:.3g}、p（對基準）{s['pval_vs_base']:.3g}。")
        if v["patterns_tracked"]:
            lines.append(f"- 個別型態（追蹤期有訊號者 {v['patterns_tracked']} 個）：平均報酬勝過同日母體 {v['patterns_beating_base']} 個、"
                         f"平均報酬為正 {v['patterns_positive']} 個。")
        lines += [f"- 結論（事先固定的規則）：{'比現行好' if v['better_than_current'] else '沒有證據比現行好'}。", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
