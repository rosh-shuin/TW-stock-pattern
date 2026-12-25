"""Kronos 對照實驗（只在 kronos-experiment 分支執行，不屬於每日流程）。

只用 Kronos 預訓練資料截止（2024-06）之後的交易日。在本專案的驗證期每 10 個交易日、
追蹤期每個交易日，用 Kronos-small 以前 90 日 K 線預測未來 10 個交易日，依預測報酬排序，
再用判準 B（顯著高於損益兩平 1/3 與同日基準）檢驗：

  E1 進場：驗證期每日預測報酬最高的 10%，之後先漲 2x、才跌 1x 的比例
  X1 出場：驗證期已走出波段者中預測報酬最低的 10%，之後先跌 1x、才漲 0.5x 的比例
  X2 出場：同 X1，改在追蹤期；並和本專案通過驗證的出場型態在同樣日期對照

三個主要檢定以 Benjamini–Hochberg 控制 FDR 10%。其餘數字（十分位、排序相關、前 2%）只描述，不做為結論。

用法：
  python experiments/kronos_eval.py probe --shards 16
  python experiments/kronos_eval.py forecast --shard 0 --shards 16 --samples 3
  python experiments/kronos_eval.py evaluate --samples 3
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twpv import settings, store  # noqa: E402
from twpv.discover import labels_for  # noqa: E402
from twpv.grid import Grid  # noqa: E402
from twpv.literals import FeatureBank  # noqa: E402
from twpv.stats import benjamini_hochberg, two_way  # noqa: E402

LOOKBACK = 90
PRED_LEN = 10
STEP = 10
BATCH = 64
TEMPERATURE = 1.0
TOP_P = 0.9
TOP_FRACTION = 0.10
MODEL_ID = "NeoQuasar/Kronos-small"
TOKENIZER_ID = "NeoQuasar/Kronos-Tokenizer-base"
SAMPLE_CHOICES = (5, 3, 1)
BUDGET_MINUTES = 150
OUT = ROOT / "out"
RESULTS = ROOT / "experiments" / "results"


def load_context():
    grid = Grid(store.load_panel(), store.load_disposals())
    library = json.loads(settings.LIBRARY_FILE.read_text(encoding="utf-8"))
    return grid, library


def windows(grid, library):
    summary = library["runs"][-1]["summary"]
    e0, e1 = (grid.index_of(day) for day in summary["entry"]["holdout_range"])
    x0, x1 = (grid.index_of(day) for day in summary["exit"]["holdout_range"])
    sampled = list(range(e0, x1 + 1, STEP))
    return {"entry": (e0, e1), "exit": (x0, x1), "track": (x1 + 1, grid.T - 1), "sampled": sampled}


def covered(grid):
    ok = np.zeros((grid.T, grid.S), dtype=bool)
    ok[LOOKBACK - 1:] = grid.seg[LOOKBACK - 1:] == grid.seg[: grid.T - LOOKBACK + 1]
    return ok


def build_tasks(grid, win):
    ok = covered(grid)
    rows = []
    for t in win["sampled"]:
        mask = grid.elig[t] if t <= win["entry"][1] else grid.exit_pop[t]
        rows.extend((t, int(j)) for j in np.nonzero(mask & ok[t])[0])
    for t in range(win["track"][0], win["track"][1] + 1):
        rows.extend((t, int(j)) for j in np.nonzero(grid.exit_pop[t] & ok[t])[0])
    return sorted(set(rows))


def series(grid, t, j):
    rows = slice(t - LOOKBACK + 1, t + 1)
    anchor = grid.P[t, j]
    frame = pd.DataFrame({
        "open": np.exp(grid.op[rows, j] - anchor),
        "high": np.exp(grid.hi[rows, j] - anchor),
        "low": np.exp(grid.lo[rows, j] - anchor),
        "close": np.exp(grid.P[rows, j] - anchor),
        "volume": np.nan_to_num(grid.vol[rows, j], nan=0.0),
    }).astype(np.float64)
    x_ts = pd.Series(pd.to_datetime(grid.dates[rows]))
    y_ts = pd.Series(pd.bdate_range(pd.Timestamp(grid.dates[t]) + pd.Timedelta(days=1), periods=PRED_LEN))
    return frame, x_ts, y_ts


def load_predictor():
    import torch
    sys.path.insert(0, str(ROOT / "kronos"))
    from model import Kronos, KronosPredictor, KronosTokenizer
    torch.set_num_threads(os.cpu_count() or 4)
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
    model = Kronos.from_pretrained(MODEL_ID)
    tokenizer.eval()
    model.eval()
    return KronosPredictor(model, tokenizer, device="cpu", max_context=512)


def score_batch(predictor, grid, items, samples, seed):
    import torch
    torch.manual_seed(seed)
    frames, xs, ys = zip(*(series(grid, t, j) for t, j in items))
    preds = predictor.predict_batch(list(frames), list(xs), list(ys), pred_len=PRED_LEN, T=TEMPERATURE,
                                    top_k=0, top_p=TOP_P, sample_count=samples, verbose=False)
    out = []
    for pred in preds:
        last = float(pred["close"].iloc[-1])
        out.append(math.log(last) if last > 0 else float("nan"))
    return out


def probe(args):
    grid, library = load_context()
    win = windows(grid, library)
    tasks = build_tasks(grid, win)
    predictor = load_predictor()
    first = tasks[:BATCH]
    score_batch(predictor, grid, first[:8], 1, 0)
    start = time.time()
    scores = score_batch(predictor, grid, first, 1, 1)
    per_path = (time.time() - start) / len(first)
    per_shard = math.ceil(len(tasks) / args.shards)
    samples = 1
    for choice in SAMPLE_CHOICES:
        if per_shard * per_path * choice / 60 <= BUDGET_MINUTES:
            samples = choice
            break
    info = {"tasks": len(tasks), "per_shard": per_shard, "seconds_per_series_path": round(per_path, 4),
            "samples": samples, "estimated_minutes_per_shard": round(per_shard * per_path * samples / 60, 1),
            "finite_scores_in_probe": int(np.isfinite(scores).sum()), "window": {k: (
                [grid.date_str(v[0]), grid.date_str(v[1])] if k != "sampled" else len(v)) for k, v in win.items()}}
    print(json.dumps(info, ensure_ascii=False, indent=1))
    if not info["finite_scores_in_probe"]:
        raise SystemExit("probe produced no finite scores")
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a", encoding="utf-8") as fh:
        fh.write(f"samples={samples}\n")


def forecast(args, predictor=None):
    grid, library = load_context()
    tasks = build_tasks(grid, windows(grid, library))[args.shard::args.shards]
    predictor = predictor or load_predictor()
    by_date = {}
    for t, j in tasks:
        by_date.setdefault(t, []).append(j)
    rows, started, done = [], time.time(), 0
    for t in sorted(by_date):
        stocks = by_date[t]
        for k in range(0, len(stocks), BATCH):
            items = [(t, j) for j in stocks[k:k + BATCH]]
            scores = score_batch(predictor, grid, items, args.samples, seed=t * 1000 + k)
            rows.extend((t, j, str(grid.codes[j]), grid.date_str(t), s) for (_, j), s in zip(items, scores))
            done += len(items)
        print(f"{grid.date_str(t)}: {done}/{len(tasks)} series, {time.time() - started:.0f}s", flush=True)
    OUT.mkdir(exist_ok=True)
    frame = pd.DataFrame(rows, columns=["t", "j", "code", "date", "score"])
    frame.to_parquet(OUT / f"scores-{args.shard:02d}.parquet", index=False)
    print(f"shard {args.shard}: {len(frame)} scores in {time.time() - started:.0f}s")


def _test(y, base, tt, jj):
    if len(y) == 0:
        return None
    res = two_way(np.asarray(y, float), np.asarray(base, float), np.asarray(tt), np.asarray(jj), 1 / 3)
    res["ci_lo"], res["ci_hi"] = res["p"] - 1.96 * res["se_p"], res["p"] + 1.96 * res["se_p"]
    res["edge"] = res["p"] - res["q"]
    res["edge_lo"], res["edge_hi"] = res["edge"] - 1.96 * res["se_e"], res["edge"] + 1.96 * res["se_e"]
    return res


def _collect(dates, S, pop, y, pick):
    ys, bs, ts, js = [], [], [], []
    for t in dates:
        cov = np.isfinite(S[t]) & pop[t]
        known = cov & np.isfinite(y[t])
        if known.sum() < 10:
            continue
        chosen = pick(t, cov) & known
        base = float(y[t][known].mean())
        idx = np.nonzero(chosen)[0]
        ys.extend(y[t][idx])
        bs.extend([base] * len(idx))
        ts.extend([t] * len(idx))
        js.extend(idx)
    return ys, bs, ts, js


def _quantile_pick(S, fraction, top):
    def pick(t, cov):
        values = S[t][cov]
        cut = np.quantile(values, 1 - fraction if top else fraction)
        with np.errstate(invalid="ignore"):
            return (S[t] >= cut) if top else (S[t] <= cut)
    return pick


def _rank_ic(dates, S, pop, R):
    ics = []
    for t in dates:
        m = np.isfinite(S[t]) & pop[t] & np.isfinite(R[t])
        if m.sum() < 20:
            continue
        a = pd.Series(S[t][m]).rank().to_numpy()
        b = pd.Series(R[t][m]).rank().to_numpy()
        ics.append(float(np.corrcoef(a, b)[0, 1]))
    if not ics:
        return None
    arr = np.asarray(ics)
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else float("nan")
    return {"dates": len(arr), "mean": float(arr.mean()), "se": se, "t": float(arr.mean() / se) if se else float("nan"),
            "positive_share": float((arr > 0).mean())}


def evaluate(args):
    grid, library = load_context()
    win = windows(grid, library)
    frames = [pd.read_parquet(p) for p in sorted(OUT.glob("scores-*.parquet"))]
    scores = pd.concat(frames, ignore_index=True)
    S = np.full((grid.T, grid.S), np.nan)
    S[scores["t"].to_numpy(), scores["j"].to_numpy()] = scores["score"].to_numpy()
    y_entry, y_exit = labels_for(grid, "entry"), labels_for(grid, "exit")
    R = np.full((grid.T, grid.S), np.nan)
    with np.errstate(invalid="ignore"):
        R[: grid.T - PRED_LEN] = np.where(grid.seg[PRED_LEN:] == grid.seg[: grid.T - PRED_LEN],
                                          grid.P[PRED_LEN:] - grid.P[: grid.T - PRED_LEN], np.nan)
    e0, e1 = win["entry"]
    x0, x1 = win["exit"]
    entry_dates = [t for t in win["sampled"] if e0 <= t <= e1]
    exit_dates = [t for t in win["sampled"] if x0 <= t <= x1]
    track_dates = list(range(win["track"][0], win["track"][1] + 1))

    passed = [p for p in library["patterns"] if p["kind"] == "exit" and p.get("probation_since")]
    bank, cache = FeatureBank(grid), {}
    union = np.zeros((grid.T, grid.S), dtype=bool)
    for entry in passed:
        mask = grid.exit_pop.copy()
        for lid in entry["literals"]:
            if lid not in cache:
                cache[lid] = bank.matrix(lid)
            mask &= cache[lid]
        union |= mask

    def ours(t, cov):
        return union[t]

    primary = {
        "E1": ("進場：預測報酬最高 10%（驗證期）", _collect(entry_dates, S, grid.elig, y_entry, _quantile_pick(S, TOP_FRACTION, True))),
        "X1": ("出場：預測報酬最低 10%（驗證期）", _collect(exit_dates, S, grid.exit_pop, y_exit, _quantile_pick(S, TOP_FRACTION, False))),
        "X2": ("出場：預測報酬最低 10%（追蹤期）", _collect(track_dates, S, grid.exit_pop, y_exit, _quantile_pick(S, TOP_FRACTION, False))),
    }
    results = {}
    for key, (label, data) in primary.items():
        results[key] = {"label": label, **(_test(*data) or {})}
    pvals = [results[k].get("pval", 1.0) for k in primary]
    for key, ok in zip(primary, benjamini_hochberg(pvals, settings.FDR_Q)):
        results[key]["passes_B"] = bool(ok)
    descriptive = {
        "E1b": ("進場：預測報酬最高 2%（驗證期）", _collect(entry_dates, S, grid.elig, y_entry, _quantile_pick(S, 0.02, True))),
        "E0": ("進場：預測報酬最低 10%（驗證期）", _collect(entry_dates, S, grid.elig, y_entry, _quantile_pick(S, TOP_FRACTION, False))),
        "OURS_X1": (f"出場：本專案 {len(passed)} 個通過型態的聯集（驗證期；型態依驗證期入選，偏樂觀）",
                    _collect(exit_dates, S, grid.exit_pop, y_exit, ours)),
        "OURS_X2": (f"出場：本專案 {len(passed)} 個通過型態的聯集（追蹤期）", _collect(track_dates, S, grid.exit_pop, y_exit, ours)),
    }
    for key, (label, data) in descriptive.items():
        results[key] = {"label": label, **(_test(*data) or {})}
    deciles = []
    for d in range(10):
        lo, hi = d / 10, (d + 1) / 10

        def pick(t, cov, lo=lo, hi=hi):
            values = S[t][cov]
            a, b = np.quantile(values, lo), np.quantile(values, hi)
            with np.errstate(invalid="ignore"):
                return (S[t] >= a) & ((S[t] < b) if hi < 1 else (S[t] <= b))
        ys, bs, ts, js = _collect(entry_dates, S, grid.elig, y_entry, pick)
        deciles.append({"decile": d + 1, "n": len(ys), "win": float(np.mean(ys)) if ys else None,
                        "base": float(np.mean(bs)) if bs else None})
    ic = {"entry": _rank_ic(entry_dates, S, grid.elig, R), "exit_holdout": _rank_ic(exit_dates, S, grid.exit_pop, R),
          "exit_track": _rank_ic(track_dates, S, grid.exit_pop, R)}
    meta = {"model": MODEL_ID, "tokenizer": TOKENIZER_ID, "kronos_commit": os.environ.get("KRONOS_COMMIT"),
            "lookback": LOOKBACK, "pred_len": PRED_LEN, "temperature": TEMPERATURE, "top_p": TOP_P,
            "samples": args.samples, "series": int(len(scores)), "finite": int(np.isfinite(scores["score"]).sum()),
            "entry_window": [grid.date_str(e0), grid.date_str(e1)], "exit_window": [grid.date_str(x0), grid.date_str(x1)],
            "track_window": [grid.date_str(win["track"][0]), grid.date_str(win["track"][1])],
            "dates": {"entry": len(entry_dates), "exit": len(exit_dates), "track": len(track_dates)},
            "passed_exit_patterns": len(passed)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "kronos_results.json").write_text(json.dumps({"meta": meta, "tests": results, "deciles": deciles, "ic": ic},
                                                            ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    scores.to_parquet(RESULTS / "kronos_scores.parquet", index=False)
    (RESULTS / "kronos_report.md").write_text(_report(meta, results, deciles, ic), encoding="utf-8")
    print((RESULTS / "kronos_report.md").read_text(encoding="utf-8"))


def _pct(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _report(meta, results, deciles, ic):
    lines = ["# Kronos 對照實驗結果", "",
             f"模型 {meta['model']}（commit {meta['kronos_commit']}），前 {meta['lookback']} 日預測 {meta['pred_len']} 日，"
             f"溫度 {meta['temperature']}、top_p {meta['top_p']}、每檔 {meta['samples']} 條路徑取平均；共 {meta['series']} 筆預測。",
             f"驗證期：進場 {meta['entry_window'][0]} ~ {meta['entry_window'][1]}（{meta['dates']['entry']} 個抽樣日）、"
             f"出場 {meta['exit_window'][0]} ~ {meta['exit_window'][1]}（{meta['dates']['exit']} 個抽樣日）；"
             f"追蹤期 {meta['track_window'][0]} ~ {meta['track_window'][1]}（{meta['dates']['track']} 個交易日）。", "",
             "判準 B：勝率須同時顯著高於損益兩平 33.3% 與同日基準；三個主要檢定以 BH 控制 FDR 10%。", "",
             "| 代號 | 檢定 | 樣本 | 日數 | 勝率（95% 區間） | 同日基準 | 差距（95% 區間） | p（對 1/3） | p（對基準） | 判準 B |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in results.items():
        if not r.get("n"):
            lines.append(f"| {key} | {r['label']} | 0 | — | — | — | — | — | — | — |")
            continue
        verdict = ("通過" if r.get("passes_B") else "未通過") if "passes_B" in r else "（描述）"
        lines.append(f"| {key} | {r['label']} | {r['n']} | {r['dates']} | {_pct(r['p'])}（{_pct(r['ci_lo'])}~{_pct(r['ci_hi'])}） | "
                     f"{_pct(r['q'])} | {100 * r['edge']:+.1f}（{100 * r['edge_lo']:+.1f}~{100 * r['edge_hi']:+.1f}） | "
                     f"{r['pval_p']:.3g} | {r['pval_e']:.3g} | {verdict} |")
    lines += ["", "## 進場十分位（驗證期，依預測報酬由低到高）", "", "| 十分位 | 樣本 | 勝率 | 同日基準 |", "|---|---|---|---|"]
    lines += [f"| {d['decile']} | {d['n']} | {_pct(d['win'])} | {_pct(d['base'])} |" for d in deciles]
    lines += ["", "## 排序相關（預測報酬 vs 實際 10 日報酬，每日 Spearman）", "",
              "| 範圍 | 日數 | 平均 | t 值 | 為正的日數比例 |", "|---|---|---|---|---|"]
    names = {"entry": "進場母體（驗證期）", "exit_holdout": "出場母體（驗證期）", "exit_track": "出場母體（追蹤期）"}
    for key, v in ic.items():
        if v:
            lines.append(f"| {names[key]} | {v['dates']} | {v['mean']:+.4f} | {v['t']:+.2f} | {_pct(v['positive_share'])} |")
    lines += ["", "說明：勝率與基準只算已有結果的樣本；追蹤期最後幾週的標籤多半還沒有結果，樣本偏向較快觸及關卡者。"
              "標準誤以日期與股票兩向群聚計算。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "forecast", "evaluate"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    {"probe": probe, "forecast": forecast, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
