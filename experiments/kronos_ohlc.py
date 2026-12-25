"""Kronos 直接預測 T+3、T+5 的 OHLC，成功率是多少（只在 kronos-experiment 分支執行）。

事先固定的做法：
- 輸入：上市＋上櫃普通股的還原日 K（開高低收＋成交量）。
  M1 Kronos-mini（上下文上限 2048）：餵 2021-12-01 到 T 的全部交易日（約 2.6～5 年）。
  M2 Kronos-small（上下文上限 512）：餵最近 512 個交易日（約 2 年），這是它能吃的上限。
- 預測：T+1～T+5 的開高低收，溫度 1.0、top_p 0.9，每檔取 S 條路徑的平均。
- 評估日：2024-07-01（Kronos 預訓練資料截止之後）起，每 5 個交易日抽 1 天，到 T+5 還有資料的最後一天。
  每天從「2021-12-01 起連續有資料、且到 T+5 都沒有斷點」的股票中固定種子抽 150 檔；兩個模型用同一批。
- 主要指標（h = 3、5）：
  P1 方向命中率：預測收盤相對 T 收盤的漲跌方向是否正確（實際平盤的樣本排除）。
     須同時顯著高於 50% 與同日隨機基準（依當天預測漲的比例與實際漲的比例算出的隨機命中率）。
  P2 四價全中率：T+h 的開高低收四個價都落在實際值 ±2% 以內。
     須顯著高於樸素 K 棒（開＝收＝T 收盤，高低＝近 20 日平均上下影距離）的全中率。
  2 模型 × 2 週期 × 2 指標共 8 個檢定，以 BH 控制 FDR 10%；標準誤依日期與股票兩向群聚。
- 其餘（各價中位誤差、收盤 ±1/2/3% 命中、K 棒顏色、動能基準、排序相關）只描述。

用法：
  python experiments/kronos_ohlc.py probe --shards 8
  python experiments/kronos_ohlc.py forecast --model small --shard 0 --shards 8 --samples 3
  python experiments/kronos_ohlc.py evaluate --samples 3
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

from twpv import store  # noqa: E402
from twpv.grid import Grid  # noqa: E402
from twpv.stats import benjamini_hochberg, two_way  # noqa: E402

MODELS = {
    "mini": {"model": "NeoQuasar/Kronos-mini", "tokenizer": "NeoQuasar/Kronos-Tokenizer-2k", "context": 2048},
    "small": {"model": "NeoQuasar/Kronos-small", "tokenizer": "NeoQuasar/Kronos-Tokenizer-base", "context": 512},
}
PRED_LEN = 5
HORIZONS = (3, 5)
START = "2024-07-01"
STEP = 5
PER_DATE = 150
BATCH = 32
TEMPERATURE = 1.0
TOP_P = 0.9
TOLERANCE = 0.02
SHAPE_DAYS = 20
SAMPLE_CHOICES = (5, 3, 1)
BUDGET_MINUTES = 150
FDR_Q = 0.10
OUT = ROOT / "out"
RESULTS = ROOT / "experiments" / "results"


def load_grid():
    return Grid(store.load_panel(), store.load_disposals())


def build_pairs(grid):
    t0 = grid.index_of(START)
    last = grid.T - 1 - PRED_LEN
    dates = list(range(t0, last + 1, STEP))
    pairs = []
    for t in dates:
        ok = (grid.traded[t] & grid.present[0] & (grid.seg[0] == grid.seg[t + PRED_LEN])
              & (grid.seg[t] == grid.seg[t + PRED_LEN]))
        if t >= SHAPE_DAYS:
            ok &= grid.seg[t - SHAPE_DAYS] == grid.seg[t]
        cols = np.nonzero(ok)[0]
        rng = np.random.default_rng(20261225 + t)
        chosen = np.sort(rng.choice(cols, size=min(PER_DATE, len(cols)), replace=False))
        pairs.extend((t, int(j)) for j in chosen)
    return dates, pairs


def lookback(model, t):
    return t + 1 if model == "mini" else min(MODELS["small"]["context"], t + 1)


def series(grid, t, j, length):
    rows = slice(t - length + 1, t + 1)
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


def load_predictor(name):
    import torch
    sys.path.insert(0, str(ROOT / "kronos"))
    from model import Kronos, KronosPredictor, KronosTokenizer
    torch.set_num_threads(os.cpu_count() or 4)
    spec = MODELS[name]
    tokenizer = KronosTokenizer.from_pretrained(spec["tokenizer"])
    model = Kronos.from_pretrained(spec["model"])
    tokenizer.eval()
    model.eval()
    return KronosPredictor(model, tokenizer, device="cpu", max_context=spec["context"])


def predict(predictor, grid, model, t, stocks, samples, seed):
    import torch
    torch.manual_seed(seed)
    length = lookback(model, t)
    frames, xs, ys = zip(*(series(grid, t, j, length) for j in stocks))
    preds = predictor.predict_batch(list(frames), list(xs), list(ys), pred_len=PRED_LEN, T=TEMPERATURE,
                                    top_k=0, top_p=TOP_P, sample_count=samples, verbose=False)
    out = []
    for pred in preds:
        values = pred[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
        out.append(values.reshape(-1))
    return out


def probe(args):
    grid = load_grid()
    dates, pairs = build_pairs(grid)
    last_t = max(t for t, _ in pairs)
    per_path = {}
    for name in MODELS:
        predictor = load_predictor(name)
        stocks = [j for t, j in pairs if t == last_t][:BATCH]
        predict(predictor, grid, name, last_t, stocks[:4], 1, 0)
        start = time.time()
        values = predict(predictor, grid, name, last_t, stocks, 1, 1)
        per_path[name] = (time.time() - start) / len(stocks)
        if not np.isfinite(np.asarray(values)).all():
            raise SystemExit(f"{name}: probe produced non-finite values")
    per_shard = math.ceil(len(pairs) / args.shards)
    slowest = max(per_path.values())
    samples = 1
    for choice in SAMPLE_CHOICES:
        if per_shard * slowest * choice / 60 <= BUDGET_MINUTES:
            samples = choice
            break
    info = {"dates": len(dates), "pairs": len(pairs), "per_shard": per_shard,
            "seconds_per_series_path_at_longest_context": {k: round(v, 3) for k, v in per_path.items()},
            "samples": samples, "estimated_minutes_per_shard": {k: round(per_shard * v * samples / 60, 1)
                                                                for k, v in per_path.items()},
            "first_date": grid.date_str(dates[0]), "last_date": grid.date_str(dates[-1])}
    print(json.dumps(info, ensure_ascii=False, indent=1))
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a", encoding="utf-8") as fh:
        fh.write(f"samples={samples}\n")


def forecast(args, predictor=None):
    grid = load_grid()
    _, pairs = build_pairs(grid)
    mine = pairs[args.shard::args.shards]
    predictor = predictor or load_predictor(args.model)
    by_date = {}
    for t, j in mine:
        by_date.setdefault(t, []).append(j)
    rows, started, done = [], time.time(), 0
    for t in sorted(by_date):
        stocks = by_date[t]
        for k in range(0, len(stocks), BATCH):
            chunk = stocks[k:k + BATCH]
            values = predict(predictor, grid, args.model, t, chunk, args.samples, seed=t * 1000 + k)
            rows.extend([t, j, *v] for j, v in zip(chunk, values))
            done += len(chunk)
        print(f"{grid.date_str(t)}: {done}/{len(mine)} series, {time.time() - started:.0f}s", flush=True)
    columns = ["t", "j"] + [f"{p}{d}" for d in range(1, PRED_LEN + 1) for p in ("o", "h", "l", "c")]
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_parquet(OUT / f"ohlc-{args.model}-{args.shard:02d}.parquet", index=False)
    print(f"{args.model} shard {args.shard}: {len(rows)} forecasts in {time.time() - started:.0f}s")


def _test(y, base, t, j, threshold):
    res = two_way(np.asarray(y, float), np.asarray(base, float), np.asarray(t), np.asarray(j), threshold)
    res["ci_lo"], res["ci_hi"] = res["p"] - 1.96 * res["se_p"], res["p"] + 1.96 * res["se_p"]
    res["edge"] = res["p"] - res["q"]
    res["edge_lo"], res["edge_hi"] = res["edge"] - 1.96 * res["se_e"], res["edge"] + 1.96 * res["se_e"]
    return res


def _same_day_random(t, pred_up, act_up):
    frame = pd.DataFrame({"t": t, "u": pred_up.astype(float), "a": act_up.astype(float)})
    daily = frame.groupby("t")[["u", "a"]].transform("mean")
    return (daily["u"] * daily["a"] + (1 - daily["u"]) * (1 - daily["a"])).to_numpy()


def _rank_ic(t, pred, act):
    ics = []
    for day in np.unique(t):
        m = t == day
        if m.sum() >= 20:
            ics.append(pd.Series(pred[m]).rank().corr(pd.Series(act[m]).rank()))
    ics = np.asarray([x for x in ics if np.isfinite(x)])
    se = ics.std(ddof=1) / math.sqrt(len(ics))
    return {"dates": int(len(ics)), "mean": float(ics.mean()), "t": float(ics.mean() / se) if se > 0 else float("nan")}


def evaluate(args):
    grid = load_grid()
    _, pairs = build_pairs(grid)
    shape_hi = np.full((grid.T, grid.S), np.nan)
    shape_lo = np.full((grid.T, grid.S), np.nan)
    dh, dl = grid.hi - grid.P, grid.lo - grid.P
    csum_h = np.nancumsum(np.nan_to_num(dh), axis=0)
    csum_l = np.nancumsum(np.nan_to_num(dl), axis=0)
    shape_hi[SHAPE_DAYS:] = (csum_h[SHAPE_DAYS:] - csum_h[:-SHAPE_DAYS]) / SHAPE_DAYS
    shape_lo[SHAPE_DAYS:] = (csum_l[SHAPE_DAYS:] - csum_l[:-SHAPE_DAYS]) / SHAPE_DAYS
    results, primary = {}, []
    for name in MODELS:
        files = sorted(OUT.glob(f"ohlc-{name}-*.parquet"))
        frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        t = frame["t"].to_numpy()
        j = frame["j"].to_numpy()
        model = {"forecasts": int(len(frame)), "finite": int(np.isfinite(frame.drop(columns=["t", "j"]).to_numpy()).all(axis=1).sum()),
                 "dates": int(len(np.unique(t))), "stocks": int(len(np.unique(j)))}
        for h in HORIZONS:
            anchor = grid.P[t, j]
            act = {p: np.exp(arr[t + h, j] - anchor) for p, arr in (("o", grid.op), ("h", grid.hi), ("l", grid.lo), ("c", grid.P))}
            pred = {p: frame[f"{p}{h}"].to_numpy() for p in ("o", "h", "l", "c")}
            naive = {"o": np.ones(len(t)), "c": np.ones(len(t)), "h": np.exp(shape_hi[t, j]), "l": np.exp(shape_lo[t, j])}
            move = act["c"] - 1.0
            valid = np.isfinite(move) & (move != 0) & np.isfinite(pred["c"])
            hit = (np.sign(pred["c"] - 1.0) == np.sign(move))[valid]
            base = _same_day_random(t[valid], (pred["c"] > 1.0)[valid], (move > 0)[valid])
            p1 = _test(hit, base, t[valid], j[valid], 0.5)
            ok = np.isfinite(naive["h"]) & np.isfinite(naive["l"]) & np.all([np.isfinite(pred[p]) & np.isfinite(act[p]) for p in pred], axis=0)
            kr_all = np.all([np.abs(pred[p] / act[p] - 1.0) <= TOLERANCE for p in pred], axis=0)[ok]
            nv_all = np.all([np.abs(naive[p] / act[p] - 1.0) <= TOLERANCE for p in pred], axis=0)[ok]
            p2 = _test(kr_all.astype(float), nv_all.astype(float), t[ok], j[ok], 0.0)
            detail = {}
            for p in ("o", "h", "l", "c"):
                ek, en = np.abs(pred[p] / act[p] - 1.0)[ok], np.abs(naive[p] / act[p] - 1.0)[ok]
                detail[p] = {"median_err": float(np.median(ek)), "naive_median_err": float(np.median(en)),
                             "beats_naive": float(np.mean(ek < en))}
            close_tol = {f"{int(tol * 100)}%": {"kronos": float(np.mean(np.abs(pred["c"] / act["c"] - 1.0)[ok] <= tol)),
                                                "naive": float(np.mean(np.abs(1.0 / act["c"] - 1.0)[ok] <= tol))}
                         for tol in (0.01, 0.02, 0.03)}
            color_valid = valid & np.isfinite(act["o"]) & (act["c"] != act["o"])
            color_hit = ((pred["c"] > pred["o"]) == (act["c"] > act["o"]))[color_valid]
            color_base = _same_day_random(t[color_valid], (pred["c"] > pred["o"])[color_valid], (act["c"] > act["o"])[color_valid])
            past = grid.P[t, j] - grid.P[np.maximum(t - h, 0), j]
            mom_hit = (np.sign(past) == np.sign(move))[valid & (past != 0)]
            model[f"h{h}"] = {
                "direction": p1, "all_four_2pct": p2, "per_price": detail, "close_within": close_tol,
                "candle_color": {"n": int(color_valid.sum()), "hit": float(color_hit.mean()), "same_day_random": float(color_base.mean())},
                "momentum_direction_hit": float(mom_hit.mean()), "zero_move_excluded": int((np.isfinite(move) & (move == 0)).sum()),
                "rank_ic": _rank_ic(t[valid], pred["c"][valid] - 1.0, move[valid]),
            }
            primary.append((name, h, "direction", p1["pval"]))
            primary.append((name, h, "all_four_2pct", p2["pval_e"]))
        results[name] = model
    passed = benjamini_hochberg([p for *_, p in primary], FDR_Q)
    for (name, h, metric, _), ok in zip(primary, passed):
        results[name][f"h{h}"][metric]["passes"] = bool(ok)
    meta = {"models": MODELS, "pred_len": PRED_LEN, "temperature": TEMPERATURE, "top_p": TOP_P, "samples": args.samples,
            "start": START, "step": STEP, "per_date": PER_DATE, "tolerance": TOLERANCE, "pairs": len(pairs),
            "kronos_commit": os.environ.get("KRONOS_COMMIT"), "data_last_date": grid.date_str(grid.T - 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "kronos_ohlc_results.json").write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False,
                                                                 indent=1, default=float), encoding="utf-8")
    text = render(meta, results)
    (RESULTS / "kronos_ohlc_report.md").write_text(text, encoding="utf-8")
    print(text)


def _pct(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def render(meta, results):
    names = {"mini": "Kronos-mini（餵 2021-12 起全部日 K）", "small": "Kronos-small（餵最近 512 日）"}
    price = {"o": "開", "h": "高", "l": "低", "c": "收"}
    lines = ["# Kronos 預測 T+3、T+5 開高低收的成功率", "",
             f"評估日：{meta['start']} 起每 {meta['step']} 個交易日一天，每天 {meta['per_date']} 檔，共 {meta['pairs']} 組；"
             f"每檔 {meta['samples']} 條路徑平均；資料到 {meta['data_last_date']}。8 個主要檢定以 BH 控制 FDR 10%。", ""]
    for name, model in results.items():
        lines += [f"## {names[name]}", "", f"預測 {model['forecasts']} 組（{model['dates']} 天、{model['stocks']} 檔）。", "",
                  "| 指標 | T+3 | T+5 |", "|---|---|---|"]
        cells = {}
        for h in HORIZONS:
            r = model[f"h{h}"]
            d, a = r["direction"], r["all_four_2pct"]
            cells.setdefault("dir", []).append(f"{_pct(d['p'])}（隨機 {_pct(d['q'])}；p={d['pval']:.3g}；{'通過' if d['passes'] else '未通過'}）")
            cells.setdefault("all", []).append(f"{_pct(a['p'])}（樸素 {_pct(a['q'])}；p={a['pval_e']:.3g}；{'通過' if a['passes'] else '未通過'}）")
            cells.setdefault("ci", []).append(f"{_pct(d['ci_lo'])}～{_pct(d['ci_hi'])}")
            cells.setdefault("mom", []).append(_pct(r["momentum_direction_hit"]))
            cells.setdefault("color", []).append(f"{_pct(r['candle_color']['hit'])}（隨機 {_pct(r['candle_color']['same_day_random'])}）")
            cells.setdefault("ic", []).append(f"{r['rank_ic']['mean']:+.3f}（t={r['rank_ic']['t']:+.2f}）")
            for tol, v in r["close_within"].items():
                cells.setdefault(f"tol{tol}", []).append(f"{_pct(v['kronos'])}（不變 {_pct(v['naive'])}）")
            for p in ("o", "h", "l", "c"):
                v = r["per_price"][p]
                cells.setdefault(f"err{p}", []).append(f"{_pct(v['median_err'])}（樸素 {_pct(v['naive_median_err'])}；勝 {_pct(v['beats_naive'])}）")
        rows = [("主要：漲跌方向命中率", "dir"), ("　方向命中 95% 區間", "ci"), ("主要：四價都在 ±2% 內", "all"),
                ("動能基準方向命中（過去 h 日方向）", "mom"), ("K 棒顏色命中", "color"), ("預測與實際報酬排序相關", "ic")]
        rows += [(f"收盤在 ±{tol} 內", f"tol{tol}") for tol in ("1%", "2%", "3%")]
        rows += [(f"{price[p]}價中位誤差（勝過樸素的比例）", f"err{p}") for p in ("o", "h", "l", "c")]
        lines += [f"| {label} | {' | '.join(cells[key])} |" for label, key in rows] + [""]
    lines += ["說明：方向命中排除實際平盤；同日隨機基準 = 當天預測漲的比例 × 實際漲的比例 + 兩者都跌的比例。"
              "樸素 K 棒：開＝收＝T 收盤，高、低＝近 20 日平均的上、下影距離。價格皆為還原價。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "forecast", "evaluate"])
    parser.add_argument("--model", choices=list(MODELS), default="small")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    {"probe": probe, "forecast": forecast, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
