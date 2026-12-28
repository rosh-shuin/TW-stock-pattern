"""切點研究（探索性：看過主要因子實驗的結果後才做）。只在 factor-experiment 分支執行。
以下的組合範圍與防挖掘方法，全部在看到任何切點結果之前固定。

組合範圍
- 因子組：A（價量）、B（加放空與法人）、C（再加月營收），特徵與主要實驗相同。
- 持有期 H：5、10、20 個交易日。每個 H 用「t+1 開盤到 t+1+H 開盤」的報酬重新訓練模型（LightGBM 參數固定、
  每 20 個交易日只用已實現的歷史重訓，與主要實驗相同），每 5 個交易日對基本母體每檔股票產生一次預測。
- 選股比例 q：預測最高的前 1%、2%、5%、10%、20%、30%、50%。
- 換股緩衝：原持股排名仍在前 q×{1, 2, 3, 5}（最多 100%）以內就續抱，空位再補排名最前的新股。
- 成交金額下限：近 20 日平均 ≥ 1,000 萬、3,000 萬、1 億元。
- 成本：每次來回 0.585%（主要）；手續費三成時約 0.3855%（敏感度）。只對新買進的股票收費。
組合方式
- 持有 H 日＝資金分成 H/5 份，每週輪到一份換股、該份持有 H 日；每週報酬是各份平均。新股若在 t+1 開盤
  已比前一日收盤高 9.5% 以上（接近漲停買不到），該位置當現金。持股期間停牌或有資料斷點的那一週報酬記為 0。
- 基準：同一成交金額下限的全部股票，每週等權。
- 評估期：2023-07-03 起的每週，從各持有期都已建倉完成的第 4 週開始，到資料最後一週。
防挖掘（看結果前先定好）
- 主要：對全部組合「每週扣成本後超額報酬」做 Hansen（2005）SPA 檢定（一致版、t 值形式；平穩區塊自助法、
  平均區塊 6 週、2,000 次，每次重抽都重算 Newey-West 標準誤），問「最好的組合勝過大盤是否只是運氣」，α = 0.05。
  另附 White（2000）Reality Check（不除標準誤）。開跑前用模擬資料檢查過：在全部組合真實超額都是 0、彼此相關
  且有自我相關時，SPA 在 5% 門檻的誤判率約 8%、Reality Check 約 5%；但真正的優勢落在低波動的分散組合時，
  Reality Check 幾乎測不到（檢定力約 4%，SPA 約 58%）。所以兩者都列，SPA p < 0.05 而 Reality Check 不顯著時只算弱證據。
- 次要：只用前半期挑出資訊比率最高的組合，看它在後半期的表現；並算前後半期各組合平均超額的等級相關。
- 其餘（各切點的平均超額、t 值、部位勝率、換股率）只描述、不判定。

用法：
  python experiments/factor_cut.py model --set B --hold 20
  python experiments/factor_cut.py evaluate
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import factor_exp as fe  # noqa: E402
from twpv import store  # noqa: E402
from twpv.grid import Grid  # noqa: E402
from twpv.stats import normal_sf  # noqa: E402

PRED = ROOT / "cut_pred"
OLD_PRED = ROOT / "factor_pred_old"
RESULTS = ROOT / "experiments" / "results"
SETS = ("A", "B", "C")
HOLDS = (5, 10, 20)
QS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
BUFFERS = (1, 2, 3, 5)
FLOORS = (10_000_000, 30_000_000, 100_000_000)
COSTS = {"full": 0.00585, "discount": 0.003 + 2 * 0.001425 * 0.3}
WEEKS_PER_YEAR = 49
NW_LAG = 4
BOOT, BLOCK, SEED = 2000, 6, 2027
ALPHA = 0.05
WARM = 3


def model(set_name, hold):
    import lightgbm as lgb
    grid, rows = fe.build(("A", "B", "C") if set_name in ("B", "C") else ("A",), hold=hold, keep_base=True)
    feats = fe.SETS[set_name]
    tests, retrains = fe.schedule(grid, rows)
    exit_ = fe.ENTRY + hold
    out, started = [], time.time()
    for k, g in enumerate(retrains):
        nxt = retrains[k + 1] if k + 1 < len(retrains) else 10 ** 9
        block = [t for t in tests if g <= t < nxt]
        train = rows[rows["elig"] & (rows["t"] <= g - exit_)]
        booster = lgb.train(fe.PARAMS, lgb.Dataset(train[feats].to_numpy(np.float32), train["y"].to_numpy(np.float32),
                                                   feature_name=feats, free_raw_data=True), fe.ROUNDS)
        test = rows[rows["t"].isin(block)]
        out.append(pd.DataFrame({"t": test["t"].to_numpy(), "j": test["j"].to_numpy(),
                                 "pred": booster.predict(test[feats].to_numpy(np.float32), num_threads=4)}))
        print(f"{set_name}-{hold}: retrain {k + 1}/{len(retrains)} at {grid.date_str(g)} on {len(train):,} rows, "
              f"{len(test):,} predictions, {time.time() - started:.0f}s", flush=True)
    PRED.mkdir(exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(PRED / f"{set_name}_{hold}.parquet", index=False)


class Market:
    """每週（相鄰兩個預測日之間）的報酬、可買進旗標與成交金額。"""

    def __init__(self, grid, weeks):
        P, op = grid.P.astype(np.float64), grid.op.astype(np.float64)
        v = np.nan_to_num(grid.vol.astype(np.float64), nan=0.0)
        adv = fe.roll(np.where(grid.traded, np.nan_to_num(grid.close) * v, 0.0), 20, "mean")
        weeks = np.asarray(weeks)
        a, b = weeks[:-1] + fe.ENTRY, weeks[1:] + fe.ENTRY
        keep = b <= grid.T - 1
        self.form = weeks[:-1][keep]
        a, b = a[keep], b[keep]
        ret = np.expm1(op[b] - op[a])
        ok = grid.present[a] & grid.present[b] & (grid.seg[a] == grid.seg[b])
        self.ret = np.where(ok, ret, np.nan)
        self.gap_ok = grid.traded[a] & (op[a] - P[self.form] < fe.LIMIT_SKIP)
        self.adv = adv[self.form]
        self.W = len(self.form)
        self.dates = [grid.date_str(t) for t in self.form]


def dense(pred, market, S):
    out = np.full((market.W, S), np.nan)
    pos = {t: w for w, t in enumerate(market.form)}
    w = pred["t"].map(pos)
    ok = w.notna().to_numpy()
    out[w[ok].astype(int).to_numpy(), pred["j"].to_numpy()[ok]] = pred["pred"].to_numpy()[ok]
    return out


def simulate(pred, market, univ, hold, q, mult):
    """回傳每週組合報酬、每週新買進占總資金比例、各部位（形成週、股票）清單。"""
    W, S = market.ret.shape
    m = hold // 5
    held = [np.zeros(0, dtype=np.int64) for _ in range(m)]
    target = np.zeros(m)
    port, bought_frac, turnover = np.zeros(W), np.zeros(W), np.full(W, np.nan)
    positions = []
    rank = np.full(S, -1, dtype=np.int64)
    for w in range(W):
        i = w % m
        u = np.nonzero(univ[w])[0]
        if len(u):
            order = u[np.argsort(-pred[w, u], kind="mergesort")]
            n = len(u)
            k = max(1, int(round(q * n)))
            kb = min(n, max(k, int(round(q * mult * n))))
            rank[:] = -1
            rank[order] = np.arange(n)
            prev = held[i]
            keep = prev[(rank[prev] >= 0) & (rank[prev] < kb)]
            keep = keep[np.argsort(rank[keep], kind="mergesort")][:k]
            cand = order[~np.isin(order, keep)][: k - len(keep)]
            bought = cand[market.gap_ok[w, cand]]
            held[i] = np.concatenate([keep, bought])
            target[i] = k
            turnover[w] = len(bought) / k
            bought_frac[w] = len(bought) / k / m
            positions.append((w, held[i].copy()))
        r = 0.0
        for i2 in range(m):
            if target[i2] > 0:
                r += np.nansum(market.ret[w, held[i2]]) / target[i2]
        port[w] = r / m
    return port, bought_frac, turnover, positions


def newey_west(x, lags=NW_LAG):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    d = x - x.mean()
    var = d @ d / n + sum(2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n for k in range(1, lags + 1))
    se = math.sqrt(max(var, 1e-30) / n)
    t = x.mean() / se
    return {"mean": float(x.mean()), "t": float(t), "p": float(normal_sf(t))}


def bootstrap_index(n, rng, boot=BOOT, block=BLOCK):
    idx = np.empty((boot, n), dtype=np.int64)
    p = 1.0 / block
    for b in range(boot):
        start = rng.integers(n, size=n)
        new = rng.random(n) < p
        new[0] = True
        pos = np.empty(n, dtype=np.int64)
        cur = 0
        for t in range(n):
            cur = start[t] if new[t] else (cur + 1) % n
            pos[t] = cur
        idx[b] = pos
    return idx


def nw_se(X, lags=NW_LAG):
    """每一欄平均數的 Newey-West 標準誤（X：週 × 組合）。"""
    n = X.shape[0]
    Xc = X - X.mean(axis=0)
    var = (Xc * Xc).sum(axis=0) / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (Xc[k:] * Xc[:-k]).sum(axis=0) / n
    return np.sqrt(np.maximum(var, 1e-30) / n)


def spa(D, idx):
    """Hansen (2005) SPA（一致版，每次重抽重算標準誤）與 White Reality Check。D：週 × 組合的超額報酬。"""
    n = D.shape[0]
    dbar = D.mean(axis=0)
    stat = dbar / nw_se(D)
    t_obs = max(0.0, float(stat.max()))
    mu_c = np.where(stat <= -np.sqrt(2 * np.log(np.log(n))), dbar, 0.0)
    t_boot, v_boot = np.empty(len(idx)), np.empty(len(idx))
    for b, ix in enumerate(idx):
        X = D[ix]
        m = X.mean(axis=0)
        t_boot[b] = max(0.0, float(((m - dbar + mu_c) / nw_se(X)).max()))
        v_boot[b] = float((m - dbar).max())
    return {"spa_p": float((t_boot > t_obs).mean()), "rc_p": float((v_boot > dbar.max()).mean()),
            "best": int(np.argmax(stat)), "best_mean": int(np.argmax(dbar)), "t_obs": t_obs}


def strategies():
    out = []
    for s in SETS:
        for h in HOLDS:
            for floor in FLOORS:
                for q in QS:
                    seen = set()
                    for mult in BUFFERS:
                        b = min(1.0, q * mult)
                        if b in seen:
                            continue
                        seen.add(b)
                        out.append({"set": s, "hold": h, "floor": floor, "q": q, "mult": mult, "buffer": b})
    return out


def series_all():
    """全部組合的每週超額報酬序列與摘要（evaluate 與 robust 共用）。"""
    started = time.time()
    grid = Grid(store.load_panel(), store.load_disposals())
    preds = {(s, h): pd.read_parquet(PRED / f"{s}_{h}.parquet") for s in SETS for h in HOLDS}
    weeks = sorted(set.intersection(*(set(p["t"].unique()) for p in preds.values())))
    market = Market(grid, weeks)
    P = {k: dense(v, market, grid.S) for k, v in preds.items()}
    have = np.isfinite(P[("A", 5)])
    univ = {f: have & (market.adv >= f) for f in FLOORS}
    bench = {f: np.array([np.nanmean(market.ret[w, univ[f][w]]) if univ[f][w].any() else np.nan
                          for w in range(market.W)]) for f in FLOORS}
    window = np.arange(WARM, market.W)
    rows, series = [], {c: [] for c in COSTS}
    for spec in strategies():
        port, bought, turn, positions = simulate(P[(spec["set"], spec["hold"])], market, univ[spec["floor"]],
                                                 spec["hold"], spec["q"], spec["mult"])
        excess = port - bench[spec["floor"]]
        m = spec["hold"] // 5
        wins, pos_ex = [], []
        cum_b = bench[spec["floor"]]
        for w, stocks in positions:
            if w < WARM or w + m > market.W or not len(stocks):
                continue
            r = np.nan_to_num(market.ret[w:w + m][:, stocks], nan=0.0)
            stock_cum = np.prod(1 + r, axis=0) - 1
            bench_cum = np.prod(1 + cum_b[w:w + m]) - 1
            wins.append(stock_cum > bench_cum)
            pos_ex.append(stock_cum - bench_cum)
        wins = np.concatenate(wins) if wins else np.zeros(0)
        pos_ex = np.concatenate(pos_ex) if pos_ex else np.zeros(0)
        row = dict(spec, holdings=float(np.mean([len(s) for _, s in positions])) if positions else 0.0,
                   turnover=float(np.nanmean(turn[window])), win=float(wins.mean()) if len(wins) else math.nan,
                   pos_excess=float(pos_ex.mean()) if len(pos_ex) else math.nan, gross=newey_west(excess[window])["mean"])
        for c, cost in COSTS.items():
            x = (excess - cost * bought)[window]
            st = newey_west(x)
            row |= {f"{c}_mean": st["mean"], f"{c}_t": st["t"], f"{c}_p": st["p"],
                    f"{c}_ir": float(x.mean() / x.std() * math.sqrt(WEEKS_PER_YEAR)) if x.std() > 0 else math.nan,
                    f"{c}_hitweeks": float((x > 0).mean())}
            series[c].append(x)
        rows.append(row)
    print(f"simulated {len(rows)} strategies over {len(window)} weeks, {time.time() - started:.0f}s", flush=True)
    return grid, market, window, rows, series, preds, univ, bench


def evaluate():
    grid, market, window, rows, series, preds, univ, bench = series_all()
    grid_df = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    idx = bootstrap_index(len(window), rng)
    tests = {c: spa(np.column_stack(series[c]), idx) for c in COSTS}
    half = len(window) // 2
    split = {}
    for c in COSTS:
        D = np.column_stack(series[c])
        first, second = D[:half], D[half:]
        ir_first = first.mean(axis=0) / np.where(first.std(axis=0) > 0, first.std(axis=0), np.inf)
        best = int(np.argmax(ir_first))
        top10 = np.argsort(-ir_first)[:10]
        sec = newey_west(second[:, best])
        split[c] = {"best": best, "best_first_mean": float(first[:, best].mean()), "best_second": sec,
                    "top10_second_mean": float(second[:, top10].mean()),
                    "spearman": float(pd.Series(first.mean(axis=0)).rank().corr(pd.Series(second.mean(axis=0)).rank())),
                    "first_dates": [market.dates[window[0]], market.dates[window[half - 1]]],
                    "second_dates": [market.dates[window[half]], market.dates[window[-1]]]}
    check = None
    if (OLD_PRED / "B.parquet").exists():
        old = pd.read_parquet(OLD_PRED / "B.parquet").merge(preds[("B", 5)], on=["t", "j"], suffixes=("_old", "_new"))
        check = {"rows": len(old), "max_abs_diff": float((old["pred_old"] - old["pred_new"]).abs().max())}
    meta = {"weeks": len(window), "first_week": market.dates[window[0]], "last_week": market.dates[window[-1]],
            "strategies": len(grid_df), "costs": COSTS, "boot": BOOT, "block": BLOCK, "nw_lag": NW_LAG,
            "bench_mean": {str(f): float(np.nanmean(bench[f][window])) for f in FLOORS},
            "universe": {str(f): float(univ[f][window].sum(axis=1).mean()) for f in FLOORS}, "check_vs_main": check}
    RESULTS.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(RESULTS / "cut_grid.csv", index=False)
    (RESULTS / "cut_results.json").write_text(json.dumps({"meta": meta, "tests": tests, "split": split,
                                                          "best_specs": {c: rows[tests[c]["best"]] for c in COSTS},
                                                          "split_specs": {c: rows[split[c]["best"]] for c in COSTS}},
                                                         ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    text = render(meta, tests, split, grid_df)
    (RESULTS / "cut_report.md").write_text(text, encoding="utf-8")
    print(text)


def _pct(x, digits=2):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def _name(r):
    buf = "無緩衝" if r["mult"] == 1 else f"緩衝前{100 * r['buffer']:.0f}%"
    return f"{r['set']}／持有{r['hold']}日／前{100 * r['q']:g}%／{buf}／成交金額≥{r['floor'] / 1e6:.0f}百萬"


def render(meta, tests, split, g):
    lines = ["# 切點研究（探索性）", "",
             f"評估 {meta['first_week']}～{meta['last_week']}，共 {meta['weeks']} 週；{meta['strategies']} 種組合。"
             f"數字是「每週扣成本後、相對同門檻全部股票等權的超額報酬」。主要成本 0.585%／來回（只對新買進收），"
             f"手續費三成情境 {100 * COSTS['discount']:.4f}%。", "",
             "## 防挖掘檢定", ""]
    for c, label in (("full", "主要成本"), ("discount", "手續費三成")):
        t, sp = tests[c], split[c]
        best = g.iloc[t["best"]]
        sb = g.iloc[sp["best"]]
        if t["spa_p"] < ALPHA and t["rc_p"] < ALPHA:
            word = "有證據"
        elif t["spa_p"] < ALPHA:
            word = "只有弱證據（Reality Check 不顯著）"
        else:
            word = "沒有證據"
        lines += [f"- {label}：SPA p={t['spa_p']:.3f}、Reality Check p={t['rc_p']:.3f}，"
                  f"{word}顯示最好的組合勝過大盤不是運氣。"
                  f"事後 t 值最高：{_name(best)}，每週 {_pct(best[f'{c}_mean'], 3)}（t={best[f'{c}_t']:+.2f}）。",
                  f"  前半期（{sp['first_dates'][0]}～{sp['first_dates'][1]}）挑出 {_name(sb)}：前半每週 "
                  f"{_pct(sp['best_first_mean'], 3)}，後半（{sp['second_dates'][0]}～{sp['second_dates'][1]}）每週 "
                  f"{_pct(sp['best_second']['mean'], 3)}（t={sp['best_second']['t']:+.2f}）；前半前 10 名在後半平均 "
                  f"{_pct(sp['top10_second_mean'], 3)}；前後半各組合排名相關 {sp['spearman']:+.2f}。"]
    lines += ["", "## 事後排名前 10（主要成本，會高估）", "",
              "| 組合 | 每週超額 | t | 年化約 | 部位勝率 | 每次換股比例 | 平均檔數 |", "|---|---|---|---|---|---|---|"]
    for _, r in g.sort_values("full_mean", ascending=False).head(10).iterrows():
        lines.append(f"| {_name(r)} | {_pct(r['full_mean'], 3)} | {r['full_t']:+.2f} | {_pct(r['full_mean'] * WEEKS_PER_YEAR, 1)} | "
                     f"{100 * r['win']:.1f}% | {100 * r['turnover']:.0f}% | {r['holdings']:.0f} |")
    base = g[(g["floor"] == FLOORS[0]) & (g["mult"] == 1)]
    for s in SETS:
        lines += ["", f"## {s} 組：選股比例 × 持有期（無緩衝、成交金額≥10百萬，每週扣成本後超額，括號為 t）", "",
                  "| 前 q | " + " | ".join(f"持有 {h} 日" for h in HOLDS) + " |", "|---|" + "---|" * len(HOLDS)]
        for q in QS:
            cells = []
            for h in HOLDS:
                r = base[(base["set"] == s) & (base["hold"] == h) & (base["q"] == q)].iloc[0]
                cells.append(f"{_pct(r['full_mean'], 3)}（{r['full_t']:+.1f}）")
            lines.append(f"| {100 * q:g}% | " + " | ".join(cells) + " |")
    b = g[(g["set"] == "B") & (g["floor"] == FLOORS[0])]
    lines += ["", "## B 組：換股緩衝的效果（成交金額≥10百萬）", "",
              "| 持有期／前 q | 緩衝倍數 | 每次換股比例 | 每週扣成本後超額（t） | 手續費三成 |", "|---|---|---|---|---|"]
    for h in HOLDS:
        for q in (0.05, 0.10, 0.20):
            for _, r in b[(b["hold"] == h) & (b["q"] == q)].iterrows():
                lines.append(f"| {h} 日／前 {100 * q:g}% | {r['mult']}× | {100 * r['turnover']:.0f}% | "
                             f"{_pct(r['full_mean'], 3)}（{r['full_t']:+.1f}） | {_pct(r['discount_mean'], 3)} |")
    lines += ["", "## B 組：部位勝率與選股比例（無緩衝、成交金額≥10百萬；勝率＝持有期間勝過基準的部位比例）", "",
              "| 前 q | " + " | ".join(f"{h} 日勝率／平均超額" for h in HOLDS) + " |", "|---|" + "---|" * len(HOLDS)]
    bb = base[base["set"] == "B"]
    for q in QS:
        cells = []
        for h in HOLDS:
            r = bb[(bb["hold"] == h) & (bb["q"] == q)].iloc[0]
            cells.append(f"{100 * r['win']:.1f}%／{_pct(r['pos_excess'])}")
        lines.append(f"| {100 * q:g}% | " + " | ".join(cells) + " |")
    lines += ["", "## 成交金額下限（B 組、前 10%、無緩衝）", "", "| 下限 | " + " | ".join(f"持有 {h} 日" for h in HOLDS) + " | 平均可選檔數 |",
              "|---|" + "---|" * (len(HOLDS) + 1)]
    for f in FLOORS:
        cells = []
        for h in HOLDS:
            r = g[(g["set"] == "B") & (g["floor"] == f) & (g["mult"] == 1) & (g["q"] == 0.10) & (g["hold"] == h)].iloc[0]
            cells.append(f"{_pct(r['full_mean'], 3)}（{r['full_t']:+.1f}）")
        lines.append(f"| {f / 1e6:.0f} 百萬 | " + " | ".join(cells) + f" | {meta['universe'][str(f)]:.0f} |")
    if meta.get("check_vs_main"):
        ch = meta["check_vs_main"]
        lines += ["", f"核對：5 日 B 模型在主要實驗評估母體上的預測與主要實驗相同（{ch['rows']:,} 列，最大差 {ch['max_abs_diff']:.2g}）。"]
    lines += ["", "說明：這是看過主要實驗後的探索性研究；除 SPA 與前後半驗證外，表中數字都沒有校正多重比較，"
              "事後排名前面的組合會系統性高估。年化約＝每週平均 × 49（單利粗估）。"]
    return "\n".join(lines) + "\n"


def robust():
    """穩健度檢查（看過主要結果後加做）：不同區塊長度與亂數種子下的 SPA／Reality Check，並存下每週序列。"""
    grid, market, window, rows, series, _, _, _ = series_all()
    out = []
    for c in COSTS:
        D = np.column_stack(series[c])
        for block in (4, 6, 10):
            for seed in (1, 2, 3):
                r = spa(D, bootstrap_index(len(window), np.random.default_rng(seed), block=block))
                out.append({"cost": c, "block": block, "seed": seed, "spa_p": r["spa_p"], "rc_p": r["rc_p"]})
                print(out[-1], flush=True)
    names = [f"{r['set']}_{r['hold']}_{r['floor'] // 1_000_000}_{r['q']}_{r['mult']}" for r in rows]
    weekly = pd.concat([pd.DataFrame(np.column_stack(series[c]), columns=names).assign(cost=c, week=[market.dates[w] for w in window])
                        for c in COSTS], ignore_index=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(RESULTS / "cut_weekly.parquet", index=False)
    frame = pd.DataFrame(out)
    lines = ["# 切點研究：檢定的穩健度（看過主要結果後加做）", "",
             "同一批 702 種組合的每週超額報酬，改變平穩區塊自助法的平均區塊長度與亂數種子，各 2,000 次。", "",
             "| 成本 | 區塊（週） | SPA p（種子 1／2／3） | Reality Check p（種子 1／2／3） |", "|---|---|---|---|"]
    for (c, block), g in frame.groupby(["cost", "block"], sort=False):
        lines.append(f"| {'主要 0.585%' if c == 'full' else '手續費三成'} | {block} | "
                     + "／".join(f"{x:.3f}" for x in g["spa_p"]) + " | " + "／".join(f"{x:.3f}" for x in g["rc_p"]) + " |")
    (RESULTS / "cut_robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "cut_robustness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["model", "evaluate", "robust"])
    parser.add_argument("--set", choices=list(SETS), default="B")
    parser.add_argument("--hold", type=int, choices=list(HOLDS), default=5)
    args = parser.parse_args()
    if args.mode == "model":
        model(args.set, args.hold)
    elif args.mode == "robust":
        robust()
    else:
        evaluate()


if __name__ == "__main__":
    main()
