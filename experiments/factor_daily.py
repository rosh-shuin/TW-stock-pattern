"""每日進出場名單研究（探索性：看過切點研究後才做）。只在 factor-experiment 分支執行。
目標（使用者指定）：每個交易日收盤後，從全市場各自產生一份「進場名單」與一份「出場名單」；兩份名單都只用
當天收盤以前的資料，不參考手上持股，也不參考前一天的名單。以下設計全部在看到任何每日結果之前固定。

名單
- 模型：與切點研究相同的 LightGBM（參數固定、不調參），目標是「t+1 開盤到 t+1+H 開盤」報酬在評估母體內的
  百分位排名，H = 1、3、5、10、20 個交易日；從 2023-07-03 起每 20 個交易日只用目標已實現的歷史重訓，
  每個交易日都對基本母體每檔股票產生預測。因子組 A（價量）、B（加放空與法人）、C（再加月營收）。
- 可選母體：基本母體（同主要實驗），且近 20 日平均成交金額 ≥ 1,000 萬、3,000 萬或 1 億元。
- 進場名單：可選母體中預測最高的前 q_in（1%、2%、5%、10%）。
- 出場名單：不在可選母體前 q_out 的全部股票（當天不在可選母體者也算）；q_out 取 1%、2%、5%、10%、20%、30%、
  50%、70% 中 ≥ q_in 者。q_out = q_in 就是「一離開進場名單就出場」。兩份名單一定互斥。

照字面執行名單來評估
- t 日收盤後產生名單，t+1 開盤成交：買進進場名單中還沒持有的股票；賣出持股中在出場名單上的股票。
  t+1 開盤已比 t 日收盤高 9.5% 以上視為買不到（當天放棄）；t+1 沒成交或開盤已跌 9.5% 以上視為賣不掉
  （隔天依新名單再處理）。
- 持股等權、沒有檔數上限；每日報酬是持股的等權平均（每天重新等權的近似，不計等權調整本身的成本）。
- 持有期間遇資料斷點（減資等）或下市，該日報酬記 0；之後因不在可選母體而出場。
- 基準：同一成交金額下限的可選母體每日等權（開盤到開盤）。
- 成本：買進手續費 0.1425%；賣出手續費 0.1425% ＋ 證交稅 0.3%（來回 0.585%，主要）；手續費三成時來回約
  0.3855%（敏感度）。成本按當天買進、賣出部位占組合的比例計。
- 評估期：2023-07-03 起每個交易日，前 20 日為建倉期不計，到資料最後可算的一日。

組合：3 因子組 × 5 個 H × 3 個成交金額下限 × 26 組（q_in, q_out）＝ 1,170 種。

防挖掘（看結果前先定好）
- 主要：對全部組合「每日扣成本後超額報酬」做 Hansen（2005）SPA（一致版、t 值形式，每次重抽重算 Newey-West
  標準誤、落後 10 日；平穩區塊自助法、平均區塊 20 日、2,000 次）與 White（2000）Reality Check，α = 0.05。
  SPA 顯著而 Reality Check 不顯著時只算弱證據（理由同切點研究）。
  開跑後、看到結果前補做的模擬校準（n = 840 日、300 個彼此相關且有 AR(0.3) 自我相關、波動不同的組合，各 300 次）：
  真實超額全為 0 時，SPA 與 Reality Check 在 5% 門檻的誤判率都約 9%；只有最低波動的一個組合有中等優勢
  （不計自我相關的 t≈3）時，SPA 檢定力約 17%、Reality Check 約 6%。所以 p 接近 0.05 只算邊緣證據。
- 穩健度：平均區塊 10／20／40 日 × 亂數種子 1／2／3。
- 次要：只用前半期挑資訊比率最高的組合，看它在後半期的表現；前後半期各組合平均超額的等級相關。
- 只描述、不判定：每筆交易的持有日數、扣成本後報酬與勝率（賺錢比例、勝過大盤比例）、出場後 5／20 日的超額
  （負值＝出場避開了落後）、進場名單本身在 1／5／10／20 日後的超額（不管何時出場）、平均持股檔數、每日買賣檔數。
- 核對：H = 5、10、20 的每日預測，在切點研究的每週預測日必須與切點研究完全相同。

用法：
  python experiments/factor_daily.py model --set B --horizon 5
  python experiments/factor_daily.py evaluate
  python experiments/factor_daily.py robust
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

import factor_cut as fc  # noqa: E402
import factor_exp as fe  # noqa: E402
from twpv import store  # noqa: E402
from twpv.grid import Grid  # noqa: E402
from twpv.stats import normal_sf  # noqa: E402

PRED = ROOT / "daily_pred"
OLD_PRED = ROOT / "cut_pred_old"
RESULTS = ROOT / "experiments" / "results"
SETS = ("A", "B", "C")
HORIZONS = (1, 3, 5, 10, 20)
FLOORS = (10_000_000, 30_000_000, 100_000_000)
Q_IN = (0.01, 0.02, 0.05, 0.10)
Q_OUT = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70)
COMMISSION, TAX = 0.001425, 0.003
COSTS = {"full": (COMMISSION, COMMISSION + TAX), "discount": (0.3 * COMMISSION, 0.3 * COMMISSION + TAX)}
DAYS_PER_YEAR = 245
NW_LAG = 10
BOOT, BLOCK, SEED = 2000, 20, 2028
ALPHA = 0.05
WARM = 20
FWD = (1, 5, 10, 20)
AFTER = (5, 20)


def model(set_name, horizon):
    import lightgbm as lgb
    grid, rows = fe.build(("A", "B", "C") if set_name in ("B", "C") else ("A",), hold=horizon, keep_base=True)
    feats = fe.SETS[set_name]
    first = int(np.searchsorted(grid.dates, np.datetime64(fe.TEST_START, "D")))
    last = int(rows["t"].max())
    retrains = list(range(first, last + 1, fe.STEP * fe.RETRAIN_EVERY))
    exit_ = fe.ENTRY + horizon
    out, started = [], time.time()
    for k, g in enumerate(retrains):
        nxt = retrains[k + 1] if k + 1 < len(retrains) else last + 1
        train = rows[rows["elig"] & (rows["t"] <= g - exit_)]
        booster = lgb.train(fe.PARAMS, lgb.Dataset(train[feats].to_numpy(np.float32), train["y"].to_numpy(np.float32),
                                                   feature_name=feats, free_raw_data=True), fe.ROUNDS)
        test = rows[(rows["t"] >= g) & (rows["t"] < nxt)]
        out.append(pd.DataFrame({"t": test["t"].to_numpy(), "j": test["j"].to_numpy(),
                                 "pred": booster.predict(test[feats].to_numpy(np.float32), num_threads=4)}))
        print(f"{set_name}-{horizon}: retrain {k + 1}/{len(retrains)} at {grid.date_str(g)} on {len(train):,} rows, "
              f"{len(test):,} predictions, {time.time() - started:.0f}s", flush=True)
    PRED.mkdir(exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(PRED / f"{set_name}_{horizon}.parquet", index=False)


class Daily:
    """每個決策日 t：t+1 開盤到 t+2 開盤的報酬、t+1 開盤能否買進／賣出、t 日的近 20 日平均成交金額。"""

    def __init__(self, grid, days):
        P, op = grid.P.astype(np.float64), grid.op.astype(np.float64)
        v = np.nan_to_num(grid.vol.astype(np.float64), nan=0.0)
        adv = fe.roll(np.where(grid.traded, np.nan_to_num(grid.close) * v, 0.0), 20, "mean")
        days = np.asarray(sorted(days), dtype=np.int64)
        days = days[days + 2 <= grid.T - 1]
        a, b = days + 1, days + 2
        ok = grid.present[a] & grid.present[b] & (grid.seg[a] == grid.seg[b])
        self.ret = np.where(ok, np.expm1(op[b] - op[a]), np.nan)
        gap = op[a] - P[days]
        self.buy_ok = grid.traded[a] & (gap < fe.LIMIT_SKIP)
        self.sell_ok = grid.traded[a] & (gap > -fe.LIMIT_SKIP)
        self.adv = adv[days]
        self.days = days
        self.W = len(days)
        self.dates = [grid.date_str(t) for t in days]


def dense(pred, daily, S):
    out = np.full((daily.W, S), np.nan)
    pos = {int(t): w for w, t in enumerate(daily.days)}
    w = pred["t"].map(pos)
    ok = w.notna().to_numpy()
    out[w[ok].astype(int).to_numpy(), pred["j"].to_numpy()[ok]] = pred["pred"].to_numpy()[ok]
    return out


def rank_positions(pred, univ):
    """每天可選母體內的名次（0＝預測最高；不在母體為 −1）與母體檔數。"""
    W, S = pred.shape
    pos = np.full((W, S), -1, dtype=np.int32)
    for w in range(W):
        u = np.nonzero(univ[w])[0]
        if len(u):
            pos[w, u[np.argsort(-pred[w, u], kind="mergesort")]] = np.arange(len(u), dtype=np.int32)
    return pos, univ.sum(axis=1)


def lists(pos, n, q_in, q_out):
    """進場名單（前 q_in）與出場名單（不在前 q_out）；兩者都只由當天的名次決定。"""
    k_in = np.maximum(1, np.round(q_in * n)).astype(np.int64)
    k_out = np.maximum(k_in, np.round(q_out * n)).astype(np.int64)
    inside = pos >= 0
    return inside & (pos < k_in[:, None]), ~(inside & (pos < k_out[:, None]))


def simulate(entry, exit_, daily):
    """照名單執行：回傳每日組合報酬、買進與賣出占組合比例、持股數、買賣檔數、已結束交易與未結束部位。"""
    W, S = entry.shape
    held = np.zeros(S, dtype=bool)
    since = np.full(S, -1, dtype=np.int64)
    port, buy_frac, sell_frac = np.zeros(W), np.zeros(W), np.zeros(W)
    n_held, n_buy, n_sell = (np.zeros(W, dtype=np.int64) for _ in range(3))
    t_i, t_in, t_out = [], [], []
    for w in range(W):
        sells = np.nonzero(held & exit_[w] & daily.sell_ok[w])[0]
        buys = np.nonzero(entry[w] & ~held & daily.buy_ok[w])[0]
        before = int(held.sum())
        if len(sells):
            t_i.append(sells)
            t_in.append(since[sells].copy())
            t_out.append(np.full(len(sells), w, dtype=np.int64))
            held[sells] = False
            since[sells] = -1
        held[buys] = True
        since[buys] = w
        after = int(held.sum())
        n_held[w], n_buy[w], n_sell[w] = after, len(buys), len(sells)
        sell_frac[w] = len(sells) / before if before else 0.0
        buy_frac[w] = len(buys) / after if after else 0.0
        port[w] = np.nansum(daily.ret[w, held]) / after if after else 0.0
    cat = lambda parts: np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)  # noqa: E731
    still = np.nonzero(held)[0]
    return {"port": port, "buy_frac": buy_frac, "sell_frac": sell_frac, "n_held": n_held, "n_buy": n_buy,
            "n_sell": n_sell, "trades": (cat(t_i), cat(t_in), cat(t_out)), "open": (still, since[still])}


def newey_west(x, lags=NW_LAG):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    d = x - x.mean()
    lrv = d @ d / n + sum(2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n for k in range(1, lags + 1))
    lrv = max(lrv, 1e-30)
    t = x.mean() / math.sqrt(lrv / n)
    return {"mean": float(x.mean()), "t": float(t), "p": float(normal_sf(t)), "lrv": float(lrv)}


def nw_se(X, lags=NW_LAG):
    """每一欄平均數的 Newey-West 標準誤（X：日 × 組合）。"""
    n = X.shape[0]
    Xc = X - X.mean(axis=0)
    var = np.einsum("ij,ij->j", Xc, Xc) / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * np.einsum("ij,ij->j", Xc[k:], Xc[:-k]) / n
    return np.sqrt(np.maximum(var, 1e-30) / n)


def spa(D, idx, lags=NW_LAG):
    """Hansen (2005) SPA（一致版，每次重抽重算標準誤）與 White Reality Check。D：日 × 組合的超額報酬。"""
    n = D.shape[0]
    dbar = D.mean(axis=0)
    stat = dbar / nw_se(D, lags)
    t_obs = max(0.0, float(stat.max()))
    mu_c = np.where(stat <= -np.sqrt(2 * np.log(np.log(n))), dbar, 0.0)
    t_boot, v_boot = np.empty(len(idx)), np.empty(len(idx))
    for b, ix in enumerate(idx):
        X = D[ix]
        m = X.mean(axis=0)
        t_boot[b] = max(0.0, float(((m - dbar + mu_c) / nw_se(X, lags)).max()))
        v_boot[b] = float((m - dbar).max())
    return {"spa_p": float((t_boot > t_obs).mean()), "rc_p": float((v_boot > dbar.max()).mean()),
            "best": int(np.argmax(stat)), "best_mean": int(np.argmax(dbar)), "t_obs": t_obs}


def strategies():
    return [{"set": s, "horizon": h, "floor": f, "q_in": qi, "q_out": qo}
            for s in SETS for h in HORIZONS for f in FLOORS for qi in Q_IN for qo in Q_OUT if qo >= qi]


def forward_excess(C, Cb, k):
    """F[w, j]：t+1 開盤買進、持有 k 個交易日的報酬減基準（w = 0 … W−k）。"""
    return np.expm1(C[k:] - C[:-k]) - np.expm1(Cb[k:] - Cb[:-k])[:, None]


def entry_study(entry, daily, F, window):
    out = {}
    for k in FWD:
        ws = window[window + k <= daily.W]
        mask = entry[ws] & daily.buy_ok[ws]
        cnt = mask.sum(axis=1)
        vals = np.where(mask, F[k][ws], 0.0)
        day_mean = np.where(cnt > 0, vals.sum(axis=1) / np.maximum(cnt, 1), np.nan)
        day_hit = np.where(cnt > 0, (mask & (F[k][ws] > 0)).sum(axis=1) / np.maximum(cnt, 1), np.nan)
        ok = np.isfinite(day_mean)
        st = newey_west(day_mean[ok], lags=max(NW_LAG, k)) if ok.sum() > 2 else {"mean": math.nan, "t": math.nan}
        out[k] = {"mean": st["mean"], "t": st["t"], "hit": float(np.nanmean(day_hit)), "names": float(cnt.mean())}
    return out


def summarize(spec, sim, bench, C, Cb, window, daily):
    excess = sim["port"] - bench
    row = dict(spec, gross=float(excess[window].mean()), holdings=float(sim["n_held"][window].mean()),
               holdings_max=int(sim["n_held"][window].max()), buys=float(sim["n_buy"][window].mean()),
               sells=float(sim["n_sell"][window].mean()), buy_frac=float(sim["buy_frac"][window].mean()))
    xs = {}
    for c, (cb, cs) in COSTS.items():
        x = (excess - cb * sim["buy_frac"] - cs * sim["sell_frac"])[window]
        st = newey_west(x)
        row |= {f"{c}_mean": st["mean"], f"{c}_t": st["t"], f"{c}_p": st["p"],
                f"{c}_ir": float(x.mean() / x.std() * math.sqrt(DAYS_PER_YEAR)) if x.std() > 0 else math.nan,
                f"{c}_need": float(4 * st["lrv"] / st["mean"] ** 2) if st["mean"] > 0 else math.inf}
        xs[c] = x
    ti, ta, tb = sim["trades"]
    keep = ta >= WARM
    ti, ta, tb = ti[keep], ta[keep], tb[keep]
    row["trades"] = int(len(ti))
    if len(ti):
        gross = np.expm1(C[tb, ti] - C[ta, ti])
        base = np.expm1(Cb[tb] - Cb[ta])
        row["hold_days"] = float(np.mean(tb - ta))
        row["hold_median"] = float(np.median(tb - ta))
        for c, (cb, cs) in COSTS.items():
            net = (1 + gross) * (1 - cs) / (1 + cb) - 1
            row |= {f"{c}_trade_net": float(net.mean()), f"{c}_trade_ex": float((net - base).mean()),
                    f"{c}_win_abs": float((net > 0).mean()), f"{c}_win_mkt": float((net - base > 0).mean())}
        for k in AFTER:
            m = tb + k <= daily.W
            row[f"after_{k}"] = float((np.expm1(C[tb[m] + k, ti[m]] - C[tb[m], ti[m]])
                                       - np.expm1(Cb[tb[m] + k] - Cb[tb[m]])).mean()) if m.any() else math.nan
    return row, xs


def series_all(with_entry=True):
    """全部組合的每日超額報酬序列與摘要（evaluate 與 robust 共用）。"""
    started = time.time()
    grid = Grid(store.load_panel(), store.load_disposals())
    preds = {(s, h): pd.read_parquet(PRED / f"{s}_{h}.parquet") for s in SETS for h in HORIZONS}
    days = sorted(set.intersection(*(set(p["t"].unique().tolist()) for p in preds.values())))
    daily = Daily(grid, days)
    P = {k: dense(v, daily, grid.S) for k, v in preds.items()}
    have = np.isfinite(P[(SETS[0], HORIZONS[0])])
    same_rows = bool(all((np.isfinite(x) == have).all() for x in P.values()))
    univ = {f: have & (daily.adv >= f) for f in FLOORS}
    bench = {}
    for f in FLOORS:
        r = np.where(univ[f], daily.ret, np.nan)
        cnt = np.isfinite(r).sum(axis=1)
        bench[f] = np.where(cnt > 0, np.nansum(r, axis=1) / np.maximum(cnt, 1), 0.0)
    C = np.vstack([np.zeros((1, grid.S)), np.cumsum(np.log1p(np.nan_to_num(daily.ret, nan=0.0)), axis=0)])
    Cb = {f: np.concatenate([[0.0], np.cumsum(np.log1p(bench[f]))]) for f in FLOORS}
    window = np.arange(WARM, daily.W)
    rows, series, entry_rows = [], {c: [] for c in COSTS}, []
    cache, F = None, {}
    for spec in strategies():
        key = (spec["set"], spec["horizon"], spec["floor"])
        if cache is None or cache[0] != key:
            cache = (key, *rank_positions(P[key[:2]], univ[key[2]]))
        _, pos, n = cache
        entry, exit_ = lists(pos, n, spec["q_in"], spec["q_out"])
        if with_entry and spec["q_out"] == spec["q_in"]:
            if key[2] not in F:
                F[key[2]] = {k: forward_excess(C, Cb[key[2]], k) for k in FWD}
            for k, st in entry_study(entry, daily, F[key[2]], window).items():
                entry_rows.append({"set": key[0], "horizon": key[1], "floor": key[2], "q_in": spec["q_in"], "k": k} | st)
        row, xs = summarize(spec, simulate(entry, exit_, daily), bench[key[2]], C, Cb[key[2]], window, daily)
        rows.append(row)
        for c in COSTS:
            series[c].append(xs[c])
    print(f"simulated {len(rows)} strategies over {len(window)} days, {time.time() - started:.0f}s", flush=True)
    return {"grid": grid, "daily": daily, "window": window, "rows": rows, "series": series, "preds": preds,
            "univ": univ, "bench": bench, "entry": entry_rows, "same_rows": same_rows}


def check_vs_cut(preds):
    out = {}
    for (s, h), p in preds.items():
        f = OLD_PRED / f"{s}_{h}.parquet"
        if f.exists():
            old = pd.read_parquet(f).merge(p, on=["t", "j"], how="left", suffixes=("_old", "_new"))
            out[f"{s}_{h}"] = {"rows": int(len(old)), "missing": int(old["pred_new"].isna().sum()),
                               "max_abs_diff": float((old["pred_old"] - old["pred_new"]).abs().max())}
    return out


def split_half(D, dates, window):
    half = len(window) // 2
    first, second = D[:half], D[half:]
    sd = first.std(axis=0)
    ir_first = first.mean(axis=0) / np.where(sd > 0, sd, np.inf)
    best = int(np.argmax(ir_first))
    top10 = np.argsort(-ir_first)[:10]
    return {"best": best, "best_first_mean": float(first[:, best].mean()), "best_second": newey_west(second[:, best]),
            "top10_second_mean": float(second[:, top10].mean()),
            "spearman": float(pd.Series(first.mean(axis=0)).rank().corr(pd.Series(second.mean(axis=0)).rank())),
            "first_dates": [dates[window[0]], dates[window[half - 1]]],
            "second_dates": [dates[window[half]], dates[window[-1]]]}


def evaluate():
    res = series_all()
    daily, window, rows = res["daily"], res["window"], res["rows"]
    grid_df = pd.DataFrame(rows)
    idx = fc.bootstrap_index(len(window), np.random.default_rng(SEED), boot=BOOT, block=BLOCK)
    tests, split = {}, {}
    for c in COSTS:
        D = np.column_stack(res["series"][c])
        tests[c] = spa(D, idx)
        split[c] = split_half(D, daily.dates, window)
        print(c, tests[c], flush=True)
    meta = {"days": len(window), "first_day": daily.dates[window[0]], "last_day": daily.dates[window[-1]],
            "strategies": len(grid_df), "costs": COSTS, "boot": BOOT, "block": BLOCK, "nw_lag": NW_LAG,
            "bench_mean": {str(f): float(res["bench"][f][window].mean()) for f in FLOORS},
            "universe": {str(f): float(res["univ"][f][window].sum(axis=1).mean()) for f in FLOORS},
            "same_rows_all_models": res["same_rows"], "check_vs_cut": check_vs_cut(res["preds"])}
    entry = pd.DataFrame(res["entry"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(RESULTS / "daily_grid.csv", index=False)
    entry.to_csv(RESULTS / "daily_entry.csv", index=False)
    (RESULTS / "daily_results.json").write_text(json.dumps(
        {"meta": meta, "tests": tests, "split": split, "best_specs": {c: rows[tests[c]["best"]] for c in COSTS},
         "split_specs": {c: rows[split[c]["best"]] for c in COSTS}}, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8")
    text = render(meta, tests, split, grid_df, entry)
    (RESULTS / "daily_report.md").write_text(text, encoding="utf-8")
    print(text)


def _pct(x, digits=2):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def _yr(x):
    return _pct(x * DAYS_PER_YEAR, 1) if x is not None and np.isfinite(x) else "—"


def _exit_name(r):
    return "一離開進場名單就出場" if r["q_out"] == r["q_in"] else f"跌出前{100 * r['q_out']:g}%才出場"


def _name(r):
    return (f"{r['set']}／{r['horizon']}日模型／進前{100 * r['q_in']:g}%／{_exit_name(r)}／"
            f"成交金額≥{r['floor'] / 1e6:.0f}百萬")


def render(meta, tests, split, g, entry):
    lines = ["# 每日進出場名單研究（探索性）", "",
             f"評估 {meta['first_day']}～{meta['last_day']}，共 {meta['days']} 個交易日；{meta['strategies']} 種組合。"
             "每天收盤後產生進場名單（預測前 q_in）與出場名單（不在預測前 q_out），隔天開盤照名單買賣；"
             "兩份名單只看當天資料，不看持股與前一天的名單。數字是「每日扣成本後、相對同門檻全部股票等權的超額報酬」，"
             f"年化＝每日平均 × {DAYS_PER_YEAR}（單利粗估）。成本：買進 0.1425%、賣出 0.4425%（來回 0.585%）；"
             f"手續費三成情境來回 {100 * (sum(COSTS['discount'])):.4f}%。", "", "## 防挖掘檢定", ""]
    for c, label in (("full", "主要成本"), ("discount", "手續費三成")):
        t, sp = tests[c], split[c]
        best, sb = g.iloc[t["best"]], g.iloc[sp["best"]]
        if t["spa_p"] < ALPHA and t["rc_p"] < ALPHA:
            word = "有證據"
        elif t["spa_p"] < ALPHA:
            word = "只有弱證據（Reality Check 不顯著）"
        else:
            word = "沒有證據"
        lines += [f"- {label}：SPA p={t['spa_p']:.3f}、Reality Check p={t['rc_p']:.3f}，{word}顯示最好的組合勝過大盤不是運氣。"
                  f"事後 t 值最高：{_name(best)}，年化 {_yr(best[f'{c}_mean'])}（t={best[f'{c}_t']:+.2f}）。",
                  f"  前半期（{sp['first_dates'][0]}～{sp['first_dates'][1]}）挑出 {_name(sb)}：前半年化 "
                  f"{_yr(sp['best_first_mean'])}，後半（{sp['second_dates'][0]}～{sp['second_dates'][1]}）年化 "
                  f"{_yr(sp['best_second']['mean'])}（t={sp['best_second']['t']:+.2f}）；前半前 10 名在後半平均年化 "
                  f"{_yr(sp['top10_second_mean'])}；前後半各組合排名相關 {sp['spearman']:+.2f}。"]
    lines += ["", "## 事後排名前 10（主要成本，會高估）", "",
              "| 組合 | 年化超額 | t | 平均持股 | 每日買進 | 平均持有日 | 賺錢比例 | 勝過大盤比例 | 每筆超額 | 出場後 20 日超額 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in g.sort_values("full_mean", ascending=False).head(10).iterrows():
        lines.append(f"| {_name(r)} | {_yr(r['full_mean'])} | {r['full_t']:+.2f} | {r['holdings']:.0f} | {r['buys']:.1f} | "
                     f"{r.get('hold_days', math.nan):.1f} | {100 * r.get('full_win_abs', math.nan):.1f}% | "
                     f"{100 * r.get('full_win_mkt', math.nan):.1f}% | {_pct(r.get('full_trade_ex', math.nan))} | "
                     f"{_pct(r.get('after_20', math.nan))} |")
    lines += ["", "## 出場門檻：各組合平均（主要成本，年化超額）", "",
              "| 進場 | " + " | ".join(f"出場前{100 * q:g}%" for q in Q_OUT) + " |", "|---|" + "---|" * len(Q_OUT)]
    for qi in Q_IN:
        cells = []
        for qo in Q_OUT:
            x = g[(g["q_in"] == qi) & (g["q_out"] == qo)]["full_mean"]
            cells.append(_yr(x.mean()) if len(x) else "—")
        lines.append(f"| 前{100 * qi:g}% | " + " | ".join(cells) + " |")
    lines += ["", "（出場前 q＝進場前 q 的那一格就是「一離開進場名單就出場」。）"]
    lines += ["", "## 因子組 × 模型天期：各組合平均（主要成本，年化超額）", "",
              "| 組別 | " + " | ".join(f"{h} 日模型" for h in HORIZONS) + " |", "|---|" + "---|" * len(HORIZONS)]
    for s in SETS:
        lines.append(f"| {s} | " + " | ".join(_yr(g[(g['set'] == s) & (g['horizon'] == h)]['full_mean'].mean())
                                            for h in HORIZONS) + " |")
    lines += ["", "## 成交金額下限：各組合平均（主要成本，年化超額）", "",
              "| 下限 | 年化超額 | 基準年化 | 平均可選檔數 |", "|---|---|---|---|"]
    for f in FLOORS:
        lines.append(f"| {f / 1e6:.0f} 百萬 | {_yr(g[g['floor'] == f]['full_mean'].mean())} | "
                     f"{_yr(meta['bench_mean'][str(f)])} | {meta['universe'][str(f)]:.0f} |")
    b = g[(g["set"] == "B") & (g["floor"] == FLOORS[0]) & (g["horizon"] == 5)]
    lines += ["", "## B 組、5 日模型、成交金額≥10百萬：每個進出場門檻", "",
              "| 進場／出場 | 年化超額（t） | 手續費三成 | 平均持股 | 每日買／賣 | 平均持有日 | 賺錢比例 | 勝過大盤比例 | 每筆超額 | 出場後 5／20 日超額 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in b.iterrows():
        lines.append(f"| 前{100 * r['q_in']:g}%／{_exit_name(r)} | {_yr(r['full_mean'])}（{r['full_t']:+.1f}） | "
                     f"{_yr(r['discount_mean'])} | {r['holdings']:.0f} | {r['buys']:.1f}／{r['sells']:.1f} | "
                     f"{r.get('hold_days', math.nan):.1f} | {100 * r.get('full_win_abs', math.nan):.1f}% | "
                     f"{100 * r.get('full_win_mkt', math.nan):.1f}% | {_pct(r.get('full_trade_ex', math.nan))} | "
                     f"{_pct(r.get('after_5', math.nan))}／{_pct(r.get('after_20', math.nan))} |")
    if len(entry):
        e = entry[(entry["set"] == "B") & (entry["floor"] == FLOORS[0])]
        lines += ["", "## 進場名單本身（B 組、成交金額≥10百萬；不管何時出場，買進後持有 k 日的超額，未扣成本；括號為勝過大盤比例）", "",
                  "| 模型／進場 | " + " | ".join(f"{k} 日後" for k in FWD) + " | 每日名單檔數 |", "|---|" + "---|" * (len(FWD) + 1)]
        for h in HORIZONS:
            for qi in Q_IN:
                x = e[(e["horizon"] == h) & (e["q_in"] == qi)].set_index("k")
                if not len(x):
                    continue
                lines.append(f"| {h} 日／前{100 * qi:g}% | " + " | ".join(
                    f"{_pct(x.loc[k, 'mean'])}（{100 * x.loc[k, 'hit']:.0f}%）" for k in FWD) + f" | {x.loc[FWD[0], 'names']:.1f} |")
    ch = meta.get("check_vs_cut") or {}
    if ch:
        worst = max(v["max_abs_diff"] for v in ch.values())
        missing = sum(v["missing"] for v in ch.values())
        rows_ = sum(v["rows"] for v in ch.values())
        lines += ["", f"核對：{len(ch)} 個模型（5／10／20 日）在切點研究每週預測日的預測，與切點研究相同"
                      f"（{rows_:,} 列，找不到 {missing} 列，最大差 {worst:.2g}）。"]
    lines += ["", "說明：這是看過切點研究後的探索性研究；除 SPA、Reality Check 與前後半驗證外，表中數字都沒有校正多重比較，"
              "事後排名前面的組合會系統性高估。每日報酬是持股每天重新等權的近似，未計等權調整本身的成本；"
              "假設都能以開盤價成交、沒有滑價。"]
    return "\n".join(lines) + "\n"


def robust():
    """穩健度：不同區塊長度與亂數種子下的 SPA／Reality Check，並存下每日序列。"""
    res = series_all(with_entry=False)
    daily, window, rows = res["daily"], res["window"], res["rows"]
    out = []
    for c in COSTS:
        D = np.column_stack(res["series"][c])
        for block in (10, 20, 40):
            for seed in (1, 2, 3):
                r = spa(D, fc.bootstrap_index(len(window), np.random.default_rng(seed), boot=BOOT, block=block))
                out.append({"cost": c, "block": block, "seed": seed, "spa_p": r["spa_p"], "rc_p": r["rc_p"]})
                print(out[-1], flush=True)
    names = [f"{r['set']}_{r['horizon']}_{r['floor'] // 1_000_000}_{r['q_in']}_{r['q_out']}" for r in rows]
    frames = [pd.DataFrame(np.column_stack(res["series"][c]).astype(np.float32), columns=names)
              .assign(cost=c, day=[daily.dates[w] for w in window]) for c in COSTS]
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(RESULTS / "daily_series.parquet", index=False)
    frame = pd.DataFrame(out)
    lines = ["# 每日名單研究：檢定的穩健度", "",
             f"同一批 {len(rows)} 種組合的每日超額報酬，改變平穩區塊自助法的平均區塊長度與亂數種子，各 {BOOT:,} 次。", "",
             "| 成本 | 區塊（日） | SPA p（種子 1／2／3） | Reality Check p（種子 1／2／3） |", "|---|---|---|---|"]
    for (c, block), grp in frame.groupby(["cost", "block"], sort=False):
        lines.append(f"| {'主要 0.585%' if c == 'full' else '手續費三成'} | {block} | "
                     + "／".join(f"{x:.3f}" for x in grp["spa_p"]) + " | " + "／".join(f"{x:.3f}" for x in grp["rc_p"]) + " |")
    (RESULTS / "daily_robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "daily_robustness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["model", "evaluate", "robust"])
    parser.add_argument("--set", choices=list(SETS), default="B")
    parser.add_argument("--horizon", type=int, choices=list(HORIZONS), default=5)
    args = parser.parse_args()
    if args.mode == "model":
        model(args.set, args.horizon)
    elif args.mode == "robust":
        robust()
    else:
        evaluate()


if __name__ == "__main__":
    main()
