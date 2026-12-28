"""因子對照實驗：只用價量（A）、加放空與法人（B）、再加月營收（C），看能不能選出扣成本後勝過大盤的股票。
只在 factor-experiment 分支執行。以下全部在看到任何結果之前固定。

資料
- 價量：主專案的上市＋上櫃普通股日資料（2021-12-01 起，固定一份快照）。
- 籌碼：證交所與櫃買中心每日公布的三大法人買賣超、融資融券餘額、借券賣出（factor_data.py 補抓）。
- 月營收：公開資訊觀測站每月營業收入彙總；保守假設 M 月營收在 M+1 月 10 日當天或之後的第 2 個交易日才可用
  （法定期限是 10 日，遇假日順延，所以這一天收盤後一定已公布）。

每個交易日 t 收盤後
- 基本母體（只用 t 以前的資訊）：t 日有成交、t−60 日已在市且 t−60～t 之間沒有資料斷點、近 20 日平均成交金額 ≥ 1,000 萬元。
- 評估母體：基本母體中 t+1 與 t+6 日也有成交、t−60～t+6 沒有斷點者。
- 目標：t+1 開盤買、t+6 開盤賣的 5 日報酬（還原價），在評估母體內換算成百分位排名（也就是相對全市場的超額報酬排名）。
- 特徵（全部只用 t 日收盤以前、或當晚已公布的資料；個股特徵在基本母體內每日轉成百分位排名）：
  A 價量：1/5/20/60 日報酬、隔夜跳空、日內漲跌、20/60 日波動、20 日平均高低幅、量比（當日/前 20 日、5 日/60 日）、
    20 日平均成交金額、60 日區間位置、與 20 日均線距離、20 日內漲停與跌停次數、當日漲停、處置股；
    另加市場狀態（不排名）：全體 5/20 日平均報酬、5 日報酬離散度、上漲家數比例。
  B = A ＋ 外資（不含外資自營商）與投信 1/5/20 日買賣超、自營商 5 日買賣超、融資餘額 5/20 日變化與水位、
    融券餘額 5 日變化與水位、券資比、借券賣出 1/5 日量、借券賣出餘額 5 日變化與水位（全部除以 20 日均量）。
  C = B ＋ 最新可用月營收的年增率、月增率、累計年增率、近 3 個月年增率平均、年增率加速度，與距公布的交易日數（不排名）。
- 模型：LightGBM 迴歸（參數固定，不調參）；從 2023-07-03 起每 5 個交易日評估一次，每 20 個交易日用
  「目標已完全實現」的全部歷史日資料重新訓練（訓練樣本的 t 必須 ≤ 重訓日 − 6，避免用到未來）。
- 選股：評估母體內預測最高的 10%（等權），持有 5 個交易日；若 t+1 開盤已比 t 日收盤高 9.5% 以上（接近漲停買不到），
  該檔當作沒買到、報酬 0。成本：每次來回 0.585%（手續費 0.1425%×2＋證交稅 0.3%），按每期實際換股比例計
  （上一期已持有、這期續抱的股票不重複收費；第一期全額）；另列「假設每期全部換股」的結果供參考。

主要檢定（5 項，一起做 BH，FDR 10%；每期 5 日不重疊，標準誤用 Newey-West、落後 2 期）
- P1-A、P1-B、P1-C：前 10% 的 5 日報酬 − 評估母體平均 − 0.585% 的平均值 > 0（扣成本後勝過大盤）。
- P2-BA：B 的前 10% 報酬 − A 的前 10% 報酬 > 0（加放空與法人有幫助）。
- P2-CB：C 的前 10% 報酬 − B 的前 10% 報酬 > 0（再加月營收有幫助）。
陰性對照（不列入檢定）：A 的特徵配上每天打亂的目標（N），前 10% 超額報酬應接近 0。
其他只描述不判定：扣成本前超額、每日排序相關、前 10% 勝過大盤的比例、前後 10% 價差、逐年與多空行情分段、因子重要性。

用法：
  python experiments/factor_exp.py model --set A        # A/B/C/N，各自輸出預測
  python experiments/factor_exp.py evaluate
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
from twpv.stats import benjamini_hochberg, normal_sf  # noqa: E402

DATA = ROOT / "factor_data"
PRED = ROOT / "factor_pred"
RESULTS = ROOT / "experiments" / "results"
COST = 0.00585
ENTRY, HOLD = 1, 5
EXIT = ENTRY + HOLD
LOOK = 60
ADV_MIN = 10_000_000
TEST_START = "2023-07-03"
STEP, RETRAIN_EVERY = 5, 4
TOP = 0.10
LIMIT_SKIP = math.log(1.095)
NW_LAG = 2
FDR_Q = 0.10
SEED = 2026
ROUNDS = 400
PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 1000,
          "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 1.0, "seed": SEED,
          "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1}

PV = ["r1", "r5", "r20", "r60", "gap", "intra", "vol20", "vol60", "rng20", "volr1", "volr5", "adv", "pos60", "ma20",
      "up20", "dn20", "lock_up", "disp"]
MARKET = ["mkt5", "mkt20", "disp5", "breadth"]
CHIPS = ["f1", "f5", "f20", "it1", "it5", "it20", "dl5", "m_chg5", "m_chg20", "m_lvl", "s_chg5", "s_lvl", "sm_ratio",
         "sbl1", "sbl5", "sbl_chg5", "sbl_lvl"]
REV = ["yoy", "mom", "cum_yoy", "yoy3", "yoy_acc", "fresh"]
SETS = {"A": PV + MARKET, "B": PV + MARKET + CHIPS, "C": PV + MARKET + CHIPS + REV, "N": PV + MARKET}
RANKED = PV + CHIPS + [k for k in REV if k != "fresh"]


def lag(a, k):
    out = np.full_like(a, np.nan, dtype=np.float64)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


def roll(a, window, how, min_periods=None):
    frame = pd.DataFrame(a).rolling(window, min_periods=min_periods or window)
    return getattr(frame, how)().to_numpy(dtype=np.float64)


def _wide(frame, column, grid):
    out = np.full((grid.T, grid.S), np.nan)
    if frame is None or frame.empty:
        return out
    t = np.searchsorted(grid.dates, pd.to_datetime(frame["date"]).to_numpy().astype("datetime64[D]"))
    s = np.searchsorted(grid.codes, frame["code"].astype(str).to_numpy())
    ok = (t < grid.T) & (s < grid.S)
    ok[ok] &= (grid.dates[t[ok]] == pd.to_datetime(frame["date"]).to_numpy().astype("datetime64[D]")[ok])
    ok[ok] &= (grid.codes[s[ok]] == frame["code"].astype(str).to_numpy()[ok])
    out[t[ok], s[ok]] = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)[ok]
    return out


def _load(source):
    f = DATA / source / "data.parquet"
    return pd.read_parquet(f) if f.exists() else None


def market_codes(panel, grid):
    mk = np.zeros((grid.T, grid.S), dtype=np.int8)
    t = np.searchsorted(grid.dates, pd.to_datetime(panel["date"]).to_numpy().astype("datetime64[D]"))
    s = np.searchsorted(grid.codes, panel["code"].astype(str).to_numpy())
    mk[t, s] = np.where(panel["market"].astype(str).to_numpy() == "TSE", 1, 2)
    return mk


def chips_arrays(grid, mk):
    out = {}
    for kind, cols in (("insti", ("f_net", "it_net", "dl_net")), ("margin", ("m_bal", "s_bal")),
                       ("sbl", ("sbl_sell", "sbl_bal"))):
        frames = {m: _load(f"{m}_{kind}") for m in ("twse", "tpex")}
        have = {m: np.zeros(grid.T, dtype=bool) for m in frames}
        for m, frame in frames.items():
            if frame is not None and not frame.empty:
                idx = np.searchsorted(grid.dates, pd.to_datetime(frame["date"].unique()).to_numpy().astype("datetime64[D]"))
                have[m][idx[idx < grid.T]] = True
        both = pd.concat([f for f in frames.values() if f is not None], ignore_index=True) if any(
            f is not None for f in frames.values()) else None
        for col in cols:
            a = _wide(both, col, grid)
            if kind == "insti":
                for m, code in (("twse", 1), ("tpex", 2)):
                    fill = grid.present & (mk == code) & have[m][:, None] & np.isnan(a)
                    a[fill] = 0.0
            out[col] = a
    return out


def availability(grid, ym):
    """M 月營收：M+1 月 10 日當天或之後的第 2 個交易日起可用。"""
    y, m = int(ym[:4]), int(ym[5:7])
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
    first = np.searchsorted(grid.dates, np.datetime64(f"{y2:04d}-{m2:02d}-10", "D"))
    return first + 1


def revenue_arrays(grid):
    names = ["yoy", "mom", "cum_yoy", "yoy3", "yoy_acc", "avail"]
    out = {k: np.full((grid.T, grid.S), np.nan) for k in names}
    frame = _load("revenue")
    if frame is None or frame.empty:
        return {k: v for k, v in out.items() if k != "avail"} | {"fresh": out["avail"]}
    frame = frame.sort_values(["code", "ym"]).copy()
    frame["yoy3"] = frame.groupby("code")["yoy"].transform(lambda s: s.rolling(3, min_periods=3).mean())
    prev3 = frame.groupby("code")["yoy"].transform(lambda s: s.shift(1).rolling(3, min_periods=3).mean())
    frame["yoy_acc"] = frame["yoy"] - prev3
    frame["t"] = [availability(grid, ym) for ym in frame["ym"]]
    frame["s"] = np.searchsorted(grid.codes, frame["code"].astype(str).to_numpy())
    ok = (frame["t"] < grid.T) & (frame["s"] < grid.S)
    frame = frame[ok]
    frame = frame[grid.codes[frame["s"].to_numpy()] == frame["code"].astype(str).to_numpy()]
    frame = frame.drop_duplicates(["t", "s"], keep="last")
    t, s = frame["t"].to_numpy(), frame["s"].to_numpy()
    for k in ("yoy", "mom", "cum_yoy", "yoy3", "yoy_acc"):
        out[k][t, s] = frame[k].to_numpy(dtype=np.float64)
    out["avail"][t, s] = t
    for k in names:
        out[k] = pd.DataFrame(out[k]).ffill().to_numpy()
    fresh = np.arange(grid.T)[:, None] - out.pop("avail")
    return out | {"fresh": fresh}


def build(sets=("A", "B", "C"), hold=HOLD, keep_base=False):
    """回傳長表：基本母體的每一列（t, j），含特徵、目標與評估母體旗標。

    hold：持有交易日數（t+1 開盤買、t+1+hold 開盤賣）；keep_base：保留基本母體全部列（評估母體以外的列目標為空）。
    """
    exit_ = ENTRY + hold
    started = time.time()
    panel = store.load_panel()
    grid = Grid(panel, store.load_disposals())
    T = grid.T
    P = grid.P.astype(np.float64)
    op, hi, lo = (a.astype(np.float64) for a in (grid.op, grid.hi, grid.lo))
    r = grid.r.astype(np.float64)
    v = np.nan_to_num(grid.vol.astype(np.float64), nan=0.0)
    value = np.where(grid.traded, np.nan_to_num(grid.close) * v, 0.0)
    adv_val = roll(value, 20, "mean")
    f = {"r1": P - lag(P, 1), "r5": P - lag(P, 5), "r20": P - lag(P, 20), "r60": P - lag(P, LOOK),
         "gap": op - lag(P, 1), "intra": P - op, "vol20": roll(r, 20, "std", 15), "vol60": roll(r, 60, "std", 45),
         "rng20": roll(hi - lo, 20, "mean", 15), "volr1": np.log1p(v) - np.log1p(lag(roll(v, 20, "mean"), 1)),
         "volr5": np.log1p(roll(v, 5, "mean")) - np.log1p(roll(v, 60, "mean")), "adv": np.log1p(adv_val)}
    lo60, hi60 = roll(P, 60, "min"), roll(P, 60, "max")
    with np.errstate(invalid="ignore", divide="ignore"):
        f["pos60"] = np.where(hi60 > lo60, (P - lo60) / (hi60 - lo60), np.nan)
    f["ma20"] = P - roll(P, 20, "mean")
    f["up20"] = roll(grid.lock_up.astype(float), 20, "sum")
    f["dn20"] = roll(grid.lock_dn.astype(float), 20, "sum")
    f["lock_up"] = grid.lock_up.astype(float)
    f["disp"] = grid.disp.astype(float)
    if "B" in sets or "C" in sets:
        mk = market_codes(panel, grid)
        c = chips_arrays(grid, mk)
        advs = roll(v, 20, "mean") + 1.0
        for name, src in (("f", "f_net"), ("it", "it_net")):
            f[f"{name}1"] = c[src] / advs
            f[f"{name}5"] = roll(c[src], 5, "sum") / advs
            f[f"{name}20"] = roll(c[src], 20, "sum") / advs
        f["dl5"] = roll(c["dl_net"], 5, "sum") / advs
        f["m_chg5"] = (c["m_bal"] - lag(c["m_bal"], 5)) / advs
        f["m_chg20"] = (c["m_bal"] - lag(c["m_bal"], 20)) / advs
        f["m_lvl"] = c["m_bal"] / advs
        f["s_chg5"] = (c["s_bal"] - lag(c["s_bal"], 5)) / advs
        f["s_lvl"] = c["s_bal"] / advs
        f["sm_ratio"] = c["s_bal"] / (c["m_bal"] + 1000.0)
        f["sbl1"] = c["sbl_sell"] / advs
        f["sbl5"] = roll(c["sbl_sell"], 5, "sum") / advs
        f["sbl_chg5"] = (c["sbl_bal"] - lag(c["sbl_bal"], 5)) / advs
        f["sbl_lvl"] = c["sbl_bal"] / advs
    if "C" in sets:
        f |= revenue_arrays(grid)
    idx = np.arange(T)[:, None]
    seg_back = np.vstack([np.full((LOOK, grid.S), -1), grid.seg[:-LOOK]])
    pres_back = np.vstack([np.zeros((LOOK, grid.S), dtype=bool), grid.present[:-LOOK]])
    base = grid.traded & pres_back & (seg_back == grid.seg) & (adv_val >= ADV_MIN) & (idx >= LOOK)
    fwd = lambda a, k, fill: np.vstack([a[k:], np.full((k, grid.S), fill, dtype=a.dtype)])  # noqa: E731
    elig = (base & fwd(grid.traded, ENTRY, False) & fwd(grid.traded, exit_, False)
            & (fwd(grid.seg, exit_, -2) == seg_back) & (idx + exit_ <= T - 1))
    R = fwd(op, exit_, np.nan) - fwd(op, ENTRY, np.nan)
    gap1 = fwd(op, ENTRY, np.nan) - P
    t_i, s_i = np.nonzero(base)
    rows = pd.DataFrame({"t": t_i.astype(np.int32), "j": s_i.astype(np.int32), "elig": elig[t_i, s_i],
                         "R": R[t_i, s_i], "tradable": gap1[t_i, s_i] < LIMIT_SKIP})
    for k in f:
        rows[k] = f[k][t_i, s_i].astype(np.float32)
    for k in [k for k in RANKED if k in rows]:
        rows[k] = rows.groupby("t")[k].rank(pct=True).astype(np.float32)
    g = pd.DataFrame({"t": t_i, "r5": f["r5"][t_i, s_i], "r20": f["r20"][t_i, s_i], "up": f["r1"][t_i, s_i] > 0})
    day = g.groupby("t").agg(mkt5=("r5", "mean"), mkt20=("r20", "mean"), disp5=("r5", "std"), breadth=("up", "mean"))
    rows = rows.join(day, on="t")
    if keep_base:
        y = rows.loc[rows["elig"]].groupby("t")["R"].rank(pct=True)
        rows["y"] = np.float32(np.nan)
        rows.loc[y.index, "y"] = y.astype(np.float32)
        print(f"built {len(rows):,} base rows ({int(rows['elig'].sum()):,} with a {hold}-day target), "
              f"{time.time() - started:.0f}s", flush=True)
        return grid, rows
    rows = rows[rows["elig"]].reset_index(drop=True)
    rows["y"] = rows.groupby("t")["R"].rank(pct=True).astype(np.float32)
    rng = np.random.default_rng(SEED)
    rows["y_null"] = rows.groupby("t")["y"].transform(lambda s: rng.permutation(s.to_numpy())).astype(np.float32)
    print(f"built {len(rows):,} eligible rows over {rows['t'].nunique()} days, {rows['j'].nunique()} stocks, "
          f"{time.time() - started:.0f}s", flush=True)
    return grid, rows


def schedule(grid, rows):
    first = int(np.searchsorted(grid.dates, np.datetime64(TEST_START, "D")))
    last = int(rows["t"].max())
    tests = list(range(first, last + 1, STEP))
    return tests, tests[::RETRAIN_EVERY]


def model(set_name):
    import lightgbm as lgb
    grid, rows = build(("A", "B", "C") if set_name in ("B", "C") else ("A",))
    feats, target = SETS[set_name], "y_null" if set_name == "N" else "y"
    tests, retrains = schedule(grid, rows)
    out, gains = [], []
    started = time.time()
    for k, g in enumerate(retrains):
        block = [t for t in tests if g <= t < (retrains[k + 1] if k + 1 < len(retrains) else 10 ** 9)]
        train = rows[rows["t"] <= g - EXIT]
        booster = lgb.train(PARAMS, lgb.Dataset(train[feats].to_numpy(np.float32), train[target].to_numpy(np.float32),
                                                feature_name=feats, free_raw_data=True), ROUNDS)
        test = rows[rows["t"].isin(block)]
        out.append(pd.DataFrame({"t": test["t"].to_numpy(), "j": test["j"].to_numpy(),
                                 "pred": booster.predict(test[feats].to_numpy(np.float32), num_threads=4)}))
        gain = booster.feature_importance("gain")
        gains.append(gain / max(gain.sum(), 1e-12))
        print(f"{set_name}: retrain {k + 1}/{len(retrains)} at {grid.date_str(g)} on {len(train):,} rows, "
              f"{len(test):,} predictions, {time.time() - started:.0f}s", flush=True)
    PRED.mkdir(exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(PRED / f"{set_name}.parquet", index=False)
    (PRED / f"{set_name}_gain.json").write_text(json.dumps(dict(zip(feats, np.mean(gains, axis=0).tolist())),
                                                           ensure_ascii=False))


def newey_west(x, lags=NW_LAG):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float(np.mean(x)) if n else math.nan, "se": math.nan, "t": math.nan, "p": math.nan}
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    se = math.sqrt(max(var, 0.0) / n)
    t = x.mean() / se if se > 0 else math.nan
    return {"n": n, "mean": float(x.mean()), "se": se, "t": t, "p": normal_sf(t) if np.isfinite(t) else math.nan}


def per_date(rows, pred):
    """每個評估日：前 10% 與全體報酬、命中率、排序相關、前後 10% 價差。"""
    frame = rows[["t", "j", "R", "tradable"]].merge(pred, on=["t", "j"], how="inner")
    frame["ret"] = np.expm1(frame["R"])
    frame["strat"] = np.where(frame["tradable"], frame["ret"], 0.0)
    out = []
    for t, day in frame.groupby("t", sort=True):
        n = len(day)
        k = max(1, int(round(TOP * n)))
        order = np.argsort(-day["pred"].to_numpy(), kind="mergesort")
        top, bottom = day.iloc[order[:k]], day.iloc[order[-k:]]
        univ = day["ret"].mean()
        out.append({"t": int(t), "n": n, "top": top["strat"].mean(), "univ": univ, "bottom": bottom["ret"].mean(),
                    "hit": float((top["ret"] > univ).mean()),
                    "ic": day["pred"].rank().corr(day["R"].rank()),
                    "names": set(top["j"].tolist())})
    out = pd.DataFrame(out)
    prev = out["names"].shift(1)
    out["turnover"] = [1 - len(a & b) / max(len(a), 1) if isinstance(b, set) else 1.0 for a, b in zip(out["names"], prev)]
    out["excess"] = out["top"] - out["univ"]
    out["net_excess"] = out["excess"] - COST * out["turnover"]
    out["net_full"] = out["excess"] - COST
    out["spread"] = out["top"] - out["bottom"]
    return out.drop(columns="names")


def evaluate():
    grid, rows = build(("A",))
    sets = [s for s in ("A", "B", "C", "N") if (PRED / f"{s}.parquet").exists()]
    daily = {s: per_date(rows, pd.read_parquet(PRED / f"{s}.parquet")) for s in sets}
    common = sorted(set.intersection(*(set(d["t"]) for d in daily.values())))
    daily = {s: d[d["t"].isin(common)].reset_index(drop=True) for s, d in daily.items()}
    years = pd.Series([str(grid.dates[t])[:4] for t in common])
    up = daily[sets[0]]["univ"].to_numpy() > 0
    summary = {}
    for s, d in daily.items():
        summary[s] = {
            "net_excess": newey_west(d["net_excess"]), "excess": newey_west(d["excess"]),
            "net_full": newey_west(d["net_full"]), "top_net": newey_west(d["top"] - COST * d["turnover"]),
            "univ": newey_west(d["univ"]),
            "hit": float(d["hit"].mean()), "ic": newey_west(d["ic"]), "spread": newey_west(d["spread"]),
            "turnover": float(d["turnover"].mean()), "eligible": float(d["n"].mean()),
            "by_year": {y: float(d["net_excess"][years == y].mean()) for y in sorted(years.unique())},
            "up_market": float(d["net_excess"][up].mean()), "down_market": float(d["net_excess"][~up].mean()),
            "gain": json.loads((PRED / f"{s}_gain.json").read_text()) if (PRED / f"{s}_gain.json").exists() else {}}
    primary = [(f"P1-{s}", summary[s]["net_excess"]["p"]) for s in ("A", "B", "C") if s in summary]
    diffs = {}
    for name, (hi, lo) in {"P2-BA": ("B", "A"), "P2-CB": ("C", "B")}.items():
        if hi in daily and lo in daily:
            diffs[name] = newey_west(daily[hi]["top"].to_numpy() - daily[lo]["top"].to_numpy())
            primary.append((name, diffs[name]["p"]))
    passed = benjamini_hochberg([p if np.isfinite(p) else 1.0 for _, p in primary], FDR_Q)
    verdicts = {name: bool(ok) for (name, _), ok in zip(primary, passed)}
    meta = {"data_first": grid.date_str(0), "data_last": grid.date_str(grid.T - 1), "test_first": grid.date_str(common[0]),
            "test_last": grid.date_str(common[-1]), "test_dates": len(common), "cost": COST, "top": TOP,
            "adv_min": ADV_MIN, "rounds": ROUNDS, "params": PARAMS, "sets": sets}
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat([d.assign(set=s) for s, d in daily.items()], ignore_index=True).to_parquet(
        RESULTS / "factor_daily.parquet", index=False)
    (RESULTS / "factor_results.json").write_text(json.dumps(
        {"meta": meta, "verdicts": verdicts, "primary": dict(primary), "diffs": diffs, "summary": summary},
        ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    text = render(meta, verdicts, dict(primary), diffs, summary)
    (RESULTS / "factor_report.md").write_text(text, encoding="utf-8")
    print(text)


def _p(x, digits=2):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def render(meta, verdicts, primary, diffs, summary):
    label = {"A": "A 只用價量", "B": "B 加放空與法人", "C": "C 再加月營收", "N": "N 陰性對照（打亂目標）"}
    lines = ["# 因子對照實驗：價量 vs 加放空與法人 vs 再加月營收", "",
             f"資料 {meta['data_first']}～{meta['data_last']}；評估 {meta['test_first']}～{meta['test_last']}，"
             f"每 5 個交易日一次共 {meta['test_dates']} 期（持有期互不重疊）。每期選預測最高的 10%，t+1 開盤買、"
             f"t+6 開盤賣；成本每次來回 {100 * meta['cost']:.3f}%，按實際換股比例計。5 項主要檢定以 BH 控制 FDR 10%。", "",
             "| 組別 | 平均檔數 | 前 10% 每期報酬（扣成本後） | 全體平均 | 超額（扣成本前） | 超額（扣成本後） | t | p | 判定 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in ("A", "B", "C", "N"):
        if s not in summary:
            continue
        x = summary[s]
        key = f"P1-{s}"
        verdict = ("通過" if verdicts.get(key) else "未通過") if key in verdicts else "（對照）"
        lines.append(f"| {label[s]} | {x['eligible']:.0f} | {_p(x['top_net']['mean'])} | {_p(x['univ']['mean'])} | "
                     f"{_p(x['excess']['mean'])} | {_p(x['net_excess']['mean'])} | {x['net_excess']['t']:+.2f} | "
                     f"{x['net_excess']['p']:.3g} | {verdict} |")
    lines.append("")
    for name, text in (("P2-BA", "B 比 A"), ("P2-CB", "C 比 B")):
        if name in diffs:
            d = diffs[name]
            lines.append(f"- {text}：前 10% 每期報酬差 {_p(d['mean'])}（t={d['t']:+.2f}，p={d['p']:.3g}），"
                         f"{'通過' if verdicts.get(name) else '未通過'}。")
    lines += ["", "| 組別 | 每日排序相關（t） | 前 10% 勝過大盤比例 | 前後 10% 價差／期 | 每期換股比例 | 若每期全部換股的超額 | 多頭期／空頭期超額（扣成本後） |",
              "|---|---|---|---|---|---|---|"]
    for s in ("A", "B", "C", "N"):
        if s in summary:
            x = summary[s]
            lines.append(f"| {label[s]} | {x['ic']['mean']:+.4f}（{x['ic']['t']:+.2f}） | {100 * x['hit']:.1f}% | "
                         f"{_p(x['spread']['mean'])} | {100 * x['turnover']:.0f}% | {_p(x['net_full']['mean'])} | "
                         f"{_p(x['up_market'])}／{_p(x['down_market'])} |")
    years = sorted({y for s in summary for y in summary[s]["by_year"]})
    lines += ["", "逐年平均超額報酬（扣成本後、每期）：", "", "| 組別 | " + " | ".join(years) + " |",
              "|---|" + "---|" * len(years)]
    for s in ("A", "B", "C"):
        if s in summary:
            lines.append(f"| {label[s]} | " + " | ".join(_p(summary[s]["by_year"].get(y)) for y in years) + " |")
    if summary.get("C", {}).get("gain"):
        top = sorted(summary["C"]["gain"].items(), key=lambda kv: -kv[1])[:12]
        lines += ["", "C 組因子重要性（平均增益占比，前 12）：" + "、".join(f"{k} {100 * v:.1f}%" for k, v in top)]
    lines += ["", "說明：超額＝前 10% 報酬減評估母體等權平均；t+1 開盤比 t 日收盤高 9.5% 以上視為買不到（報酬 0）；"
              "報酬皆為還原價；評估母體需 t+1、t+6 有成交且無資料斷點，近 20 日均成交金額 ≥ 1,000 萬元。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["model", "evaluate"])
    parser.add_argument("--set", choices=list(SETS), default="A")
    args = parser.parse_args()
    if args.mode == "model":
        model(args.set)
    else:
        evaluate()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
