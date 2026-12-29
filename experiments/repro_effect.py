"""每日名單研究的附帶核對之二：模型隨機器不同時，回測結果會差多少？只在 factor-experiment 分支執行。

背景：A 5 日模型在 Intel（有 AVX-512）與 AMD（無 AVX-512）的雲端機器上重跑，各自完全可重現，但兩種機器之間
的預測不同（前 1% 名單平均只有約 68% 相同）。這裡把事後最好的組合所用的 C 3 日模型重跑 4 次，取兩種機器各
一個版本，用每日研究完全相同的規則重算 C 3 日模型的全部 78 種組合，比較兩版的年化超額。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import factor_daily as fd  # noqa: E402
from twpv import store  # noqa: E402
from twpv.grid import Grid  # noqa: E402

RESULTS = ROOT / "experiments" / "results"


def main():
    orig = pd.read_parquet(ROOT / "daily_pred" / "C_3.parquet")
    cands = {"每日研究原版": (orig, "（原執行，CPU 未記錄）")}
    for f in sorted((ROOT / "rerun").glob("C_3_*.parquet")):
        rep = f.stem.split("_")[-1]
        cands[f"重跑 {rep}"] = (pd.read_parquet(f), (ROOT / "rerun" / f"cpu_{rep}.txt").read_text().strip())
    groups = []
    for name, (df, cpu) in cands.items():
        assert np.array_equal(df["t"].to_numpy(), orig["t"].to_numpy()) and np.array_equal(df["j"].to_numpy(), orig["j"].to_numpy())
        for g in groups:
            if np.array_equal(g["pred"], df["pred"].to_numpy()):
                g["members"].append(f"{name}：{cpu}")
                break
        else:
            groups.append({"df": df, "pred": df["pred"].to_numpy(), "members": [f"{name}：{cpu}"]})
    for k, g in enumerate(groups):
        print(f"version {k + 1}:", g["members"], flush=True)
    grid = Grid(store.load_panel(), store.load_disposals())
    daily = fd.Daily(grid, sorted(orig["t"].unique().tolist()))
    dense = [fd.dense(g["df"], daily, grid.S) for g in groups]
    have = np.isfinite(dense[0])
    univ = {f: have & (daily.adv >= f) for f in fd.FLOORS}
    bench = {}
    for f in fd.FLOORS:
        r = np.where(univ[f], daily.ret, np.nan)
        cnt = np.isfinite(r).sum(axis=1)
        bench[f] = np.where(cnt > 0, np.nansum(r, axis=1) / np.maximum(cnt, 1), 0.0)
    C = np.vstack([np.zeros((1, grid.S)), np.cumsum(np.log1p(np.nan_to_num(daily.ret, nan=0.0)), axis=0)])
    Cb = {f: np.concatenate([[0.0], np.cumsum(np.log1p(bench[f]))]) for f in fd.FLOORS}
    window = np.arange(fd.WARM, daily.W)
    rows, overlap = [], []
    for f in fd.FLOORS:
        ranks = [fd.rank_positions(P, univ[f]) for P in dense]
        if len(ranks) > 1:
            e0, _ = fd.lists(*ranks[0], 0.01, 0.01)
            e1, _ = fd.lists(*ranks[1], 0.01, 0.01)
            share = (e0 & e1)[window].sum(axis=1) / np.maximum(e0[window].sum(axis=1), 1)
            overlap.append({"floor": f, "top1_same_mean": float(share.mean()), "top1_same_min": float(share.min())})
        for qi in fd.Q_IN:
            for qo in fd.Q_OUT:
                if qo < qi:
                    continue
                row = {"floor": f, "q_in": qi, "q_out": qo}
                for k, (pos, n) in enumerate(ranks):
                    entry, exit_ = fd.lists(pos, n, qi, qo)
                    s, _ = fd.summarize({}, fd.simulate(entry, exit_, daily), bench[f], C, Cb[f], window, daily)
                    row |= {f"v{k + 1}_mean": s["full_mean"], f"v{k + 1}_t": s["full_t"], f"v{k + 1}_disc": s["discount_mean"]}
                rows.append(row)
    g = pd.DataFrame(rows)
    out = {"versions": [x["members"] for x in groups], "overlap": overlap}
    Y = fd.DAYS_PER_YEAR
    lines = ["# 附帶核對之二：模型隨機器不同時，回測結果差多少（C 組、3 日模型）", "",
             "同一份資料、程式與參數，C 3 日模型在雲端重跑 4 次。預測完全相同者歸為同一版："]
    for k, x in enumerate(groups):
        lines.append(f"- 版本 {k + 1}：" + "、".join(x["members"]))
    if len(groups) > 1:
        d = (g["v1_mean"] - g["v2_mean"]) * Y
        best = g[(g["floor"] == fd.FLOORS[-1]) & (g["q_in"] == 0.01) & (g["q_out"] == 0.2)].iloc[0]
        out |= {"mean_abs_diff_annual": float(d.abs().mean()), "max_abs_diff_annual": float(d.abs().max()),
                "corr": float(np.corrcoef(g["v1_mean"], g["v2_mean"])[0, 1]),
                "best_spec": {k: float(best[k]) for k in best.index}}
        lines += ["", f"- 78 種組合的年化超額（主要成本），兩版平均相差 {100 * out['mean_abs_diff_annual']:.1f} 個百分點、"
                      f"最多相差 {100 * out['max_abs_diff_annual']:.1f} 個百分點；兩版各組合的相關係數 {out['corr']:.2f}。",
                  f"- 每日研究事後最好的組合（C／3 日模型／進前 1%／跌出前 20% 才出場／成交金額 ≥ {fd.FLOORS[-1] / 1e6:.0f} 百萬）：版本 1 年化 "
                  f"{100 * best['v1_mean'] * Y:+.1f}%（t={best['v1_t']:+.2f}），版本 2 年化 {100 * best['v2_mean'] * Y:+.1f}%（t={best['v2_t']:+.2f}）。"]
        for o in overlap:
            lines.append(f"- 成交金額 ≥ {o['floor'] / 1e6:.0f} 百萬時，每天前 1% 進場名單兩版相同的比例：平均 "
                         f"{100 * o['top1_same_mean']:.0f}%，最差一天 {100 * o['top1_same_min']:.0f}%。")
        lines += ["", "| 下限 | 進場／出場 | 版本 1 年化（t） | 版本 2 年化（t） |", "|---|---|---|---|"]
        for _, r in g.sort_values("v1_mean", ascending=False).head(15).iterrows():
            lines.append(f"| {r['floor'] / 1e6:.0f} 百萬 | 前{100 * r['q_in']:g}%／前{100 * r['q_out']:g}% | "
                         f"{100 * r['v1_mean'] * Y:+.1f}%（{r['v1_t']:+.2f}） | {100 * r['v2_mean'] * Y:+.1f}%（{r['v2_t']:+.2f}） |")
    RESULTS.mkdir(parents=True, exist_ok=True)
    g.to_csv(RESULTS / "daily_repro_effect.csv", index=False)
    (RESULTS / "daily_repro_effect.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / "daily_repro_effect.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
