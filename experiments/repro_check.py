"""每日名單研究的附帶核對：同一個模型重跑，預測是否會因雲端機器不同而改變？只在 factor-experiment 分支執行。

背景：每日研究的 15 個模型中，有 3 個（A 5 日、B 5 日、C 20 日）在每週預測日與切點研究的預測不完全相同
（最大差 0.05～0.09），其餘 6 個完全相同；兩次用的是同一份資料、同一份程式與固定參數（deterministic）。
這裡 (1) 量化差異對名單的影響（每週前 1%、前 10% 名單有多少檔相同），(2) 把 A 5 日模型在雲端重跑 4 次並記下
CPU 型號，看結果是否只隨機器而變。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
FIRST_RETRAIN_EVERY = 20


def overlap(a, b, q):
    out = []
    m = a.merge(b, on=["t", "j"], suffixes=("_a", "_b"))
    for _, day in m.groupby("t"):
        k = max(1, int(round(q * len(day))))
        top_a = set(day.nlargest(k, "pred_a")["j"])
        top_b = set(day.nlargest(k, "pred_b")["j"])
        out.append(len(top_a & top_b) / k)
    return float(np.mean(out)), float(np.min(out))


def compare(a, b):
    m = a.merge(b, on=["t", "j"], suffixes=("_a", "_b"))
    d = (m["pred_a"] - m["pred_b"]).abs()
    first = int(m["t"].min())
    block = (m["t"] - first) // FIRST_RETRAIN_EVERY
    bad_blocks = sorted(block[d > 1e-12].unique().tolist())
    o1, o1_min = overlap(a, b, 0.01)
    o10, o10_min = overlap(a, b, 0.10)
    return {"rows": int(len(m)), "differ_share": float((d > 1e-12).mean()), "max_abs": float(d.max()),
            "mean_abs_when_differ": float(d[d > 1e-12].mean()) if (d > 1e-12).any() else 0.0,
            "corr": float(np.corrcoef(m["pred_a"], m["pred_b"])[0, 1]), "blocks": int(block.nunique()),
            "differing_blocks": bad_blocks, "top1_overlap": o1, "top1_overlap_min": o1_min,
            "top10_overlap": o10, "top10_overlap_min": o10_min}


def main():
    out = {"daily_vs_cut": {}, "reruns": []}
    for name in ("A_5", "B_5", "C_20"):
        daily = pd.read_parquet(ROOT / "daily_pred" / f"{name}.parquet")
        cut = pd.read_parquet(ROOT / "cut_pred_old" / f"{name}.parquet")
        out["daily_vs_cut"][name] = compare(daily[daily["t"].isin(cut["t"].unique())], cut)
        print(name, out["daily_vs_cut"][name], flush=True)
    daily = pd.read_parquet(ROOT / "daily_pred" / "A_5.parquet")
    cut = pd.read_parquet(ROOT / "cut_pred_old" / "A_5.parquet")
    for f in sorted((ROOT / "rerun").glob("A_5_*.parquet")):
        rep = f.stem.split("_")[-1]
        cpu = (ROOT / "rerun" / f"cpu_{rep}.txt").read_text().strip()
        p = pd.read_parquet(f)
        vs_daily = compare(p, daily)
        vs_cut = compare(p[p["t"].isin(cut["t"].unique())], cut)
        out["reruns"].append({"rep": rep, "cpu": cpu, "same_as_daily_run": vs_daily["max_abs"] == 0,
                              "same_as_cut_run": vs_cut["max_abs"] == 0, "max_abs_vs_daily": vs_daily["max_abs"],
                              "max_abs_vs_cut": vs_cut["max_abs"]})
        print(out["reruns"][-1], flush=True)
    lines = ["# 附帶核對：同一模型重跑，預測會不會因機器而變", "",
             "同一份資料、同一份程式、固定參數（LightGBM deterministic）。", "",
             "## 每日研究 vs 切點研究（每週預測日）", "",
             "| 模型 | 不同的列比例 | 最大差 | 有差異的重訓區段 | 前 1% 名單相同比例（平均／最差一週） | 前 10% 名單相同比例（平均／最差一週） | 相關係數 |",
             "|---|---|---|---|---|---|---|"]
    for name, x in out["daily_vs_cut"].items():
        lines.append(f"| {name} | {100 * x['differ_share']:.1f}% | {x['max_abs']:.3f} | {len(x['differing_blocks'])}／{x['blocks']} | "
                     f"{100 * x['top1_overlap']:.1f}%／{100 * x['top1_overlap_min']:.0f}% | "
                     f"{100 * x['top10_overlap']:.1f}%／{100 * x['top10_overlap_min']:.0f}% | {x['corr']:.4f} |")
    lines += ["", "## A 5 日模型重跑", "", "| 重跑 | CPU | 與每日研究相同 | 與切點研究相同 | 與每日研究最大差 | 與切點研究最大差 |",
              "|---|---|---|---|---|---|"]
    for r in out["reruns"]:
        lines.append(f"| {r['rep']} | {r['cpu']} | {'是' if r['same_as_daily_run'] else '否'} | {'是' if r['same_as_cut_run'] else '否'} | "
                     f"{r['max_abs_vs_daily']:.3f} | {r['max_abs_vs_cut']:.3f} |")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "daily_repro.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "daily_repro.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
