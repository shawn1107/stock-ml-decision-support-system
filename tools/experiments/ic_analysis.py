"""模型層評估：每日橫斷面 Spearman IC、t 值（每 10 日取樣）、五分位分組、前 k 名超額。"""
import json
import sys

import numpy as np
import pandas as pd

dump, out = sys.argv[1], sys.argv[2]
d = pd.read_pickle(f"{dump}/oos_df.pkl")
d["date"] = pd.to_datetime(d["date"])

PAIRS = [
    ("safety_score", "target_safety_10d_cs_rank", "安全模型 → 10 日安全排名（訓練目標）"),
    ("safety_score", "future_return_10d", "安全模型 → 未來 10 日報酬"),
    ("safety_score", "future_drawdown_10d", "安全模型 → 未來 10 日最大跌幅"),
    ("return_score", "target_return_10d_cs_rank", "報酬模型 → 10 日報酬排名（訓練目標）"),
    ("return_score", "future_return_10d", "報酬模型 → 未來 10 日報酬"),
    ("return_20d_score", "future_return_20d", "20 日模型 → 未來 20 日報酬"),
    ("rule_filter_score", "future_return_10d", "規則分數 → 未來 10 日報酬"),
    ("risk_reward_score", "future_return_10d", "風險報酬分數 → 未來 10 日報酬"),
    ("final_decision_score", "future_return_10d", "最終分數 → 未來 10 日報酬"),
    ("final_decision_score", "future_drawdown_10d", "最終分數 → 未來 10 日最大跌幅"),
]


def daily_ic(df, x, y):
    def f(g):
        g = g[[x, y]].dropna()
        if len(g) < 8 or g[x].nunique() < 3:
            return np.nan
        return g[x].rank().corr(g[y].rank())
    return df.groupby("date").apply(f).dropna()


res = {"n_rows": int(len(d)), "n_days": int(d["date"].nunique())}
for x, y, label in PAIRS:
    if x not in d or y not in d:
        continue
    sub = d[[ "date", x, y]].copy()
    sub[x] = pd.to_numeric(sub[x], errors="coerce"); sub[y] = pd.to_numeric(sub[y], errors="coerce")
    ic = daily_ic(sub, x, y)
    s10 = ic.iloc[::10]
    t = s10.mean() / (s10.std(ddof=1) / np.sqrt(len(s10))) if len(s10) > 2 else np.nan
    by_year = {str(k): float(v.mean()) for k, v in ic.groupby(ic.index.year)}
    res[label] = {"ic_mean": float(ic.mean()), "ic_std": float(ic.std()), "icir": float(ic.mean() / ic.std()),
                  "t_10d_sampled": float(t), "n_t": int(len(s10)), "hit_rate": float((ic > 0).mean()),
                  "by_year": by_year}

# 五分位：依安全分數、報酬分數、最終分數每日分 5 組
quint = {}
for x in ["safety_score", "return_score", "final_decision_score"]:
    sub = d[["date", x, "future_return_10d", "future_drawdown_10d"]].dropna().copy()
    sub["q"] = sub.groupby("date")[x].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    tab = sub.groupby("q").agg(ret10=("future_return_10d", "mean"), dd10=("future_drawdown_10d", "mean"), n=(x, "size"))
    quint[x] = {int(k): {kk: float(vv) for kk, vv in row.items()} for k, row in tab.iterrows()}
    # 前 5 名超額
    top = sub.groupby("date").apply(lambda g: g.nlargest(5, x)["future_return_10d"].mean() - g["future_return_10d"].mean())
    quint[x]["top5_excess_10d"] = float(top.mean())
res["quintiles"] = quint
# 每折前 10 個交易日 vs 其餘（洩漏集中處）
if "oos_fold" in d:
    ic = daily_ic(d, "safety_score", "target_safety_10d_cs_rank")
    first10 = set()
    for f, g in d.groupby("oos_fold"):
        first10 |= set(sorted(g["date"].unique())[:10])
    m = ic.index.isin(list(first10))
    res["safety_ic_first10_of_fold"] = float(ic[m].mean()); res["safety_ic_rest"] = float(ic[~m].mean())
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in res.items():
    if isinstance(v, dict) and "ic_mean" in v:
        print(f"{k}: IC {v['ic_mean']:+.4f}  t {v['t_10d_sampled']:+.2f}  勝率 {v['hit_rate']:.2f}  {v['by_year']}")
print(json.dumps(res["quintiles"], ensure_ascii=False)[:1500])
print("fold first10", res.get("safety_ic_first10_of_fold"), res.get("safety_ic_rest"))
