"""Monte Carlo 區塊拔靴法（block bootstrap）＋ Holm 多重檢定校正。

輸入：portfolio_equity_curve_*.csv（含 total_equity、taiex_equity、top30_equity、etf_0050_equity、market_close）
輸出：每個比較對象的超額日報酬檢定、Sharpe 差檢定、本策略績效信賴區間。

做法說明
- 循環區塊拔靴（circular block bootstrap），區塊長度預設 20 個交易日，保留報酬的自我相關與波動聚集。
- 成對抽樣：策略與比較對象抽同一組日期區塊，保留兩者同日的相關性。
- H0：策略的平均日超額報酬 ≤ 0（單尾）；p 值以「中心化」拔靴分配計算。
- 曝險對齊基準：每天以策略實際曝險比例 w_t 持有 TAIEX、其餘放現金（報酬 0），
  用來回答「報酬是不是只是因為曝險比較低／比較高」。
- Holm-Bonferroni 校正多個比較對象的 p 值，控制族系錯誤率。
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def max_drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    return float((equity / peak - 1).min())


def perf(r: np.ndarray, periods: int = 252) -> dict:
    eq = np.cumprod(1 + r)
    n = len(r)
    total = eq[-1] - 1
    cagr = eq[-1] ** (periods / n) - 1 if n > 0 else np.nan
    sd = r.std(ddof=1)
    sharpe = r.mean() / sd * np.sqrt(periods) if sd > 0 else np.nan
    mdd = max_drawdown(np.concatenate([[1.0], eq]))
    return {"total": total, "cagr": cagr, "sharpe": sharpe, "mdd": mdd,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan}


def cbb_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for k, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        adj[name] = running
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("equity_csv")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ec = pd.read_csv(args.equity_csv, encoding="utf-8-sig", parse_dates=["date"]).sort_values("date")
    ec = ec.drop_duplicates("date").reset_index(drop=True)
    strat = ec["total_equity"].pct_change().fillna(0).to_numpy()[1:]
    w = (ec["portfolio_value"] / ec["total_equity"]).clip(0, 1).to_numpy()[:-1]   # 前一日收盤曝險

    bench = {}
    if "taiex_equity" in ec:
        taiex = ec["taiex_equity"].pct_change().fillna(0).to_numpy()[1:]
        bench["TAIEX 買進持有"] = taiex
        bench["曝險對齊 TAIEX"] = w * taiex
        bench["固定平均曝險 TAIEX"] = float(w.mean()) * taiex
    if "top30_equity" in ec:
        bench["Top30 等權持有"] = ec["top30_equity"].pct_change().fillna(0).to_numpy()[1:]
    if "etf_0050_equity" in ec:
        if ec["etf_0050_equity"].notna().all():
            bench["0050 買進持有（含息）"] = ec["etf_0050_equity"].pct_change().to_numpy()[1:]
    elif "tsmc_equity" in ec:
        bench["2330 買進持有"] = ec["tsmc_equity"].pct_change().fillna(0).to_numpy()[1:]

    rng = np.random.default_rng(args.seed)
    n = len(strat)
    boot_idx = [cbb_indices(n, args.block, rng) for _ in range(args.n_boot)]

    # 本策略績效分配
    s_boot = np.array([[perf(strat[i])[k] for k in ("total", "cagr", "sharpe", "mdd")] for i in boot_idx])
    obs = perf(strat)
    ci = {k: [float(np.percentile(s_boot[:, j], 2.5)), float(np.percentile(s_boot[:, j], 97.5))]
          for j, k in enumerate(("total", "cagr", "sharpe", "mdd"))}
    prob_loss = float((s_boot[:, 0] <= 0).mean())

    results, p_mean, p_sharpe = {}, {}, {}
    for name, b in bench.items():
        d = strat - b
        d_obs = d.mean()
        d_boot = np.array([d[i].mean() for i in boot_idx])
        p_mean[name] = float(((d_boot - d_obs) >= d_obs).mean())   # 中心化單尾
        sh_obs = perf(strat)["sharpe"] - perf(b)["sharpe"]
        sh_boot = np.array([perf(strat[i])["sharpe"] - perf(b[i])["sharpe"] for i in boot_idx])
        p_sharpe[name] = float(((sh_boot - sh_obs) >= sh_obs).mean())
        pb = [perf(b[i]) for i in boot_idx]
        ps = [perf(strat[i]) for i in boot_idx]
        mdd_gap = np.array([x["mdd"] - y["mdd"] for x, y in zip(ps, pb)])      # >0 代表策略回撤較淺
        cal_gap = np.array([x["calmar"] - y["calmar"] for x, y in zip(ps, pb)])
        ret_ratio = np.array([(x["total"]) / y["total"] if y["total"] > 0 else np.nan for x, y in zip(ps, pb)])
        results[name] = {
            "mdd_shallower_share": float((mdd_gap > 0).mean()),
            "mdd_gap_ci95": [float(np.percentile(mdd_gap, 2.5)), float(np.percentile(mdd_gap, 97.5))],
            "calmar_higher_share": float(np.nanmean(cal_gap > 0)),
            "calmar_gap_ci95": [float(np.nanpercentile(cal_gap, 2.5)), float(np.nanpercentile(cal_gap, 97.5))],
            "return_ratio_median": float(np.nanmedian(ret_ratio)),
            "benchmark": perf(b),
            "mean_daily_excess_bp": float(d_obs * 1e4),
            "sharpe_diff": float(sh_obs),
            "sharpe_diff_ci95": [float(np.percentile(sh_boot, 2.5)), float(np.percentile(sh_boot, 97.5))],
            "p_excess": p_mean[name],
            "p_sharpe": p_sharpe[name],
        }
    # Holm 族系＝事先訂定的四個比較對象；「固定平均曝險」只作描述性參考，不納入族系
    family = [k for k in results if k != "固定平均曝險 TAIEX"]
    h1 = holm({k: p_mean[k] for k in family}); h2 = holm({k: p_sharpe[k] for k in family})
    for name in results:
        results[name]["p_excess_holm"] = h1.get(name, np.nan)
        results[name]["p_sharpe_holm"] = h2.get(name, np.nan)

    report = {"n_days": int(n), "n_boot": args.n_boot, "block": args.block, "seed": args.seed,
              "strategy": obs, "strategy_ci95": ci, "prob_total_return_le_0": prob_loss,
              "avg_exposure": float(w.mean()), "comparisons": results}
    txt = json.dumps(report, ensure_ascii=False, indent=2, default=float)
    print(txt)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
