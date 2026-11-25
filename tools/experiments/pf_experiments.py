"""投組層實驗（實驗二、實驗五、交易行為分析）。不修改主程式。

讀取 run_variant.py --dump 存下的 pf_inputs.pkl（與正式回測完全相同的訊號、設定與大盤資料），
每個版本只重跑 Portfolio 引擎（約 10 秒），不重新訓練模型。

- 權重重算使用主程式的 build_final_decision()（含扣分與所有上限），與正式回測一致；
  主程式內建 run_sensitivity_analysis() 的重算只做加權、不含上限，且未排除篩選期，因此不採用。
- 安全閘門：安全分數 < 門檻的當日訊號，final_decision_score 設 0、entry_plan_override 設 False（兩條進場路徑都擋下）。
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pickle
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import pipeline_risk  # noqa: E402
from pipeline_backtest_report import run_portfolio_backtest  # noqa: E402
from pipeline_risk import build_final_decision, FINAL_SCORE_WEIGHTS  # noqa: E402

PERIODS = {
    "全期": (None, None),
    "2025 選擇期": ("2025-01-01", "2025-12-31"),
    "2026 驗證期": ("2026-01-01", "2026-12-31"),
    "2025/3–5 關稅崩跌": ("2025-03-01", "2025-05-31"),
}


def period_stats(ec: pd.DataFrame) -> dict:
    ec = ec.copy()
    ec["date"] = pd.to_datetime(ec["date"])
    ec = ec.sort_values("date").drop_duplicates("date")
    out = {}
    for name, (a, b) in PERIODS.items():
        e = ec
        if a:
            e = e[(e["date"] >= a) & (e["date"] <= b)]
        if len(e) < 3:
            continue
        eq = e["total_equity"].to_numpy(float)
        # 區間報酬以區間前一日收盤為基準
        prev = ec[ec["date"] < e["date"].iloc[0]]["total_equity"]
        base = float(prev.iloc[-1]) if len(prev) else eq[0]
        r = np.diff(np.concatenate([[base], eq])) / np.concatenate([[base], eq])[:-1]
        sd = r.std(ddof=1)
        rf = 0.015 / 252
        path = np.concatenate([[base], eq])
        out[name] = {
            "return": float(eq[-1] / base - 1),
            "sharpe": float((r.mean() - rf) / sd * np.sqrt(252)) if sd > 0 else np.nan,
            "mdd": float((path / np.maximum.accumulate(path) - 1).min()),
        }
    return out


def rescore(signals: dict, weights: dict | None = None, gate: float | None = None) -> dict:
    old = dict(FINAL_SCORE_WEIGHTS)
    if weights:
        FINAL_SCORE_WEIGHTS.clear(); FINAL_SCORE_WEIGHTS.update(weights)
    try:
        out = {}
        for sym, df in signals.items():
            d = df.copy()
            if weights:
                # 正式流程在 build_final_decision 之後才把技術條件翻成中文；重算前先還原代碼，
                # 否則「fail → 上限 0.49」的規則會失效
                inv = {"技術條件良好": "pass", "技術條件中性，需觀察": "watch", "技術條件偏弱": "fail"}
                tfr_cn = d["technical_filter_result"].copy() if "technical_filter_result" in d.columns else None
                if tfr_cn is not None:
                    d["technical_filter_result"] = tfr_cn.map(lambda x: inv.get(x, x))
                fd = d.apply(build_final_decision, axis=1, result_type="expand")
                if tfr_cn is not None:
                    fd["technical_filter_result"] = tfr_cn.values
                for c in fd.columns:
                    d[c] = fd[c].values
            if gate is not None:
                s = pd.to_numeric(d["safety_score"], errors="coerce")
                block = s < gate
                d.loc[block, "final_decision_score"] = 0.0
                if "entry_plan_override" in d.columns:
                    d.loc[block, "entry_plan_override"] = False
            out[sym] = d
        return out
    finally:
        FINAL_SCORE_WEIGHTS.clear(); FINAL_SCORE_WEIGHTS.update(old)


def run(kw: dict, signals: dict | None = None, **cfg_over) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    k = dict(kw)
    if signals is not None:
        k["all_stock_signals"] = signals
    if cfg_over:
        k["config"] = replace(kw["config"], **cfg_over)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_portfolio_backtest(**k)


def summarize(ec, tl, m) -> dict:
    keys = ["total_return", "cagr", "max_drawdown", "sharpe_ratio", "calmar_ratio", "total_entries",
            "avg_exposure", "avg_positions", "filter_days", "filtered_entries"]
    row = {k: m.get(k) for k in keys}
    row["periods"] = period_stats(ec)
    return row


def main():
    dump = sys.argv[1]
    which = sys.argv[2]
    outp = sys.argv[3]
    kw = pickle.load(open(os.path.join(dump, "pf_inputs.pkl"), "rb"))
    base = kw["all_stock_signals"]
    res = {}

    if which in ("score", "all"):
        B0 = {"safety_score": 0.30, "return_score": 0.20, "rule_filter_score": 0.25, "risk_reward_score": 0.25}
        groups = {
            "B0 主設定": (B0, None),
            "S1 移除報酬模型": ({"safety_score": 0.375, "return_score": 0.0, "rule_filter_score": 0.3125, "risk_reward_score": 0.3125}, None),
            "S2 規則＋風險報酬": ({"safety_score": 0.0, "return_score": 0.0, "rule_filter_score": 0.5, "risk_reward_score": 0.5}, None),
            "S2＋安全閘門 0.30": ({"safety_score": 0.0, "return_score": 0.0, "rule_filter_score": 0.5, "risk_reward_score": 0.5}, 0.30),
            "S2＋安全閘門 0.35": ({"safety_score": 0.0, "return_score": 0.0, "rule_filter_score": 0.5, "risk_reward_score": 0.5}, 0.35),
        }
        # 檢查：B0 重算應與正式回測分數一致
        chk = rescore({k: base[k] for k in list(base)[:3]}, B0)
        diff = max(float((pd.to_numeric(chk[s]["final_decision_score"]) - pd.to_numeric(base[s]["final_decision_score"])).abs().max()) for s in chk)
        res["_b0_rescore_max_abs_diff"] = diff
        for name, (w, g) in groups.items():
            res[name] = summarize(*run(kw, rescore(base, w, g)))
            print(name, round(res[name]["total_return"], 4), round(res[name]["sharpe_ratio"], 2), flush=True)

    if which in ("sens", "all"):
        W = {
            "high_model": {"safety_score": 0.40, "return_score": 0.30, "rule_filter_score": 0.20, "risk_reward_score": 0.10},
            "current": {"safety_score": 0.30, "return_score": 0.20, "rule_filter_score": 0.25, "risk_reward_score": 0.25},
            "low_model": {"safety_score": 0.15, "return_score": 0.10, "rule_filter_score": 0.50, "risk_reward_score": 0.25},
            "high_rr": {"safety_score": 0.25, "return_score": 0.15, "rule_filter_score": 0.25, "risk_reward_score": 0.35},
            "original": {"safety_score": 0.30, "return_score": 0.15, "rule_filter_score": 0.35, "risk_reward_score": 0.20},
        }
        for n, w in W.items():
            res[f"權重｜{n}"] = summarize(*run(kw, rescore(base, w)))
        for rr in [1.2, 1.5, 2.0, 2.5]:
            sig = {}
            for s, d in base.items():
                d = d.copy()
                if "entry_rr_1" in d.columns:
                    bad = pd.to_numeric(d["entry_rr_1"], errors="coerce") < rr
                    d.loc[bad, "final_decision_score"] = 0.0
                    if "entry_plan_override" in d.columns:
                        d.loc[bad, "entry_plan_override"] = False
                sig[s] = d
            res[f"R/R 門檻｜{rr}"] = summarize(*run(kw, sig))
        for lab, a, b, c in [("6/4/4", .06, .04, .04), ("8/6/6", .08, .06, .06), ("10/5/5", .10, .05, .05), ("10/10/0", .10, .10, 0.0)]:
            res[f"倉位｜{lab}"] = summarize(*run(kw, None, backtest_initial_position_pct=a,
                                               backtest_add1_position_pct=b, backtest_add2_position_pct=c))
        for mp in [5, 8, 10, 12]:
            res[f"最大持股｜{mp}"] = summarize(*run(kw, None, backtest_max_positions=mp))
        for ex in [0.70, 0.80, 0.85, 0.95]:
            res[f"最大曝險｜{ex:.0%}"] = summarize(*run(kw, None, backtest_max_total_exposure=ex,
                                                   backtest_min_cash_reserve=round(1 - ex, 2)))
        for k2 in list(res):
            if k2.startswith(("權重", "R/R", "倉位", "最大", )):
                print(k2, round(res[k2]["total_return"], 4), round(res[k2]["sharpe_ratio"], 2), flush=True)

    if which in ("ablate", "all"):
        k2 = dict(kw); k2["market_df"] = pd.DataFrame()
        res["風控拆解｜關閉大盤 20MA 過濾"] = summarize(*run(k2))
        res["風控拆解｜主設定"] = summarize(*run(kw))
        for k3 in ("風控拆解｜關閉大盤 20MA 過濾", "風控拆解｜主設定"):
            print(k3, round(res[k3]["total_return"], 4), round(res[k3]["sharpe_ratio"], 2), round(res[k3]["max_drawdown"], 4), flush=True)

    if which in ("noscreen", "all"):
        oos = pd.read_pickle(os.path.join(dump, "oos_df.pkl"))
        fold = pd.to_numeric(oos["oos_fold"], errors="coerce")
        cutoff = pd.to_datetime(oos["date"])[fold <= 2].max()
        sig = {}
        for sym in sorted(oos["symbol"].astype(str).unique()):
            d = oos[(oos["symbol"].astype(str) == sym) & (pd.to_datetime(oos["date"]) > cutoff)].copy()
            sig[sym] = d
        k2 = dict(kw); k2["expected_symbols"] = list(sig)
        res["篩選拆解｜不做股票適用性篩選（30 檔）"] = summarize(*run(k2, sig))
        res["篩選拆解｜主設定（篩選期 2 折）"] = summarize(*run(kw))
        res["_cutoff"] = str(cutoff.date())
        for k3 in [k for k in res if k.startswith("篩選拆解")]:
            print(k3, round(res[k3]["total_return"], 4), round(res[k3]["sharpe_ratio"], 2), round(res[k3]["max_drawdown"], 4), flush=True)

    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
