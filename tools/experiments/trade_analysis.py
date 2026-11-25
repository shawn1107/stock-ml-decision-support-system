"""交易行為分析：進場路徑、出場結構、加碼、停損後續報酬、分數與報酬關係。"""
import json
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

dump = sys.argv[1]
out = sys.argv[2]
ec, tl, m = pickle.load(open(f"{dump}/pf_result.pkl", "rb"))
tl = tl.copy()
for c in ["shares", "net_return_pct", "gross_return_pct", "total_cost_pct", "holding_days_at_exit", "entry_decision_score",
          "entry_return_20d_score", "peak_profit_pct"]:
    if c in tl:
        tl[c] = pd.to_numeric(tl[c], errors="coerce")

# 一筆交易 = 一個 trade_id（含試倉、加碼與所有分批出場）；報酬以股數加權各次出場的淨報酬
g = tl.groupby("trade_id")
trades = pd.DataFrame({
    "symbol": g["symbol"].first(),
    "entry_date": g["entry_date"].min(),
    "exit_date": g["exit_date"].max(),
    "entry_reason": g["entry_reason"].first(),
    "entry_type": g["entry_type"].first(),
    "entry_score": g["entry_decision_score"].first(),
    "entry_r20": g["entry_return_20d_score"].first() if "entry_return_20d_score" in tl else np.nan,
    "ret": g.apply(lambda d: float(np.average(d["net_return_pct"], weights=d["shares"])) if d["shares"].sum() > 0 else np.nan),
    "gross": g.apply(lambda d: float(np.average(d["gross_return_pct"], weights=d["shares"])) if d["shares"].sum() > 0 else np.nan),
    "hold": g["holding_days_at_exit"].max(),
    "add1": g["add1_triggered"].max(),
    "add2": g["add2_triggered"].max(),
    "final_exit": g.apply(lambda d: d.sort_values(["exit_date", "exit_sequence"]).iloc[-1]["exit_reason"]),
    "final_trigger": g.apply(lambda d: d.sort_values(["exit_date", "exit_sequence"]).iloc[-1]["exit_trigger"]),
    "n_exits": g.size(),
})
trades = trades.dropna(subset=["ret"])


def stats(s: pd.Series) -> dict:
    s = s.dropna()
    w, l = s[s > 0], s[s <= 0]
    return {"n": int(len(s)), "win_rate": float((s > 0).mean()) if len(s) else np.nan,
            "avg": float(s.mean()) if len(s) else np.nan, "median": float(s.median()) if len(s) else np.nan,
            "avg_win": float(w.mean()) if len(w) else np.nan, "avg_loss": float(l.mean()) if len(l) else np.nan,
            "profit_factor": float(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else np.nan}


res = {"overall": stats(trades["ret"]), "overall_gross": stats(trades["gross"]),
       "avg_hold_days": float(trades["hold"].mean()),
       "avg_cost_per_trade": float(pd.to_numeric(tl["total_cost_pct"], errors="coerce").mean())}
res["by_entry_reason"] = {k: stats(v["ret"]) for k, v in trades.groupby("entry_reason")}
res["by_final_exit"] = {k: stats(v["ret"]) for k, v in trades.groupby("final_exit")}
res["exit_rows_by_trigger"] = tl["exit_trigger"].value_counts().to_dict()
res["exit_rows_by_reason"] = tl["exit_reason"].astype(str).str.replace(r"（.*", "", regex=True).value_counts().to_dict()
res["adds"] = {"add1_trades": int(trades["add1"].astype(bool).sum()), "add2_trades": int(trades["add2"].astype(bool).sum()),
               "with_add": stats(trades.loc[trades["add1"].astype(bool), "ret"]),
               "no_add": stats(trades.loc[~trades["add1"].astype(bool), "ret"])}
for col in ["entry_score", "entry_r20"]:
    x = trades[[col, "ret"]].dropna()
    if len(x) > 5:
        rho, p = spearmanr(x[col], x["ret"])
        res[f"spearman_{col}_vs_ret"] = {"rho": float(rho), "p": float(p), "n": int(len(x))}
# 依進場分數分三組
q = pd.qcut(trades["entry_score"].rank(method="first"), 3, labels=["低", "中", "高"])
res["by_entry_score_tercile"] = {str(k): stats(v["ret"]) for k, v in trades.groupby(q, observed=True)}
res["by_year"] = {str(k): stats(v["ret"]) for k, v in trades.groupby(pd.to_datetime(trades["entry_date"]).dt.year)}
for k in ["trailing_stop_future_return_summary", "rejection_future_return_summary"]:
    v = m.get(k)
    if isinstance(v, pd.DataFrame):
        res[k] = v.to_dict(orient="records")
    elif v is not None:
        res[k] = v
for k in ["total_entries", "add1_count", "add2_count", "gap_down_stop_count", "close_confirm_stop_count",
          "trailing_stop_exit_count", "false_breakdown_count", "profit_30_count", "profit_50_count", "expired_count",
          "trend_break_count", "re_entry_count", "filter_days", "filtered_entries", "avg_positions",
          "capital_utilization", "total_days", "avg_exposure", "cooldown_rejected_count"]:
    res.setdefault("engine_counts", {})[k] = m.get(k)
res["entry_primary_rejection_counts"] = m.get("entry_primary_rejection_counts")
trades.to_csv(out.replace(".json", "_trades.csv"), encoding="utf-8-sig")
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:6000])
