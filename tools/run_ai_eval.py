"""AI 解讀層品質評估：對股票池全部（或前 N 檔）股票各產生一份真實 Claude 解讀，統計 Critic 稽核結果。

流程：執行一次多股排名（--mode train，只訓練一次共同模型），把原本只解讀前 3 檔的設定放寬為 N 檔，
每檔呼叫一次 API；結束後彙整這次產生的 output/ai_reports/*.json，輸出 output/ai_eval/ai_eval_summary.json 與明細 CSV。

用法（在專題資料夾執行，需要 .env 內的 ANTHROPIC_API_KEY）：
    python tools/run_ai_eval.py --n 30
    python tools/run_ai_eval.py --summarize-only --since 2026-11-25T16:00   # 只重算彙整
統計項目：
- 第一次 Critic 稽核就通過的比例（模型原始輸出的可靠度）
- 被 Critic 擋下的問題類型與次數：NUMBER_SUPPORT（數字找不到事實）、PROMISE（保證獲利用語）、
  DECISION_CONFLICT（與系統決策相反）、BAD_REF（引用不存在的事實）、DECISION_MISSING（沒提到決策）
- 被換回範本的段落比例、最終稽核通過率（換回範本後應為 100%）
- token 用量
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def summarize(since: str) -> dict:
    import pandas as pd
    t0 = datetime.fromisoformat(since)
    rows, first_types, final_types = [], Counter(), Counter()
    for p in sorted((ROOT / "output" / "ai_reports").glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        created = rec.get("created_at")
        if not created or datetime.fromisoformat(created).replace(tzinfo=None) < t0:
            continue
        first = rec.get("first_critic") or []
        final = rec.get("critic") or []
        for i in first:
            first_types[i.get("code") or i.get("kind") or str(i)] += 1
        for i in final:
            final_types[i.get("code") or i.get("kind") or str(i)] += 1
        fb = rec.get("fallback_sections") or []
        rows.append({
            "file": p.name, "symbol": rec["meta"].get("symbol"), "label": rec["decision"].get("label"),
            "used_llm": rec.get("used_llm"), "model": rec.get("model"), "error": rec.get("error"),
            "first_pass": rec.get("used_llm") and len(first) == 0 and not any(s.endswith(":format") for s in fb),
            "n_first_issues": len(first), "n_fallback_sections": len(fb),
            "fallback_format": sum(s.endswith(":format") for s in fb),
            "fallback_critic": sum(s.endswith(":critic") for s in fb),
            "final_ok": rec.get("critic_ok"), "in_tokens": rec["tokens"].get("input"), "out_tokens": rec["tokens"].get("output"),
            "n_facts": len(rec.get("facts") or []),
        })
    df = pd.DataFrame(rows)
    out_dir = ROOT / "output" / "ai_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "ai_eval_detail.csv", index=False, encoding="utf-8-sig")
    llm = df[df["used_llm"] == True] if not df.empty else df  # noqa: E712
    summ = {
        "since": since, "n_reports": int(len(df)), "n_llm": int(len(llm)),
        "first_pass_rate": float(llm["first_pass"].mean()) if len(llm) else None,
        "reports_with_critic_issue": int((llm["n_first_issues"] > 0).sum()) if len(llm) else 0,
        "first_critic_issue_types": dict(first_types),
        "sections_total": int(len(llm) * 6), "sections_fallback_format": int(llm["fallback_format"].sum()) if len(llm) else 0,
        "sections_fallback_critic": int(llm["fallback_critic"].sum()) if len(llm) else 0,
        "final_ok_rate": float(df["final_ok"].mean()) if len(df) else None,
        "final_issue_types": dict(final_types),
        "avg_in_tokens": float(llm["in_tokens"].mean()) if len(llm) else None,
        "avg_out_tokens": float(llm["out_tokens"].mean()) if len(llm) else None,
        "errors": df["error"].dropna().unique().tolist() if len(df) else [],
    }
    (out_dir / "ai_eval_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--pool-csv", default="pools/pool_top30_20261025.csv")
    ap.add_argument("--as-of", default="2026-10-25")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--since", default=None)
    ap.add_argument("--dry-run", action="store_true", help="不呼叫 API（測試流程用）")
    args = ap.parse_args()
    since = args.since or datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    if not args.summarize_only:
        import pipeline_ai
        _orig = pipeline_ai.run_ai_for_rows

        def run_all(rows, config=None, title_prefix="十二、AI 分析師解讀", max_n=3):
            return _orig(rows, config, title_prefix=title_prefix, max_n=args.n)
        pipeline_ai.run_ai_for_rows = run_all
        import Pipeline_clean
        sys.argv = ["Pipeline_clean.py", "--mode", "train", "--symbol", "ALL", "--top-n", "30",
                    "--pool-csv", args.pool_csv, "--as-of", args.as_of,
                    "--ai-dry-run" if args.dry_run else "--ai-report"]
        Pipeline_clean.main()
    summarize(since)


if __name__ == "__main__":
    main()
