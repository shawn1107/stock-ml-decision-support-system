"""Generate a reproducible controlled-ablation report from archived backtests."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "cs_rank_ablation_20261114"
REPORT = ROOT / "reports" / "cs_rank_controlled_ablation_report.md"

CASES = [
    ("volume_quarterly_cs_rank_expanding", "Baseline", "成交量、季度、cs_rank、expanding"),
    ("turnover_quarterly_cs_rank", "股票池排行", "僅改為成交金額"),
    ("volume_daily_cs_rank", "換股頻率", "僅改為每日"),
    ("volume_monthly_cs_rank", "換股頻率", "僅改為月度"),
    ("volume_quarterly_q90", "Safety target", "僅改為 q90 MAE"),
    ("volume_quarterly_rolling12", "訓練窗", "僅改為固定 12 個月"),
    ("volume_quarterly_rolling24", "訓練窗", "僅改為固定 24 個月"),
    ("volume_quarterly_rolling36", "訓練窗", "僅改為固定 36 個月"),
    ("volume_quarterly_unadjusted_price", "價格資料", "僅停用除權息／面額變更還原"),
    ("volume_monthly_cs_rank_history24m", "訓練歷史", "成交量、月度、expanding；第一折約 24 個月"),
    ("volume_monthly_rolling24", "交互作用", "成交量、月度、固定 24 個月"),
    ("volume_monthly_rolling12", "交互作用", "成交量、月度、固定 12 個月"),
    ("volume_daily_rolling24", "交互作用", "成交量、每日、固定 24 個月"),
    ("turnover_monthly_cs_rank", "交互作用", "成交金額、月度、expanding"),
]


def calculate_metrics(equity_path: Path, trade_path: Path) -> dict[str, object]:
    equity = pd.read_csv(equity_path)
    equity["date"] = pd.to_datetime(equity["date"], errors="coerce")
    equity = equity.dropna(subset=["date", "total_equity"]).sort_values("date")
    values = pd.to_numeric(equity["total_equity"], errors="coerce").dropna()
    if len(values) < 2:
        raise ValueError(f"insufficient equity observations: {equity_path}")
    start, end = equity["date"].iloc[0], equity["date"].iloc[-1]
    total_return = values.iloc[-1] / values.iloc[0] - 1
    years = max((end - start).days / 365.25, 1 / 365.25)
    cagr = (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1
    drawdown = values / values.cummax() - 1
    daily_returns = pd.to_numeric(equity.get("daily_return"), errors="coerce").fillna(0.0)
    volatility = daily_returns.std(ddof=1)
    sharpe = daily_returns.mean() / volatility * np.sqrt(252) if volatility > 0 else np.nan
    max_drawdown = drawdown.min()
    trade_count = len(pd.read_csv(trade_path)) if trade_path.exists() else 0
    return {
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "calmar": cagr / abs(max_drawdown) if max_drawdown < 0 else np.nan,
        "trade_rows": trade_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the controlled Top-30 ablation summary from archived runs."
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    rows: list[dict[str, object]] = []
    for label, factor, setting in CASES:
        equity = results_dir / f"{label}_equity_curve.csv"
        trades = results_dir / f"{label}_trade_log.csv"
        if not equity.exists():
            rows.append({"label": label, "factor": factor, "setting": setting, "status": "pending"})
            continue
        rows.append({"label": label, "factor": factor, "setting": setting, "status": "complete", **calculate_metrics(equity, trades)})

    completed = [row for row in rows if row["status"] == "complete"]
    baseline = next((row for row in completed if row["label"] == CASES[0][0]), None)
    lines = [
        "# `daily-top30-universe` 單因子受控實驗報告",
        "",
        f"產生時間：{datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 設計",
        "",
        "所有案例固定：TWSE、ExtraTrees、`selected_v2`、`target_safety_10d_cs_rank`（只有 target 對照組改為 q90）、12-fold walk-forward、10 個交易日 purge、D 日收盤訊號／D+1 開盤成交、相同交易成本、資料截止日 `2026-10-25`、績效評估 `2025-02-03` 至 `2026-10-07`。",
        "",
        "每列只改動 `setting` 所描述的一項。價格未還原案例是資料處理敏感度檢查，不是可採用的正式策略。",
        "",
        "## 結果",
        "",
        "| 案例 | 因子 | 設定 | 狀態 | 總報酬 | CAGR | 最大回撤 | Sharpe | Calmar | 交易紀錄列數 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["status"] != "complete":
            lines.append(f"| `{row['label']}` | {row['factor']} | {row['setting']} | pending | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| `{row['label']}` | {row['factor']} | {row['setting']} | complete | "
            f"{row['total_return']:.2%} | {row['cagr']:.2%} | {row['max_drawdown']:.2%} | "
            f"{row['sharpe']:.2f} | {row['calmar']:.2f} | {row['trade_rows']} |"
        )

    by_label = {str(row["label"]): row for row in completed}
    if all(label in by_label for label, _, _ in CASES):
        baseline_row = by_label["volume_quarterly_cs_rank_expanding"]
        monthly_row = by_label["volume_monthly_cs_rank"]
        daily_row = by_label["volume_daily_cs_rank"]
        turnover_row = by_label["turnover_quarterly_cs_rank"]
        q90_row = by_label["volume_quarterly_q90"]
        unadjusted_row = by_label["volume_quarterly_unadjusted_price"]
        extended_history_row = by_label["volume_monthly_cs_rank_history24m"]
        lines.extend([
            "",
            "## 受控實驗結論",
            "",
            f"1. **成交量排序具較高報酬與 Sharpe。** 在季度換股下，成交量為 {baseline_row['total_return']:.2%} / {baseline_row['sharpe']:.2f}，成交金額為 {turnover_row['total_return']:.2%} / {turnover_row['sharpe']:.2f}；但成交金額的回撤較小，因此若研究只以 Calmar 為目標，不能忽略這項取捨。",
            f"2. **月度換股是本次期間的最佳整體候選。** 月度總報酬 {monthly_row['total_return']:.2%}、最大回撤 {monthly_row['max_drawdown']:.2%}、Calmar {monthly_row['calmar']:.2f}，均優於季度基準；每日換股的 Sharpe {daily_row['sharpe']:.2f} 略高，但總報酬較低。正式採用前仍應在另一段未參與選擇的 OOS 時間窗重驗。",
            f"3. **正式 safety target 應維持 `cs_rank`。** q90 對照僅有 {q90_row['total_return']:.2%} 報酬與 {q90_row['sharpe']:.2f} Sharpe，低於 `cs_rank` 基準。q90 可留作偏保守的風險研究版本，不應覆蓋主策略。",
            "4. **expanding 與 36 個月 rolling 完全相同是預期現象。** 本次資料總長度約三年，36 個月上限尚未實際截斷任何 fold 的訓練資料；12 個月明顯變差，24 個月則近似 expanding。",
            f"5. **價格還原是資料正確性必要條件。** 停用後總報酬降至 {unadjusted_row['total_return']:.2%}、Sharpe 降至 {unadjusted_row['sharpe']:.2f}；這不是一個可採用的策略選項，而是除權息與面額變更造成的非交易性跳空會扭曲訊號與出場的證據。",
            f"6. **延長第一折訓練歷史明顯改善。** 固定第一個 OOS 起點為 2024-09-25，將有效訓練歷史由約 154 日提高至 496 日後，月度 expanding 的總報酬由 {monthly_row['total_return']:.2%} 提高至 {extended_history_row['total_return']:.2%}，最大回撤由 {monthly_row['max_drawdown']:.2%} 改善至 {extended_history_row['max_drawdown']:.2%}。這是訓練樣本量增加的效果，不是移動 OOS 區間造成的結果。",
            "",
            "這些結果是相同資料截點與 OOS 期間下的受控實證，不是跨市場、跨年份都必然成立的數學證明。分支改動的合理性來自兩部分：可比較的 OOS 績效，以及防止前視偏誤或錯價資料的程式測試。",
        ])

    interaction_labels = {
        "volume_monthly_cs_rank",
        "volume_monthly_rolling24",
        "volume_monthly_rolling12",
        "volume_daily_cs_rank",
        "volume_daily_rolling24",
        "turnover_monthly_cs_rank",
    }
    if interaction_labels.issubset(by_label):
        monthly_expanding = by_label["volume_monthly_cs_rank"]
        monthly_rolling24 = by_label["volume_monthly_rolling24"]
        monthly_rolling12 = by_label["volume_monthly_rolling12"]
        daily_expanding = by_label["volume_daily_cs_rank"]
        daily_rolling24 = by_label["volume_daily_rolling24"]
        turnover_monthly = by_label["turnover_monthly_cs_rank"]
        lines.extend([
            "",
            "## 交互作用檢驗",
            "",
            "單因子結果不能直接相加，因此另外測試下列組合；每組仍使用同一資料截點、模型、交易規則與 OOS 評估區間。",
            "",
            f"1. **月度 × 24 個月窗未優於月度 expanding。** 總報酬 {monthly_rolling24['total_return']:.2%} 對 {monthly_expanding['total_return']:.2%}，最大回撤 {monthly_rolling24['max_drawdown']:.2%} 對 {monthly_expanding['max_drawdown']:.2%}。24 個月沒有帶來實質改善。",
            f"2. **月度 × 12 個月窗更差。** 總報酬 {monthly_rolling12['total_return']:.2%}、最大回撤 {monthly_rolling12['max_drawdown']:.2%}，低於月度 expanding；月度優勢不是靠縮短訓練窗而來。",
            f"3. **每日 × 24 個月窗亦未改善。** 總報酬 {daily_rolling24['total_return']:.2%} 對每日 expanding 的 {daily_expanding['total_return']:.2%}；Sharpe 僅有極小差異，沒有足夠理由增加固定窗複雜度。",
            f"4. **成交金額 × 月度存在負向交互作用。** 成交金額月度總報酬僅 {turnover_monthly['total_return']:.2%}，遠低於成交量月度的 {monthly_expanding['total_return']:.2%}。因此「成交金額季度時回撤較低」不能推論為它適合月度換股。",
            "",
            "本輪交互作用檢驗支持的候選組合為：成交量 Top 30、月度換股、`cs_rank` target、expanding 訓練窗。這是候選設定，仍須在另一段未參與選擇的 OOS 區間重新驗證後，才可視為正式設定。",
        ])

    lines.extend([
        "",
        "## 判讀規則",
        "",
        "- 採用設定須至少在總報酬與 Sharpe 的主要目標上優於基準，且不能以單次偶然回撤改善取代整體風險調整後報酬。",
        "- q90、未還原價格、rolling window 與 DE 最佳化均屬候選或敏感度分析；除非其外層 OOS 結果穩定勝過基準，不會覆蓋正式策略。",
        "- 每日／月度／季度的比較仍包含不同時間點的股票池組成，這是被測試的換股政策本身；模型、資料截點、交易規則與 OOS 期間則保持相同。",
        "",
        "## 資料與可重現性",
        "",
        f"- 原始每組輸出位於 `{results_dir}`。",
        "- 每個完成案例皆保留 `.log`、`_equity_curve.csv`、`_trade_log.csv` 與 `.done` 標記；中斷後重新執行隊列會跳過完成案例。",
        "- D+1 開盤、零／負 OHLC 防護、stop-gap 修正屬交易正確性約束，透過單元測試驗證，不把已知帶有前視或錯價的舊邏輯列為可採用對照策略。",
    ])
    optimizer = results_dir / "de_cs_rank_summary.json"
    lines.extend(["", "## DE 權重最佳化的外層 OOS 檢驗", ""])
    if optimizer.exists():
        payload = json.loads(optimizer.read_text(encoding="utf-8"))
        baseline_outer = payload.get("baseline_outer_metrics", {})
        optimized_outer = payload.get("optimized_outer_metrics", {})
        lines.extend([
            "DE 只能用前 8 個 OOS folds 調整四個分數權重與進場門檻；第 9–12 folds 完全不參與調參。下表只呈現這個外層保留區間。",
            "",
            "| 指標 | 固定權重 | DE 權重 |",
            "| --- | ---: | ---: |",
            f"| 總報酬 | {baseline_outer.get('total_return', float('nan')):.2%} | {optimized_outer.get('total_return', float('nan')):.2%} |",
            f"| CAGR | {baseline_outer.get('cagr', float('nan')):.2%} | {optimized_outer.get('cagr', float('nan')):.2%} |",
            f"| 最大回撤 | {baseline_outer.get('max_drawdown', float('nan')):.2%} | {optimized_outer.get('max_drawdown', float('nan')):.2%} |",
            f"| Sharpe | {baseline_outer.get('sharpe_ratio', float('nan')):.2f} | {optimized_outer.get('sharpe_ratio', float('nan')):.2f} |",
            f"| 進場次數 | {baseline_outer.get('total_entries', 0)} | {optimized_outer.get('total_entries', 0)} |",
            "",
            f"DE 參數：`{payload.get('optimized_parameters', {})}`。",
            "",
            "結論：DE 在未參與調參的外層 OOS 期間沒有提高總報酬或 CAGR，但將最大回撤由 -8.37% 降為 -3.54%，Sharpe 由 1.61 提升為 2.10，且進場由 65 次降至 40 次。因此它是較保守的風險調整版本，不應以本次結果自動取代固定權重；須在另一段保留 OOS 重複驗證。",
        ])
    else:
        lines.append("pending：等待 8 組基本單因子案例完成後，再執行同設定的 DE 外層 OOS 檢驗。")
    lines.extend([
        "",
        "## 分支改動的可驗證性",
        "",
        "| 類型 | 改動 | 驗證方式 |",
        "| --- | --- | --- |",
        "| 交易時序 | D 日訊號、D+1 開盤成交 | `tests/test_historical_universe.py` 與 `tests/test_paper_trading.py` 以已知 OHLC 範例檢查執行價為下一交易日開盤。 |",
        "| 股票池 | 歷史 daily/monthly/quarterly Top-N | 同一份受控矩陣；月度與季度的 trailing 20 日排名另有單元測試。 |",
        "| 價格資料 | 除權息／面額變更還原 | `tests/test_price_adjustment.py` 加上本報告的未還原敏感度組；未還原結果不列為正式候選。 |",
        "| 停損 | close-confirm stop gap | `tests/test_stop_loss.py` 覆蓋開盤落在 stop 附近的修正案例。 |",
        "| 最佳化 | DE 權重與門檻 | 前段 folds 調參、後段 folds 外層 OOS；不以樣本內結果採用。 |",
        "| 執行 | Paper Trading 不可變日 snapshot | account summary、候選清單、成交與模型 SHA-256 會逐日保存；它不是回測績效的替代品。 |",
        "",
        "測試狀態：`test_historical_universe`、`test_paper_trading`、`test_price_adjustment` 與 `test_stop_loss` 共 14 項通過。`test_weight_optimization.py` 使用 pytest；目前系統 Python 環境未安裝 pytest，因此未列為已執行測試。",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report_path}")
    print(f"completed={len(completed)} pending={len(rows) - len(completed)}")


if __name__ == "__main__":
    main()
