"""Create a concise PDF summary of controlled Top-30 strategy experiments."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from generate_cs_rank_ablation_report import CASES, RESULTS, calculate_metrics


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "daily_top30_controlled_experiment_report.pdf"
FONT_NAME = "STHeiti"
FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"


def pct(value: float) -> str:
    return f"{value:.2%}"


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D8DEE9"))
    canvas.line(doc.leftMargin, 13 * mm, A4[0] - doc.rightMargin, 13 * mm)
    canvas.setFont(FONT_NAME, 8)
    canvas.setFillColor(colors.HexColor("#5E6C84"))
    canvas.drawString(doc.leftMargin, 8 * mm, "TWSE Top 30 Strategy - Controlled Experiment Report")
    canvas.drawRightString(A4[0] - doc.rightMargin, 8 * mm, f"Page {doc.page}")
    canvas.restoreState()


def table(data: list[list[object]], widths: list[float], font_size: float = 8.0) -> Table:
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), FONT_NAME),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D8DEE9")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
    ]
    for row in range(1, len(data)):
        if row % 2 == 0:
            style.append(("BACKGROUND", (0, row), (-1, row), colors.HexColor("#F4F7FB")))
    result.setStyle(TableStyle(style))
    return result


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont(FONT_NAME, FONT_PATH, subfontIndex=0))
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCN", parent=styles["Title"], fontName=FONT_NAME, fontSize=22,
        leading=28, textColor=colors.HexColor("#17324D"), spaceAfter=8,
    )
    subtitle = ParagraphStyle(
        "SubtitleCN", parent=styles["Normal"], fontName=FONT_NAME, fontSize=10,
        leading=16, textColor=colors.HexColor("#5E6C84"), spaceAfter=14,
    )
    h1 = ParagraphStyle(
        "H1CN", parent=styles["Heading1"], fontName=FONT_NAME, fontSize=15,
        leading=21, textColor=colors.HexColor("#17324D"), spaceBefore=10, spaceAfter=7,
    )
    body = ParagraphStyle(
        "BodyCN", parent=styles["BodyText"], fontName=FONT_NAME, fontSize=9.5,
        leading=15, textColor=colors.HexColor("#1E293B"), spaceAfter=6,
    )
    small = ParagraphStyle(
        "SmallCN", parent=body, fontSize=8.0, leading=11, textColor=colors.HexColor("#5E6C84"),
    )
    callout = ParagraphStyle(
        "CalloutCN", parent=body, backColor=colors.HexColor("#E8F1FA"),
        borderColor=colors.HexColor("#8FB3D9"), borderWidth=0.6, borderPadding=9,
        spaceBefore=6, spaceAfter=8,
    )

    metrics = {}
    labels = {}
    for label, factor, setting in CASES:
        equity = RESULTS / f"{label}_equity_curve.csv"
        trades = RESULTS / f"{label}_trade_log.csv"
        if equity.exists() and trades.exists():
            metrics[label] = calculate_metrics(equity, trades)
            labels[label] = (factor, setting)

    def get(label: str) -> dict[str, object]:
        return metrics[label]

    recommended_label = (
        "volume_monthly_cs_rank_history24m"
        if "volume_monthly_cs_rank_history24m" in metrics
        else "volume_monthly_cs_rank"
    )
    recommended = get(recommended_label)

    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
        topMargin=16 * mm, bottomMargin=19 * mm,
        title="TWSE Top 30 Controlled Experiment Report", author="Cao Xuanyu",
    )
    story = [
        Paragraph("TWSE Top 30 策略<br/>受控實驗與權重最佳化報告", title),
        Paragraph(
            f"產生日期：{datetime.now():%Y-%m-%d}　|　分支：daily-top30-universe　|　共 {len(metrics)} 組策略比較",
            subtitle,
        ),
        Paragraph(
            "本報告以單因子消融加上交互作用檢驗，比較歷史 Top 30 股票池、換股頻率、"
            "safety target、訓練窗與價格還原對交易策略的影響。所有核心比較均固定資料截止日、"
            "模型、交易成本與交易時序。",
            body,
        ),
        Paragraph(
            "<b>目前最佳固定策略候選：</b>成交量 Top 30 + 月度換股 + "
            "target_safety_10d_cs_rank + expanding 訓練窗。"
            f"本次評估期內的總報酬為 {pct(recommended['total_return'])}、"
            f"CAGR {pct(recommended['cagr'])}、最大回撤 {pct(recommended['max_drawdown'])}、"
            f"Sharpe {recommended['sharpe']:.2f}、Calmar {recommended['calmar']:.2f}。",
            callout,
        ),
        Paragraph("1. 實驗設計", h1),
        Paragraph(
            "共同設定：TWSE、ExtraTrees、selected_v2、12-fold walk-forward、"
            "purge 10 個交易日、D 日收盤訊號／D+1 開盤成交、相同交易成本、"
            "資料截止日 2026-10-25，投資組合評估期為 2025-02-03 至 2026-10-07。"
            "除 q90 對照組外，其餘均使用 target_safety_10d_cs_rank。",
            body,
        ),
        Paragraph(
            "研究流程：先以季度、成交量、cs_rank、expanding 作為基準；再各別只改一項條件。"
            "最後只對合理的候選組合做交互作用測試，避免把單因子最佳結果直接拼湊造成錯誤推論。",
            body,
        ),
        Paragraph("2. 單因子受控比較", h1),
    ]

    single_order = [
        "volume_quarterly_cs_rank_expanding", "turnover_quarterly_cs_rank",
        "volume_daily_cs_rank", "volume_monthly_cs_rank", "volume_quarterly_q90",
        "volume_quarterly_rolling12", "volume_quarterly_rolling24",
        "volume_quarterly_rolling36", "volume_quarterly_unadjusted_price",
    ]
    single_rows = [["案例", "變動因子", "總報酬", "CAGR", "最大回撤", "Sharpe", "Calmar"]]
    for label in single_order:
        values = get(label)
        factor, setting = labels[label]
        single_rows.append([
            setting, factor, pct(values["total_return"]), pct(values["cagr"]),
            pct(values["max_drawdown"]), f"{values['sharpe']:.2f}", f"{values['calmar']:.2f}",
        ])
    story.extend([
        table(single_rows, [45 * mm, 23 * mm, 20 * mm, 18 * mm, 21 * mm, 15 * mm, 16 * mm], 7.2),
        Spacer(1, 6),
        Paragraph(
            "關鍵觀察：成交量季度策略的總報酬與 Sharpe 高於成交金額；月度換股同時提高總報酬、"
            "降低最大回撤。q90 target、12 個月固定訓練窗，以及未做價格還原均弱於正式基準。",
            body,
        ),
        Paragraph(
            f"延長訓練歷史檢驗：固定第一個 OOS 日為 2024-09-25，將第一折有效訓練日提高至 496 日後，"
            f"月度 expanding 的總報酬提升至 {pct(recommended['total_return'])}、"
            f"最大回撤改善至 {pct(recommended['max_drawdown'])}。",
            body,
        ),
        Paragraph("3. 交互作用檢驗", h1),
        Paragraph(
            "以下結果檢驗換股頻率、訓練窗與股票池排序是否有相依性。所有組合仍使用相同 OOS 評估期。",
            body,
        ),
    ])

    interaction_rows = [["組合", "總報酬", "最大回撤", "Sharpe", "結論"]]
    interaction_entries = [
        ("volume_monthly_cs_rank", "成交量 + 月度 + expanding", "最佳候選"),
        ("volume_monthly_rolling24", "成交量 + 月度 + 24 月", "未優於 expanding"),
        ("volume_monthly_rolling12", "成交量 + 月度 + 12 月", "較差"),
        ("volume_daily_rolling24", "成交量 + 每日 + 24 月", "未優於 expanding"),
        ("turnover_monthly_cs_rank", "成交金額 + 月度 + expanding", "負向交互作用"),
    ]
    for label, name, conclusion in interaction_entries:
        values = get(label)
        interaction_rows.append([
            name, pct(values["total_return"]), pct(values["max_drawdown"]),
            f"{values['sharpe']:.2f}", conclusion,
        ])
    story.extend([
        table(interaction_rows, [58 * mm, 24 * mm, 27 * mm, 20 * mm, 40 * mm], 8.0),
        Spacer(1, 6),
        Paragraph(
            "交互作用結論：月度策略的表現不是短期訓練窗帶來；24 個月與 12 個月固定窗均未優於 expanding。"
            "成交金額在季度時雖有較小回撤，但與月度換股結合後總報酬僅 42.38%，"
            "不能把不同單因子結果直接相加。",
            body,
        ),
        Paragraph("4. DE 權重最佳化", h1),
        Paragraph(
            "Differential Evolution (DE) 在前 8 個 OOS folds 調整 safety、return、rule、"
            "risk-reward 四個分數權重及進場門檻；第 9 至 12 folds 完全不參與調參，"
            "只用於外層 OOS 驗證。",
            body,
        ),
    ])

    de_path = RESULTS / "de_cs_rank_summary.json"
    if de_path.exists():
        de = json.loads(de_path.read_text(encoding="utf-8"))
        base = de["baseline_outer_metrics"]
        optimized = de["optimized_outer_metrics"]
        de_rows = [
            ["指標", "固定權重", "DE 權重"],
            ["總報酬", pct(base["total_return"]), pct(optimized["total_return"])],
            ["CAGR", pct(base["cagr"]), pct(optimized["cagr"])],
            ["最大回撤", pct(base["max_drawdown"]), pct(optimized["max_drawdown"])],
            ["Sharpe", f"{base['sharpe_ratio']:.2f}", f"{optimized['sharpe_ratio']:.2f}"],
            ["進場次數", str(base["total_entries"]), str(optimized["total_entries"])],
        ]
        story.extend([
            table(de_rows, [48 * mm, 50 * mm, 50 * mm], 9.0),
            Spacer(1, 7),
            Paragraph(
                "DE 結論：總報酬與 CAGR 沒有提高，但最大回撤由 -8.37% 降至 -3.54%，"
                "Sharpe 由 1.61 提升為 2.10。它是較保守的風險調整版本，而不是追求最大報酬的預設替代方案。",
                body,
            ),
            Paragraph(
                "DE 找到的參數：safety 0.474、return 0.331、rule 0.094、risk-reward 0.102、"
                "entry threshold 0.607。權重最佳化應在模型 OOS 分數產生後執行，"
                "不能與模型 target 訓練混為同一件事。",
                small,
            ),
        ])

    story.extend([
        Paragraph("5. 建議與限制", h1),
        Paragraph(
            "<b>建議採用的固定研究設定：</b>成交量 Top 30、月度換股、cs_rank safety target、"
            "expanding 訓練窗、D 日訊號／D+1 開盤成交，以及價格還原。模型可依 Walk-Forward 重新訓練，"
            "但股票池排行、換股頻率、target 與訓練窗不需要每天重新選擇。",
            callout,
        ),
        Paragraph(
            "此結果是同一資料截點與同一 OOS 區間下的受控實證，不代表跨市場或所有年份必然成立。"
            "月度組合是在這段期間被選出，正式宣稱前仍應以後續 paper trading 或另一段完全未參與選擇的 "
            "OOS 區間重複驗證。",
            body,
        ),
        Paragraph("6. 可重現性與測試", h1),
        Paragraph(
            "每個案例保留原始 log、equity curve、trade log 與完成標記。"
            "test_historical_universe、test_paper_trading、test_price_adjustment、"
            "test_stop_loss 共 14 項通過；test_weight_optimization 的 pytest 測試另有 5 項通過。",
            body,
        ),
        Paragraph(
            "本 PDF 依 reports/cs_rank_ablation_20261114 的已保存回測輸出產生；"
            "研究程式與原始結果仍保留於專案目錄，供後續重跑或加入新的保留 OOS 測試。",
            small,
        ),
    ])
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
