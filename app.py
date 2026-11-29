from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline_monte_carlo import DEFAULT_MDD_THRESHOLD_PERCENT, INFERENCE_BLOCK_SIZE, PAIRED_EQUITY_COLUMNS


BASE_DIR = Path(__file__).resolve().parent
PIPELINE_SCRIPT = BASE_DIR / "Pipeline_clean.py"
MONTE_CARLO_SCRIPT = BASE_DIR / "pipeline_monte_carlo.py"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
PAGE_TITLE = "台股投資決策支援系統"

ANALYSIS_TYPES = {"train": "多股票排名分析", "backtest": "回測分析"}


CORE_MODEL_SETTINGS = {
    "feature_set": "selected_v2",
    "model_type": "extra_trees",
    "model_profile": "medium",
    "target_col": "target_safety_10d_cs_rank",
    "diagnostic_scope": "common",
    "display_mode": "presentation",
}


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index)
    series = df[column]
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype(str).str.strip()
    pct_mask = text.str.endswith("%", na=False)
    cleaned = text.str.replace("%", "", regex=False).str.replace(",", "", regex=False)
    values = pd.to_numeric(cleaned, errors="coerce")
    values.loc[pct_mask] = values.loc[pct_mask] / 100.0
    return values


def date_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(pd.NaT, index=df.index)
    return pd.to_datetime(df[column], errors="coerce")


def to_float(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        if isinstance(value, str):
            text = value.strip().replace(",", "")
            if not text:
                return None
            if text.endswith("%"):
                return float(text[:-1]) / 100.0
            return float(text)
        return float(value)
    except (TypeError, ValueError):
        return None


def truthy_flag(value) -> bool:
    if isinstance(value, bool):
        return value
    number = to_float(value)
    if number is not None:
        return number != 0
    return str(value).strip().lower() in {"true", "1", "yes", "y", "veto", "blocked"}


def stock_display_label(df: pd.DataFrame) -> pd.Series:
    symbols = df["symbol"].astype(str) if "symbol" in df.columns else pd.Series("", index=df.index)
    if "stock_name" not in df.columns:
        return symbols
    names = df["stock_name"].fillna("").astype(str).str.strip()
    return pd.Series(np.where(names.ne(""), symbols + " " + names, symbols), index=df.index)


def prepare_final_decision_ranking(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for col in [
        "close",
        "combined_decision_score",
        "final_decision_score",
        "risk_reward_ratio",
        "practical_risk_reward_ratio",
    ]:
        if col in work.columns:
            work[col] = numeric_series(work, col)
    if "final_decision_score" in work.columns:
        return work.sort_values("final_decision_score", ascending=False, na_position="last")
    return work


def make_command(analysis_type: str, market: str, top_n: int) -> list[str]:
    return [
        sys.executable,
        str(PIPELINE_SCRIPT),
        "--mode",
        analysis_type,
        "--market",
        market,
        "--symbol",
        "ALL",
        "--top-n",
        str(top_n),
        "--feature-set",
        CORE_MODEL_SETTINGS["feature_set"],
        "--model-type",
        CORE_MODEL_SETTINGS["model_type"],
        "--model-profile",
        CORE_MODEL_SETTINGS["model_profile"],
        "--diagnostic-scope",
        CORE_MODEL_SETTINGS["diagnostic_scope"],
        "--display-mode",
        CORE_MODEL_SETTINGS["display_mode"],
        "--target-col",
        CORE_MODEL_SETTINGS["target_col"],
    ]


def init_run_state() -> None:
    defaults = {
        "model_process": None, "model_phase": None, "model_log": None, "last_status": "尚未執行",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def start_model_process(command: list[str], phase: str) -> bool:
    if st.session_state.model_process is not None:
        return False
    st.session_state.model_phase = phase
    try:
        log_dir = BASE_DIR / "logs"
        log_dir.mkdir(exist_ok=True)
        # A file lets the pipeline write output even when the browser is idle.
        with NamedTemporaryFile(dir=log_dir, prefix="dashboard_", suffix=".log", delete=False) as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                cwd=BASE_DIR, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            st.session_state.model_log = Path(log.name)
    except OSError:
        st.session_state.last_status = "執行失敗"
        return False

    st.session_state.model_process = process
    st.session_state.last_status = "執行中"
    return True


def backtest_equity_from_log(log_path: Path) -> Path | None:
    # The backtest report prints this line after writing its portfolio equity CSV.
    prefix = "每日淨值曲線已輸出："
    equity_path = None
    try:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                if line.startswith(prefix):
                    equity_path = (BASE_DIR / line.removeprefix(prefix).strip()).resolve()
    except OSError:
        return None
    if equity_path is not None and equity_path.parent == OUTPUT_DIR.resolve() and equity_path.is_file():
        return equity_path
    return None


def sync_process_state() -> bool:
    process = st.session_state.model_process
    if process is None or (returncode := process.poll()) is None:
        return False
    st.session_state.model_process = None
    if returncode != 0:
        st.session_state.last_status = "執行失敗"
    elif st.session_state.model_phase == "backtest":
        equity_path = backtest_equity_from_log(st.session_state.model_log)
        if equity_path is None:
            st.session_state.last_status = "回測沒有淨值結果"
        else:
            start_model_process([
                sys.executable, str(MONTE_CARLO_SCRIPT),
                "--equity-csv", str(equity_path),
                "--mdd-threshold-percent", str(DEFAULT_MDD_THRESHOLD_PERCENT),
                "--output-dir", str(OUTPUT_DIR),
            ], "monte_carlo")
    else:
        st.session_state.last_status = "執行成功"
    return True


def stop_model_process() -> None:
    process = st.session_state.model_process
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    st.session_state.last_status = "已停止"
    st.session_state.model_process = None


def prepare_equity_curve(equity_df: pd.DataFrame) -> pd.DataFrame:
    work = equity_df.copy()
    if "date" in work.columns:
        work["date"] = date_series(work, "date")
    for col in [
        "total_equity",
        "cash",
        "market_value",
        "portfolio_value",
        "daily_return",
        "exposure",
        "capital_usage",
        "num_positions",
        "taiex_equity",
        "top30_equity",
        "etf_0050_equity",
        "tsmc_equity",
    ]:
        if col in work.columns:
            work[col] = numeric_series(work, col)
    if "market_value" not in work.columns and "portfolio_value" in work.columns:
        work["market_value"] = work["portfolio_value"]
    if "total_equity" not in work.columns and {"cash", "market_value"}.issubset(work.columns):
        work["total_equity"] = work["cash"] + work["market_value"]
    if "daily_return" not in work.columns and "total_equity" in work.columns:
        work["daily_return"] = work["total_equity"].pct_change().fillna(0.0)
    if "capital_usage" not in work.columns and {"market_value", "total_equity"}.issubset(work.columns):
        work["capital_usage"] = work["market_value"] / work["total_equity"].replace(0, np.nan)
    if "total_equity" in work.columns:
        cumulative_max = work["total_equity"].cummax().replace(0, np.nan)
        work["drawdown"] = work["total_equity"] / cumulative_max - 1.0
    return work


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stMainBlockContainer {
            max-width: 1240px;
            padding-top: 3.5rem;
            padding-bottom: 4rem;
        }
        .dashboard-header {
            background: linear-gradient(115deg, #0b1b45 0%, #122e67 59%, #214886 100%);
            border-radius: 20px;
            padding: clamp(1.35rem, 4vw, 2.65rem);
            margin-bottom: .65rem;
            border-left: 6px solid #91b8ff;
        }
        .dashboard-header h1 {
            color: #f5f8ff;
            font-size: clamp(1.6rem, 4vw, 2.5rem);
            line-height: 1.25;
            margin: 0;
            padding: 0;
            letter-spacing: .045em;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: clamp(.15rem, 2vw, 1.35rem);
            border-bottom: 1px solid #dbe4f2;
        }
        .stTabs [data-baseweb="tab"] {
            padding: .65rem clamp(.4rem, 2vw, 1.15rem);
            color: #3f5170;
        }
        .stTabs [data-baseweb="tab"] p { font-weight: 700; }
        .stTabs [aria-selected="true"] { color: #154891; }
        [data-testid="stSidebar"] {
            background: linear-gradient(175deg, #edf3ff 0%, #f8faff 70%);
            border-right: 1px solid #dbe4f2;
        }
        [data-testid="stSidebar"] h2 {
            color: #11295d;
            font-size: 1.3rem;
            letter-spacing: .04em;
        }
        [data-testid="stSidebar"] [role="radiogroup"] {
            background: #fff;
            border: 1px solid #dbe4f2;
            border-radius: 12px;
            padding: .65rem .75rem;
        }
        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
            background: #193d81;
            border-color: #193d81;
            color: #fff;
        }
        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover:not(:disabled) {
            background: #254f99;
            border-color: #254f99;
        }
        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:disabled {
            opacity: .5;
        }
        .st-key-decision-detail {
            background: #f7faff;
            border-radius: 12px;
        }
        [data-testid="stMetric"] {
            background: #fff;
            border: 1px solid #d7e3e1;
            border-radius: 12px;
            padding: .85rem 1rem;
        }
        [data-testid="stMetricValue"] {
            color: #0d2930;
            font-size: clamp(1.12rem, 2.3vw, 1.65rem);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def read_result(path: Path, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"symbol": str})


def result_data(path: Path | None) -> pd.DataFrame:
    if path is not None:
        try:
            return read_result(path, path.stat().st_mtime_ns)
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            pass
    return pd.DataFrame()


def find_latest_file(
    *patterns: str,
    search_dirs: tuple[Path, ...] = (OUTPUT_DIR,),
) -> Path | None:
    candidates = (
        path for root in search_dirs for pattern in patterns for path in root.glob(pattern)
        if path.is_file()
    )
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name), default=None)


def format_number(value, digits: int = 2) -> str:
    number = to_float(value)
    return f"{number:,.{digits}f}" if number is not None and np.isfinite(number) else "—"


def format_pct(value) -> str:
    number = to_float(value)
    return f"{number:.2%}" if number is not None and np.isfinite(number) else "—"


def chart(fig: go.Figure, key: str, height: int = 320) -> None:
    has_legend = fig.layout.showlegend is not False and any(trace.showlegend is not False for trace in fig.data)
    fig.update_layout(
        height=height + (68 if has_legend else 0),
        margin=dict(l=12, r=12, t=16, b=100 if has_legend else 12),
        colorway=["#08796f", "#466ba2", "#a76a2f", "#8263a3"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if has_legend:
        fig.update_layout(legend=dict(
            orientation="h", x=.5, xanchor="center",
            y=.015, yanchor="bottom", yref="container", title_text="",
        ))
    fig.update_yaxes(gridcolor="#e0e9e7")
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


def metric_cards(items: list[tuple[str, str, str]]) -> None:
    for column, (label, value, help_text) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=help_text)


def summary_table(data: pd.DataFrame, labels: dict[str, str]) -> None:
    columns = [column for column in labels if column in data.columns]
    if columns and not data.empty:
        st.dataframe(data[columns].rename(columns=labels), hide_index=True)


def date_range(dates: pd.Series) -> str:
    dates = dates.dropna()
    if dates.empty:
        return "日期未提供"
    start, end = dates.min(), dates.max()
    return f"{start:%Y-%m-%d}" if start == end else f"{start:%Y-%m-%d} ～ {end:%Y-%m-%d}"


def first_text(row: pd.Series, *columns: str) -> str:
    for column in columns:
        value = row.get(column)
        if pd.notna(value) and str(value).strip():
            return str(value).strip()
    return ""


def render_decision(row: pd.Series, stock_label: str) -> None:
    st.subheader(stock_label)
    market = first_text(row, "market")
    market = {"TWSE": "上市", "TPEX": "上櫃"}.get(market, market)
    row_date = date_range(pd.to_datetime(pd.Series([row.get("date")]), errors="coerce"))
    st.caption("　·　".join(part for part in (row_date, market) if part))
    label = first_text(row, "final_decision_label")
    action = first_text(row, "decision_action", "suggested_action_text")
    advice = "\n\n".join(dict.fromkeys(text for text in (label, action) if text))
    if advice:
        st.info(advice)
    metric_cards([
        ("收盤價", format_number(row.get("close")), "資料日期的收盤價"),
        ("決策分數", format_number(row.get("final_decision_score"), 3), "模型與風險條件綜合評分"),
        ("安全分數", format_number(row.get("safety_score"), 3), "模型的相對風險排序分數"),
    ])
    veto = first_text(row, "trade_veto_reason")
    if truthy_flag(row.get("trade_veto_flag")) and veto:
        st.warning(veto)

    if truthy_flag(row.get("entry_plan_override")):
        plan_title = "回測支撐進場計畫"
        prices = [
            ("參考進場價", "support_entry_price"), ("停損價", "entry_stop_loss_price"),
            ("第一停利價", "entry_take_profit_1"), ("第二停利價", "entry_take_profit_2"),
        ]
        ratios = [("停損幅度", "entry_stop_loss_pct", format_pct), ("第一報酬風險比", "entry_rr_1", format_number),
                  ("第二報酬風險比", "entry_rr_2", format_number)]
    else:
        plan_title = "交易計畫"
        prices = [
            ("參考進場價", "entry_price"), ("停損價", "stop_loss_price_adjusted"), ("停利價", "take_profit_price"),
        ]
        ratios = [("停損幅度", "stop_loss_pct", format_pct), ("報酬風險比", "risk_reward_ratio", format_number)]
    details = [(name, column, format_number) for name, column in prices] + ratios
    details.append(("建議倉位", "suggested_position_pct", format_pct))
    values = [{"項目": name, "數值": formatter(row.get(column))} for name, column, formatter in details]
    if any(item["數值"] != "—" for item in values):
        st.markdown(f"#### {plan_title}")
        st.dataframe(pd.DataFrame(values), hide_index=True)


def render_decision_page() -> None:
    st.header("決策建議")
    ranking = result_data(find_latest_file("*_ranking.csv"))
    if "symbol" in ranking:
        ranking = ranking.dropna(subset=["symbol"])
        ranking = ranking.loc[ranking["symbol"].str.strip().ne("")]
    if ranking.empty or "symbol" not in ranking:
        st.info("目前沒有決策結果。可從側邊欄執行分析。")
        return

    ranking = prepare_final_decision_ranking(ranking).drop_duplicates("symbol").set_index("symbol", drop=False)
    ranking["股票"] = stock_display_label(ranking).to_numpy()
    ranking["排名"] = np.arange(1, len(ranking) + 1)
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        st.subheader("候選排行")
        ranked_date = date_range(date_series(ranking, "date"))
        st.caption(f"{ranked_date}　·　{len(ranking):,} 檔股票")
        summary_table(ranking, {
            "排名": "排名", "股票": "股票", "final_decision_label": "模型判斷",
            "final_decision_score": "決策分數", "close": "收盤價",
        })
    with right, st.container(border=True, key="decision-detail"):
        selected = st.selectbox(
            "查看股票", ranking.index.tolist(), format_func=ranking["股票"].get, key="decision_stock",
        )
        render_decision(ranking.loc[selected], ranking.at[selected, "股票"])


VALIDATION_LABELS = {
    "mae": "平均絕對誤差（MAE）",
    "baseline_mae": "基準 MAE",
    "rmse": "均方根誤差（RMSE）",
    "baseline_rmse": "基準 RMSE",
    "r2": "決定係數（R²）",
    "spearman_corr": "排序相關（Spearman）",
    "ranking_baseline_spearman_corr": "基準排序相關",
    "top5_lift": "前五名分數提升",
    "top10_lift": "前十名分數提升",
    "long_short_spread": "前後組分數差",
}


def render_validation() -> None:
    validation = result_data(find_latest_file("*_walk_forward_validation.csv", "*validation*.csv"))
    available = [key for key in VALIDATION_LABELS if numeric_series(validation, key).notna().any()]
    if not available:
        st.info("目前沒有可顯示的模型驗證結果。")
        return

    means = {key: numeric_series(validation, key).mean() for key in available}
    dates = pd.concat([date_series(validation, "test_start_date"), date_series(validation, "test_end_date")])
    st.subheader("模型可信度與排序表現")
    st.caption(f"樣本外驗證　·　{date_range(dates)}　·　{len(validation)} 個測試區間")
    metric_cards([
        ("平均絕對誤差", format_number(means.get("mae"), 3), "模型預測與實際目標分數的平均差距，越低越好。"),
        ("排序相關", format_number(means.get("spearman_corr"), 3), "模型排序與實際排序的 Spearman 相關係數，越高越一致。"),
        ("前五名分數提升", format_number(means.get("top5_lift"), 3), "模型前五名的實際目標分數與全體平均的差。"),
    ])

    rank_columns = {
        key: VALIDATION_LABELS[key] for key in ("spearman_corr", "ranking_baseline_spearman_corr") if key in available
    }
    if rank_columns:
        fold_labels = validation["fold"].astype(str) if "fold" in validation else validation.index.astype(str)
        trend = pd.DataFrame({"測試區間": fold_labels})
        for key, label in rank_columns.items():
            trend[label] = numeric_series(validation, key)
        chart(px.line(trend, x="測試區間", y=list(rank_columns.values()), markers=True,
                      labels={"value": "排序相關", "variable": "序列"}), "validation_trend")

    with st.expander("查看驗證統計"):
        st.dataframe(pd.DataFrame({
            "指標": [VALIDATION_LABELS[key] for key in available],
            "各期平均": [format_number(means[key], 4) for key in available],
        }), hide_index=True)
        summary_table(validation.assign(**validation[available].apply(pd.to_numeric, errors="coerce").round(4)), {
            "fold": "測試區間", "test_start_date": "測試起日", "test_end_date": "測試迄日",
            "test_rows": "測試筆數", **VALIDATION_LABELS,
        })


SIMULATION_PREFIX = "monte_carlo_block_bootstrap_"
STRATEGY_NAME = "系統策略"
BENCHMARK_NAMES = {
    "etf_0050": "0050 買進持有",
    "taiex": "TAIEX 加權指數",
    "top30_equal_weight": "Top 30 等權買進持有",
    "tsmc_2330": "台積電買進持有",
}
RELATIVE_BENCHMARKS = ("etf_0050", "taiex", "top30_equal_weight")
SIMULATION_METRICS = {
    "total_return": "累積報酬",
    "cagr": "年化報酬 CAGR",
    "max_drawdown": "最大回撤 MDD",
    "sharpe_ratio": "Sharpe ratio",
    "calmar_ratio": "卡瑪比率",
    "final_equity": "期末資產",
}
RETURN_METRICS = {"total_return", "cagr", "max_drawdown"}


def simulation_value(metric: str, value) -> str:
    if metric in RETURN_METRICS:
        return format_pct(value)
    return format_number(value, 0 if metric == "final_equity" else 2)


def render_benchmark_inference(work: pd.DataFrame) -> None:
    if work.empty or not {"benchmark", "metric"}.issubset(work.columns):
        return
    work = work.copy()
    work["比較基準"] = work["benchmark"].map(BENCHMARK_NAMES).fillna(work["benchmark"])
    work["指標"] = work["metric"].map(SIMULATION_METRICS).fillna(work["metric"])
    differences = {
        "historical_difference": "回測差距", "difference_p025": "模擬差距第 2.5 百分位",
        "difference_p975": "模擬差距第 97.5 百分位",
    }
    for source, label in differences.items():
        if source in work:
            work[label] = [simulation_value(metric, value) for metric, value in zip(work["metric"], work[source])]
    for column in ("p_value_one_sided", "p_value_holm"):
        if column in work:
            work[column] = numeric_series(work, column).round(4)
    with st.expander("查看基準比較與統計檢定"):
        st.caption("差距為系統策略減去基準。若有多項比較，可參考 Holm 校正後的 p 值。")
        summary_table(work, {
            "比較基準": "比較基準", "指標": "指標",
            **{label: label for label in differences.values()},
            "p_value_one_sided": "單尾 p 值", "p_value_holm": "Holm 校正 p 值",
            "decision_holm": "檢定結果",
        })


def render_paired_simulation(suffix: str) -> None:
    risks, relative, inference = (
        result_data(OUTPUT_DIR / f"{SIMULATION_PREFIX}{report}_{suffix}")
        for report in ("paired_risk_summary", "relative_performance", "benchmark_inference")
    )
    blocks = pd.concat([numeric_series(frame, "block_size") for frame in (risks, relative, inference)]).dropna()
    blocks = blocks.loc[np.isfinite(blocks) & blocks.gt(0)]
    st.markdown("#### 配對模擬風險機率")
    if blocks.empty:
        st.info("這個模擬批次尚無配對模擬結果。")
        return

    block_size = INFERENCE_BLOCK_SIZE if blocks.eq(INFERENCE_BLOCK_SIZE).any() else int(blocks.min())
    st.caption(f"配對模擬區塊長度為 {block_size} 個交易日。")
    portfolio_names = {"strategy": STRATEGY_NAME, **BENCHMARK_NAMES}
    risks = risks.loc[numeric_series(risks, "block_size").eq(block_size)].copy()
    if not risks.empty and "portfolio" in risks:
        threshold = numeric_series(risks, "mdd_threshold").dropna()
        threshold_label = (
            f"{SIMULATION_METRICS['max_drawdown']}<br>超過 {format_pct(abs(threshold.iloc[0]))}"
            if not threshold.empty else f"{SIMULATION_METRICS['max_drawdown']}<br>超過門檻"
        )
        risks["組合"] = risks["portfolio"].map(portfolio_names)
        risk_data = pd.DataFrame({
            "組合": risks["組合"],
            threshold_label: numeric_series(risks, "prob_mdd_worse_than_threshold"),
            "總報酬低於 0%": numeric_series(risks, "prob_total_return_below_zero"),
        }).dropna(subset=["組合"])
        risk_data = risk_data.melt(id_vars="組合", var_name="風險事件", value_name="模擬機率").dropna()
    else:
        risk_data = pd.DataFrame()
    if risk_data.empty:
        st.info("這個模擬批次尚無配對風險機率。")
    else:
        fig = px.bar(
            risk_data, x="風險事件", y="模擬機率", color="組合", barmode="group",
            category_orders={"組合": list(portfolio_names.values())},
        )
        fig.update_traces(hovertemplate="%{y:.2%}")
        fig.update_layout(hovermode="x unified")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        chart(fig, "monte_carlo_paired_risks", height=360)

    st.markdown("#### 模擬相對績效")
    relative = relative.loc[numeric_series(relative, "block_size").eq(block_size)]
    if "benchmark" in relative:
        relative = relative.loc[relative["benchmark"].isin(RELATIVE_BENCHMARKS)]
    if relative.empty or "benchmark" not in relative:
        st.info("這個模擬批次尚無相對績效。")
    else:
        relative = relative.drop_duplicates("benchmark").set_index("benchmark").reindex(RELATIVE_BENCHMARKS)
        columns = {
            "total_return_win_probability": "策略總報酬較高的比例",
            "cagr_win_probability": "策略 CAGR 較高的比例",
            "max_drawdown_win_probability": "策略 MDD 較小的比例",
            "sharpe_ratio_win_probability": "策略 Sharpe ratio 較高的比例",
        }
        table = pd.DataFrame({"比較基準": [BENCHMARK_NAMES[key] for key in relative.index]}, index=relative.index)
        for key, label in columns.items():
            table[label] = numeric_series(relative, key).map(format_pct)
        st.dataframe(table, hide_index=True)

    render_benchmark_inference(inference.loc[numeric_series(inference, "block_size").eq(block_size)])


def render_monte_carlo() -> None:
    st.subheader("蒙地卡羅模擬")
    path = find_latest_file(f"{SIMULATION_PREFIX}summary_*.csv")
    summary = result_data(path)
    blocks = numeric_series(summary, "block_size")
    choices = sorted({int(size) for size in blocks.dropna() if np.isfinite(size) and size > 0})
    if not choices:
        st.info("目前沒有蒙地卡羅模擬結果。")
        return

    suffix = path.name.removeprefix(f"{SIMULATION_PREFIX}summary_")
    batch_date = pd.to_datetime(suffix.removesuffix(".csv"), format="%Y%m%d_%H%M%S", errors="coerce")
    if pd.notna(batch_date):
        st.caption(f"模擬批次日期 {batch_date:%Y-%m-%d}")
    block_size = st.selectbox(
        "重抽樣區塊長度", choices, index=choices.index(20) if 20 in choices else 0,
        format_func=lambda size: f"{size} 個交易日", key="monte_carlo_block",
        help="每次抽取一段連續的歷史日報酬，並把多段報酬拼接成一條模擬路徑。",
    )
    row = summary.loc[blocks.eq(block_size)].iloc[0]
    threshold = to_float(row.get("mdd_threshold"))
    risk_label = f"回撤深於 {format_pct(threshold)} 的比例" if threshold is not None else "超過回撤門檻的比例"
    metric_cards([
        ("模擬次數", format_number(row.get("n_simulations"), 0), "此區塊長度產生的模擬路徑數。"),
        ("累積報酬中位數", format_pct(row.get("total_return_p50")), "一半模擬路徑的累積報酬低於或等於此數值。"),
        (risk_label, format_pct(row.get("prob_mdd_worse_than_threshold")), "最大回撤 MDD 比設定門檻更深的模擬比例。"),
    ])
    loss_probability = row.get("prob_total_return_below_zero")
    if to_float(loss_probability) is not None:
        st.caption(f"累積報酬低於零的模擬比例為 {format_pct(loss_probability)}。")

    simulations = result_data(OUTPUT_DIR / f"{SIMULATION_PREFIX}simulations_{suffix}")
    paths = simulations.loc[numeric_series(simulations, "block_size").eq(block_size)]
    distribution_metrics = {
        key: SIMULATION_METRICS[key] for key in ("total_return", "max_drawdown")
        if numeric_series(paths, key).notna().any()
    }
    if distribution_metrics:
        metric = st.segmented_control(
            "分布指標", list(distribution_metrics), default=next(iter(distribution_metrics)),
            format_func=distribution_metrics.get, required=True, key="monte_carlo_metric",
        )
        values = numeric_series(paths, metric).dropna().rename(distribution_metrics[metric])
        fig = px.histogram(values.to_frame(), x=values.name, nbins=48, labels={"count": "模擬次數"})
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(title_text="模擬次數")
        chart(fig, "monte_carlo_distribution")

    quantiles = {"historical": "歷史回測", "p05": "第 5 百分位", "p50": "中位數", "p95": "第 95 百分位"}
    rows = [
        {"指標": label, **{name: simulation_value(metric, row.get(f"{metric}_{suffix}"))
                          for suffix, name in quantiles.items()}}
        for metric, label in SIMULATION_METRICS.items()
        if any(f"{metric}_{suffix}" in row.index for suffix in quantiles)
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    render_paired_simulation(suffix)


def render_portfolio() -> None:
    st.header("績效組合")
    st.caption("查看歷史回測中的組合績效與資金變化。")
    raw = result_data(find_latest_file("*equity_curve*.csv", search_dirs=(OUTPUT_DIR, BASE_DIR)))
    if raw.empty or "date" not in raw:
        st.info("目前沒有可顯示的組合回測結果。")
        return

    raw = raw.assign(date=date_series(raw, "date")).dropna(subset=["date"]).sort_values("date")
    if "total_equity" in raw:
        raw = raw.loc[numeric_series(raw, "total_equity").notna()]
    equity = prepare_equity_curve(raw)
    if "total_equity" in equity:
        equity = equity.dropna(subset=["date", "total_equity"])
    if equity.empty or "total_equity" not in equity:
        st.info("目前沒有可比較的組合資產資料。")
        return

    initial = equity["total_equity"].iloc[0]
    first_return = to_float(equity["daily_return"].iloc[0]) if "daily_return" in raw else None
    if first_return is not None and first_return > -1:
        initial /= 1 + first_return
    final = equity["total_equity"].iloc[-1]
    total_return = final / initial - 1 if initial > 0 else None
    peak = equity["total_equity"].cummax().clip(lower=initial).replace(0, np.nan)
    equity["drawdown"] = equity["total_equity"] / peak - 1
    mdd = equity["drawdown"].min()
    dates = equity["date"]
    days = (dates.iloc[-1] - dates.iloc[0]).days
    cagr = (final / initial) ** (365 / days) - 1 if days > 0 and initial > 0 and final >= 0 else None
    daily_returns = numeric_series(raw.loc[equity.index], "daily_return").replace([np.inf, -np.inf], np.nan).dropna()
    if daily_returns.empty:
        daily_returns = equity["total_equity"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    daily_volatility = daily_returns.std()
    sharpe_ratio = (
        (daily_returns.mean() * 252 - 0.015) / (daily_volatility * np.sqrt(252))
        if np.isfinite(daily_volatility) and daily_volatility > 0 else None
    )

    st.subheader("歷史回測績效")
    st.caption(f"{date_range(dates)}　·　{len(equity):,} 個交易日")
    metric_cards([
        ("累積報酬", format_pct(total_return), "期末資產相對起始資產的變化。"),
        (SIMULATION_METRICS["cagr"], format_pct(cagr), "將整段回測報酬換算為年複合報酬。"),
        (SIMULATION_METRICS["max_drawdown"], format_pct(mdd), "回測期間資產從先前高點跌至低點的最大幅度。"),
        ("期末資產", format_number(final, 0), "回測最後一日的組合總資產，單位為新台幣。"),
        (SIMULATION_METRICS["sharpe_ratio"], format_number(sharpe_ratio), "衡量每單位波動的超額報酬，以每年 252 個交易日及 1.5% 無風險利率計算。"),
    ])

    comparison = pd.DataFrame({"日期": dates, STRATEGY_NAME: equity["total_equity"] / initial - 1}) if initial > 0 else None
    drawdown_history = pd.DataFrame({"日期": dates, STRATEGY_NAME: equity["drawdown"]})
    benchmark_returns = []
    if comparison is not None:
        for benchmark, label in BENCHMARK_NAMES.items():
            values = numeric_series(equity, PAIRED_EQUITY_COLUMNS[benchmark])
            start, end = values.iloc[[0, -1]]
            if pd.notna(start) and start > 0 and pd.notna(end):
                comparison[label] = values / start - 1
                drawdown_history[label] = values / values.cummax() - 1
                benchmark_returns.append({"組合": label, "期末資產": format_number(end, 0), "累積報酬": format_pct(end / start - 1)})
        st.markdown("#### 累積報酬走勢")
        fig = px.line(comparison, x="日期", y=comparison.columns[1:].tolist(),
                      labels={"value": "累積報酬", "variable": "組合"})
        fig.update_yaxes(tickformat=".0%")
        chart(fig, "portfolio_comparison", height=365)

    st.markdown(f"#### {SIMULATION_METRICS['max_drawdown']} 走勢")
    fig = px.line(
        drawdown_history, x="日期", y=drawdown_history.columns[1:].tolist(),
        labels={"value": "當日回撤", "variable": "組合"},
    )
    fig.update_traces(hovertemplate="%{y:.2%}")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickformat=".0%")
    chart(fig, "portfolio_drawdown", height=365)

    st.subheader("回測模擬數值")
    st.dataframe(pd.DataFrame([
        {"組合": STRATEGY_NAME, "期末資產": format_number(final, 0), "累積報酬": format_pct(total_return)},
        *benchmark_returns,
    ]), hide_index=True)
    with st.expander("查看資金與回撤明細"):
        st.caption(f"起始資產 NT$ {format_number(initial, 0)}")
        fig = px.line(equity, x="date", y="total_equity", labels={"date": "日期", "total_equity": "組合資產（元）"})
        chart(fig, "portfolio_equity")
        details = equity.sort_values("date", ascending=False).copy()
        details["date"] = details["date"].dt.strftime("%Y-%m-%d")
        for column in ("total_equity", "cash", "market_value"):
            if column in details:
                details[column] = details[column].map(lambda value: format_number(value, 0))
        for column in ("daily_return", "drawdown"):
            if column in details:
                details[column] = details[column].map(format_pct)
        summary_table(details, {
            "date": "日期", "total_equity": "總資產（元）", "cash": "現金（元）",
            "market_value": "持股市值（元）", "daily_return": "單日報酬",
            "drawdown": "回撤", "num_positions": "持股數",
        })


@st.fragment(run_every=2)
def render_update_controls() -> None:
    init_run_state()
    if sync_process_state():
        st.rerun()

    st.header("分析設定")
    analysis_type = st.radio("分析類型", list(ANALYSIS_TYPES), format_func=ANALYSIS_TYPES.get)
    market = st.selectbox("市場", ["TWSE", "TPEX"], format_func={"TWSE": "上市", "TPEX": "上櫃"}.get)
    top_n = st.number_input("候選股票數量", min_value=5, value=30)
    if analysis_type == "backtest":
        st.caption("回測所選市場的候選股票，完成後自動執行蒙地卡羅模擬。")
    running = st.session_state.model_process is not None
    if st.button("執行分析", type="primary", width="stretch", disabled=running or not PIPELINE_SCRIPT.is_file()):
        if start_model_process(make_command(analysis_type, market, top_n), analysis_type):
            st.rerun()

    phase = st.session_state.model_phase
    status = st.session_state.last_status
    if running:
        if phase == "monte_carlo":
            st.info("回測已完成，正在執行蒙地卡羅模擬。")
        elif phase == "train":
            st.info("正在執行多股票排名分析。")
        st.button("停止分析", width="stretch", on_click=stop_model_process)
    elif status == "回測沒有淨值結果":
        st.error("回測未產生淨值結果，無法開始蒙地卡羅模擬。")
    elif status == "執行失敗":
        if phase == "monte_carlo":
            st.error("回測已完成，蒙地卡羅模擬未完成。")
        else:
            st.error("分析未完成，請再試一次。")
    elif status == "執行成功":
        st.success("回測與蒙地卡羅模擬已完成。" if phase == "monte_carlo" else "分析已完成。")
    elif status == "已停止":
        st.info("分析已停止。")
    if st.button("重新整理結果", width="stretch"):
        st.rerun()


st.set_page_config(page_title=PAGE_TITLE, page_icon="📈", layout="wide", initial_sidebar_state="auto")
inject_css()
with st.sidebar:
    render_update_controls()
st.markdown(f'<div class="dashboard-header"><h1>{PAGE_TITLE}</h1></div>', unsafe_allow_html=True)
decision_tab, model_tab, portfolio_tab = st.tabs(["決策建議", "模型表現", "績效組合"])

with decision_tab:
    render_decision_page()

with model_tab:
    st.header("模型表現")
    render_validation()
    st.divider()
    render_monte_carlo()

with portfolio_tab:
    render_portfolio()
