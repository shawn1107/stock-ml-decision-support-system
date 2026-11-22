from __future__ import annotations

"""Persistent forward paper trading with frozen D-close signals and D+1 open fills."""

import hashlib
import json
import os
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from pipeline_backtest_engine import run_portfolio_backtest
from pipeline_data import RAW_DATA_DIR, PipelineConfig, get_market_index_data, get_reference_today
from pipeline_historical_universe import (
    build_monthly_top_n_membership,
    build_quarterly_top_n_membership,
    fetch_twse_daily_snapshot,
    schedule_oos_signals_for_next_open,
)
from pipeline_model_output import (
    build_shared_common_model_config,
    enrich_multi_stock_decision_fields,
    fetch_and_prepare_multi_stock_data_with_config,
    get_common_model_bundle_path,
    load_common_model_bundle,
    predict_latest_for_each_stock,
)
from pipeline_risk import build_entry_plan, get_final_score_profile_info


PAPER_SCHEMA_VERSION = 1
PAPER_MARKET_DATA_READY_HOUR = 14


def _paper_dir(config: PipelineConfig) -> Path:
    return Path(config.output_dir) / "paper_trading"


def _paths(config: PipelineConfig) -> dict[str, Path]:
    root = _paper_dir(config)
    return {
        "root": root,
        "account": root / "account_config.json",
        "daily_rows": root / "daily_rows.csv",
        "signals": root / "signals.csv",
        "equity": root / "equity.csv",
        "trades": root / "trades.csv",
        "transactions": root / "transactions.csv",
        "orders": root / "entry_order_results.csv",
        "holdings": root / "holdings.csv",
        "pending": root / "pending_candidates.csv",
        "summary": root / "daily_summary.csv",
        "latest_run": root / "latest_run.json",
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, date)):
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if pd.isna(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_value), encoding="utf-8")
    os.replace(temporary, path)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if "date" in frame:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    return frame


def _ensure_execution_event_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep empty execution exports readable by CSV consumers."""
    if frame.empty and not len(frame.columns):
        return pd.DataFrame(columns=["date", "symbol", "side", "reason"])
    return frame


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize_paper_account(
    config: PipelineConfig,
    *,
    start_date: Optional[str] = None,
    initial_capital: float = 1_000_000.0,
    top_n: int = 30,
    rank_metric: str = "volume",
    rebalance_frequency: str = "quarterly",
    lookback_days: int = 20,
    model_bundle_path: Optional[str] = None,
) -> dict[str, Any]:
    paths = _paths(config)
    if paths["account"].exists():
        return json.loads(paths["account"].read_text(encoding="utf-8"))
    resolved_bundle_path = Path(model_bundle_path).expanduser().resolve() if model_bundle_path else get_common_model_bundle_path(config.market).resolve()
    if not resolved_bundle_path.exists():
        raise FileNotFoundError(f"找不到 Paper Trading 模型封包：{resolved_bundle_path}")
    account = {
        "schema_version": PAPER_SCHEMA_VERSION,
        "market": config.market.upper(),
        "start_date": pd.Timestamp(start_date or date.today()).strftime("%Y-%m-%d"),
        "initial_capital": float(initial_capital),
        "top_n": int(top_n),
        "rank_metric": str(rank_metric),
        "rebalance_frequency": str(rebalance_frequency),
        "lookback_days": int(lookback_days),
        "execution_policy": "D close signal, D+1 open execution",
        "universe_policy": f"{rebalance_frequency} Top N at each signal date",
        "decision_settings_at_start": get_final_score_profile_info(),
        "model_bundle_path": str(resolved_bundle_path),
        "model_bundle_sha256_at_start": _sha256(resolved_bundle_path),
        "created_at": pd.Timestamp.now().isoformat(),
    }
    _write_json(paths["account"], account)
    return account


def _load_account(config: PipelineConfig) -> dict[str, Any]:
    path = _paths(config)["account"]
    if not path.exists():
        raise FileNotFoundError("Paper account 尚未初始化，請先執行 --paper-action init。")
    account = json.loads(path.read_text(encoding="utf-8"))
    if account.get("schema_version") != PAPER_SCHEMA_VERSION or account.get("market") != config.market.upper():
        raise ValueError("Paper account 與目前設定不相容。")
    return account


def paper_status(config: PipelineConfig) -> dict[str, Any]:
    paths = _paths(config)
    account = _load_account(config)
    summary = _read_csv(paths["summary"])
    latest = summary.sort_values("date").iloc[-1].to_dict() if not summary.empty else {}
    status = {"account": account, "latest": latest, "output_dir": str(paths["root"])}
    print(json.dumps(status, ensure_ascii=False, indent=2, default=_json_value))
    return status


def _ensure_signal_date_ready(signal_date: pd.Timestamp, now: Optional[pd.Timestamp] = None) -> None:
    local_now = pd.Timestamp.now(tz="Asia/Taipei") if now is None else pd.Timestamp(now)
    local_now = local_now.tz_localize("Asia/Taipei") if local_now.tzinfo is None else local_now.tz_convert("Asia/Taipei")
    local_date = local_now.normalize().tz_localize(None)
    signal_date = pd.Timestamp(signal_date).normalize().tz_localize(None)
    if signal_date > local_date:
        raise ValueError(f"市場資料日期 {signal_date.date()} 晚於台北今日 {local_date.date()}。")
    if signal_date == local_date and local_now < local_now.normalize() + pd.Timedelta(hours=PAPER_MARKET_DATA_READY_HOUR):
        raise ValueError(f"{signal_date.date()} 的收盤資料尚未完成，請於台北時間 14:00 後再執行。")


def _upsert_snapshot_ohlc(snapshot: pd.DataFrame, symbols: list[str]) -> list[str]:
    """Fill a stale per-symbol price cache from the authoritative daily snapshot.

    FinMind occasionally publishes an individual symbol one trading day later
    than TWSE's full daily market table. Paper snapshots must not drop that
    symbol merely because the secondary source is late. This only adds the
    same-day OHLCV rows already available in the cached TWSE snapshot.
    """
    if snapshot.empty:
        return []
    required = ["date", "symbol", "volume", "turnover", "open", "high", "low", "close"]
    rows = snapshot.loc[snapshot["symbol"].astype(str).isin({str(symbol) for symbol in symbols})].copy()
    if rows.empty or any(column not in rows for column in required):
        return []
    rows = rows[required].copy()
    rows["date"] = pd.to_datetime(rows["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    updated: list[str] = []
    for symbol, row in rows.groupby("symbol", sort=False):
        path = RAW_DATA_DIR / f"TWSE_{symbol}_raw.csv"
        if not path.exists():
            continue
        cached = pd.read_csv(path)
        if "date" not in cached:
            continue
        incoming = row.drop(columns="symbol").copy()
        for column in cached.columns:
            if column not in incoming:
                incoming[column] = pd.NA
        incoming = incoming[cached.columns]
        merged = pd.concat([cached, incoming], ignore_index=True, sort=False)
        merged["date"] = pd.to_datetime(merged["date"], errors="coerce")
        merged = (
            merged.dropna(subset=["date"])
            .drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
        )
        merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
        merged.to_csv(path, index=False, encoding="utf-8-sig")
        updated.append(str(symbol))
    return updated


def _build_scored_rows(
    config: PipelineConfig,
    top_n: int,
    prior_symbols: list[str],
    rank_metric: str,
    rebalance_frequency: str,
    lookback_days: int,
    model_bundle_path: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    resolved_bundle_path = Path(model_bundle_path).expanduser().resolve() if model_bundle_path else get_common_model_bundle_path(config.market).resolve()
    bundle = load_common_model_bundle(config.market, resolved_bundle_path)
    if bundle is None:
        raise FileNotFoundError("缺少完整 safety + return 模型組，請先以 train 模式建立模型封包。")
    if rank_metric not in {"volume", "turnover"}:
        raise ValueError("rank_metric must be 'volume' or 'turnover'")
    # ``--as-of`` is used for deterministic backfills: no row beyond the
    # requested signal date may influence features or model predictions.
    today = get_reference_today().normalize()
    snapshot = pd.DataFrame()
    source_date = None
    for offset in range(8):
        candidate = today - pd.Timedelta(days=offset)
        try:
            candidate_snapshot = fetch_twse_daily_snapshot(candidate)
        except ValueError:
            continue
        if not candidate_snapshot.empty:
            snapshot = candidate_snapshot
            source_date = candidate
            break
    if snapshot.empty or source_date is None:
        raise ValueError("無法取得最近 8 日的 TWSE 當日股票快照，無法建立 Paper Trading 股票池。")
    if rebalance_frequency == "daily":
        current_pool = (
            snapshot.dropna(subset=[rank_metric])
            .sort_values([rank_metric, "symbol"], ascending=[False, True])
            .head(int(top_n))
            .copy()
        )
    elif rebalance_frequency in {"monthly", "quarterly"}:
        market = get_market_index_data(config)
        market_dates = pd.to_datetime(market.get("date"), errors="coerce").dropna().dt.normalize()
        lookback_start = source_date - pd.Timedelta(days=180)
        trading_dates = market_dates[market_dates.between(lookback_start, source_date)].tolist()
        membership_builder = (
            build_monthly_top_n_membership
            if rebalance_frequency == "monthly"
            else build_quarterly_top_n_membership
        )
        membership = membership_builder(
            trading_dates=trading_dates,
            top_n=int(top_n),
            rank_metric=rank_metric,
            lookback_days=int(lookback_days),
            sleep_sec=0,
            completed_periods_only=True,
        )
        current_pool = membership[membership["date"].eq(source_date)].copy()
        if current_pool.empty:
            raise ValueError(f"{source_date.date()} 沒有可用的 {rebalance_frequency} Top {top_n} 股票池。")
    else:
        raise ValueError("rebalance_frequency must be 'daily', 'monthly', or 'quarterly'")
    current_symbols = current_pool["symbol"].astype(str).tolist()
    if len(current_symbols) < int(top_n):
        raise ValueError(f"{source_date.date()} 的 {rank_metric} Top {top_n} 股票不足。")
    cache_updates = _upsert_snapshot_ohlc(snapshot, current_symbols)
    if cache_updates:
        print(f"以 TWSE 當日快照補齊 {len(cache_updates)} 檔個股 OHLCV 快取。")
    shared_config = build_shared_common_model_config(config)
    current = fetch_and_prepare_multi_stock_data_with_config(symbols=current_symbols, base_config=shared_config)
    additional = [symbol for symbol in prior_symbols if symbol not in set(current_symbols)]
    prior = fetch_and_prepare_multi_stock_data_with_config(symbols=additional, base_config=shared_config) if additional else pd.DataFrame()
    combined = pd.concat([current, prior], ignore_index=True, sort=False).drop_duplicates(["date", "symbol"], keep="first")
    if combined.empty:
        raise ValueError("沒有取得可供 paper trading 使用的股票資料。")
    models = bundle["models"]
    feature_cols = bundle["feature_cols"]
    scored = predict_latest_for_each_stock(
        model=models["safety"], data=current, symbols=current_symbols,
        feature_cols=feature_cols["safety"],
        extra_models={"return_score": (models["return"], feature_cols["return"])},
    )
    if scored.empty:
        raise ValueError("共同模型沒有產生今日預測。")
    scored["safety_score"] = pd.to_numeric(scored["predicted_score"], errors="coerce")
    scored = enrich_multi_stock_decision_fields(scored)
    plan = scored.apply(build_entry_plan, axis=1, result_type="expand")
    scored = scored.drop(columns=[column for column in plan if column in scored])
    scored = pd.concat([scored.reset_index(drop=True), plan.reset_index(drop=True)], axis=1)
    scored["date"] = pd.to_datetime(scored["date"], errors="coerce").dt.normalize()
    signal_date = scored["date"].max()
    scored = scored[scored["date"].eq(signal_date)].copy()
    if len(scored) != len(current_symbols):
        scored_symbols = set(scored["symbol"].astype(str))
        missing = sorted(set(current_symbols) - scored_symbols)
        raise ValueError(
            "今日 Top N 預測不完整，拒絕建立 paper snapshot。"
            f"缺少：{', '.join(missing) or '未知'}"
        )
    scored["historical_universe_eligible"] = True
    scored["paper_signal_generated"] = True
    scored["paper_top_n"] = int(top_n)
    return scored, combined, _sha256(resolved_bundle_path)


def _neutralize_rows(frame: pd.DataFrame, top_n: int) -> pd.DataFrame:
    out = frame.copy()
    out["historical_universe_eligible"] = False
    out["paper_signal_generated"] = False
    out["paper_top_n"] = int(top_n)
    for column in [
        "predicted_target_score", "predicted_score", "model_score", "safety_score", "return_score",
        "combined_decision_score", "rule_filter_score", "risk_reward_score", "final_decision_score",
    ]:
        out[column] = 0.0
    out["entry_plan_override"] = False
    out["trade_veto_flag"] = True
    out["trade_veto_reason"] = "Not a scheduled paper entry"
    return out


def _append_daily_snapshot(
    history: pd.DataFrame,
    combined: pd.DataFrame,
    scored: pd.DataFrame,
    start_date: pd.Timestamp,
    replace_date: bool,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    signal_date = pd.Timestamp(scored["date"].max()).normalize()
    if signal_date < start_date:
        raise ValueError(f"最新市場資料 {signal_date.date()} 早於 paper start {start_date.date()}。")
    if not history.empty:
        history["date"] = pd.to_datetime(history["date"], errors="coerce").dt.normalize()
        if history["date"].eq(signal_date).any() and not replace_date:
            raise FileExistsError(f"{signal_date.date()} 已有不可變的 paper snapshot。")
        if replace_date:
            history = history[~history["date"].eq(signal_date)].copy()
        last_date = history["date"].max()
    else:
        last_date = start_date - pd.Timedelta(days=1)
    combined = combined.copy()
    combined["date"] = pd.to_datetime(combined["date"], errors="coerce").dt.normalize()
    new_rows = combined[combined["date"].gt(last_date) & combined["date"].le(signal_date) & combined["date"].ge(start_date)]
    other_rows = combined[combined["date"].eq(signal_date) & ~combined["symbol"].astype(str).isin(scored["symbol"].astype(str))]
    rows = pd.concat([history, new_rows, other_rows, scored], ignore_index=True, sort=False)
    rows["date"] = pd.to_datetime(rows["date"], errors="coerce").dt.normalize()
    return rows.drop_duplicates(["date", "symbol"], keep="last").sort_values(["date", "symbol"]).reset_index(drop=True), signal_date


def prepare_execution_rows(history: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Move frozen signal fields to the following actual price row and use its open."""
    if history.empty:
        return history.copy()
    source = history.copy()
    source["date"] = pd.to_datetime(source["date"], errors="coerce").dt.normalize()
    source["symbol"] = source["symbol"].astype(str)
    # The first D-close snapshot deliberately has no D+1 price yet.  It is a
    # valid signal-only state, not an execution failure.
    if source["date"].nunique() < 2:
        return _neutralize_rows(source, top_n)
    signal_flag = source.get("paper_signal_generated", pd.Series(False, index=source.index))
    signals = source.loc[signal_flag.astype(str).str.lower().isin({"true", "1", "yes"})].copy()
    execution = _neutralize_rows(source, top_n)
    if signals.empty:
        return execution
    scheduled = schedule_oos_signals_for_next_open(signals, source)
    for _, row in scheduled.iterrows():
        mask = execution["date"].eq(row["date"]) & execution["symbol"].eq(str(row["symbol"]))
        if not mask.any():
            continue
        for column, value in row.items():
            if column not in {"date", "open", "high", "low", "close", "volume", "symbol"}:
                execution.loc[mask, column] = value
        execution.loc[mask, "historical_universe_eligible"] = True
        execution.loc[mask, "paper_signal_generated"] = False
        execution.loc[mask, "entry_execution_timing"] = "next_open"
    return execution


def _flatten_holdings(positions: list[dict[str, Any]], latest_rows: pd.DataFrame) -> pd.DataFrame:
    close_map = latest_rows.drop_duplicates("symbol", keep="last").set_index("symbol").get("close", pd.Series(dtype=float))
    output = []
    for position in positions:
        symbol = str(position.get("symbol"))
        shares = float(position.get("shares", 0.0))
        close = pd.to_numeric(pd.Series([close_map.get(symbol, np.nan)]), errors="coerce").iloc[0]
        cost = float(position.get("actual_entry_price", position.get("avg_entry_price", np.nan))) * shares
        value = shares * close if pd.notna(close) else np.nan
        output.append({
            "symbol": symbol, "trade_id": position.get("trade_id"), "entry_signal_date": position.get("entry_signal_date"),
            "entry_date": position.get("entry_date"), "shares": shares, "avg_entry_price": position.get("avg_entry_price"),
            "latest_close": close, "market_value": value, "unrealized_pnl": value - cost if pd.notna(value) else np.nan,
            "unrealized_return": value / cost - 1 if pd.notna(value) and cost > 0 else np.nan,
            "stop_loss": position.get("stop_loss"), "holding_days": position.get("holding_days"),
        })
    return pd.DataFrame(output)


def _pending_candidates(scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = scored.copy()
    scores = pd.to_numeric(out.get("final_decision_score"), errors="coerce")
    veto = out.get("trade_veto_flag", pd.Series(False, index=out.index)).astype(str).str.lower().isin({"true", "1", "yes"})
    out["candidate_for_next_open"] = scores.ge(threshold) & ~veto
    columns = [
        "date", "rank", "symbol", "stock_name", "close", "safety_score", "return_score", "rule_filter_score",
        "risk_reward_score", "final_decision_score", "candidate_for_next_open", "entry_stop_loss_price",
        "entry_take_profit_1", "entry_take_profit_2", "entry_rr_1", "trade_veto_reason",
    ]
    return out[[column for column in columns if column in out]].sort_values("final_decision_score", ascending=False)


def reconcile_paper_trading(config: PipelineConfig) -> dict[str, Any]:
    """Rebuild derived account files from frozen snapshots without new signals."""
    paths = _paths(config)
    account = _load_account(config)
    history = _read_csv(paths["daily_rows"])
    summaries = _read_csv(paths["summary"])
    if history.empty or summaries.empty:
        raise ValueError("沒有可重建的 paper snapshots 或每日摘要。")
    latest_summary = summaries.sort_values("date").iloc[-1].to_dict()
    latest_date = pd.Timestamp(latest_summary["date"]).normalize()
    rows = history[history["date"].le(latest_date)].copy()
    execution_rows = prepare_execution_rows(rows, int(account["top_n"]))
    all_stock_signals = {
        symbol: frame.sort_values("date").copy()
        for symbol, frame in execution_rows.groupby("symbol", sort=False)
    }
    paper_config = replace(
        build_shared_common_model_config(config), mode="paper", output_dir=str(paths["root"]),
        backtest_initial_capital=float(account["initial_capital"]), use_return_20d=False,
    )
    equity, trades, metrics = run_portfolio_backtest(
        all_stock_signals=all_stock_signals, config=paper_config,
        market_df=get_market_index_data(paper_config), expected_symbols=None,
        investor_mode=True, save_snapshot=False,
    )
    transactions = metrics.get("execution_events", pd.DataFrame())
    if not isinstance(transactions, pd.DataFrame):
        transactions = pd.DataFrame(transactions)
    transactions = _ensure_execution_event_columns(transactions)
    holdings = _flatten_holdings(metrics.get("ending_positions", []), rows[rows["date"].eq(latest_date)])
    signal_mask = rows.get("paper_signal_generated", pd.Series(False, index=rows.index)).astype(str).str.lower().eq("true")
    latest_signals = rows[signal_mask & rows["date"].eq(latest_date)].copy()
    pending = _pending_candidates(latest_signals, paper_config.backtest_entry_threshold)
    _write_csv(paths["equity"], equity)
    _write_csv(paths["trades"], trades)
    _write_csv(paths["transactions"], transactions)
    _write_csv(paths["orders"], transactions[transactions.get("side", pd.Series("", index=transactions.index)).eq("BUY")])
    _write_csv(paths["holdings"], holdings)
    _write_csv(paths["pending"], pending)
    _write_json(paths["latest_run"], {
        "signal_date": latest_date,
        "model_bundle_sha256": latest_summary.get("model_bundle_sha256"),
        "summary": latest_summary,
    })
    print(f"Paper trading 衍生帳戶資料已重建至 {latest_date.date()}；帳戶總值 {float(latest_summary['total_equity']):,.2f}。")
    return {"account": account, "summary": latest_summary, "equity": equity, "trades": trades, "holdings": holdings, "pending": pending}


def run_paper_trading(
    config: PipelineConfig,
    *,
    action: str = "run",
    start_date: Optional[str] = None,
    initial_capital: float = 1_000_000.0,
    top_n: int = 30,
    rank_metric: str = "volume",
    rebalance_frequency: str = "quarterly",
    lookback_days: int = 20,
    replace_date: bool = False,
    model_bundle_path: Optional[str] = None,
) -> dict[str, Any]:
    if action == "init":
        account = initialize_paper_account(
            config, start_date=start_date, initial_capital=initial_capital,
            top_n=top_n, rank_metric=rank_metric,
            rebalance_frequency=rebalance_frequency, lookback_days=lookback_days,
            model_bundle_path=model_bundle_path,
        )
        print(f"Paper account 已初始化：{_paths(config)['root']}")
        return {"account": account}
    if action == "status":
        return paper_status(config)
    if action == "reconcile":
        return reconcile_paper_trading(config)
    if action != "run":
        raise ValueError(f"不支援的 paper action：{action}")
    account = initialize_paper_account(
        config, start_date=start_date, initial_capital=initial_capital,
        top_n=top_n, rank_metric=rank_metric,
        rebalance_frequency=rebalance_frequency, lookback_days=lookback_days,
        model_bundle_path=model_bundle_path,
    )
    paths = _paths(config)
    history = _read_csv(paths["daily_rows"])
    summaries = _read_csv(paths["summary"])
    signal_mask = history.get("paper_signal_generated", pd.Series(False, index=history.index)).astype(str).str.lower().eq("true")
    prior_symbols = history.loc[signal_mask, "symbol"].dropna().astype(str).tolist() if "symbol" in history else []
    held = _read_csv(paths["holdings"])
    if "symbol" in held:
        prior_symbols.extend(held["symbol"].dropna().astype(str).tolist())
    scored, combined, model_hash = _build_scored_rows(
        config,
        int(account["top_n"]),
        list(dict.fromkeys(prior_symbols)),
        str(account.get("rank_metric", rank_metric)),
        str(account.get("rebalance_frequency", rebalance_frequency)),
        int(account.get("lookback_days", lookback_days)),
        str(account.get("model_bundle_path") or model_bundle_path or ""),
    )
    signal_date = pd.Timestamp(scored["date"].max()).normalize()
    _ensure_signal_date_ready(signal_date)
    has_snapshot = not history.empty and history["date"].eq(signal_date).any()
    has_summary = not summaries.empty and summaries["date"].eq(signal_date).any()
    if has_snapshot and has_summary and not replace_date:
        print(f"{signal_date.date()} 已完成，保留既有不可變 snapshot。")
        return paper_status(config)
    if has_snapshot and not has_summary and not replace_date:
        # A previous run stopped after persisting the source rows but before the
        # account summary. Rebuild that date deterministically rather than
        # treating a partial snapshot as complete.
        print(f"{signal_date.date()} 偵測到未完成的 paper snapshot，正在續作帳戶結算。")
        replace_date = True
    all_rows, signal_date = _append_daily_snapshot(history, combined, scored, pd.Timestamp(account["start_date"]), replace_date)
    # A backfill can insert an older missing session after newer snapshots
    # already exist. Account state for D must never consume signals or prices
    # from D+1 onward.
    rows_through_signal_date = all_rows[all_rows["date"].le(signal_date)].copy()
    execution_rows = prepare_execution_rows(rows_through_signal_date, int(account["top_n"]))
    all_stock_signals = {symbol: frame.sort_values("date").copy() for symbol, frame in execution_rows.groupby("symbol", sort=False)}
    paper_config = replace(
        build_shared_common_model_config(config), mode="paper", output_dir=str(paths["root"]),
        backtest_initial_capital=float(account["initial_capital"]), use_return_20d=False,
    )
    equity, trades, metrics = run_portfolio_backtest(
        all_stock_signals=all_stock_signals, config=paper_config, market_df=get_market_index_data(paper_config),
        expected_symbols=None, investor_mode=True, save_snapshot=False,
    )
    transactions = metrics.get("execution_events", pd.DataFrame())
    if not isinstance(transactions, pd.DataFrame):
        transactions = pd.DataFrame(transactions)
    transactions = _ensure_execution_event_columns(transactions)
    holdings = _flatten_holdings(metrics.get("ending_positions", []), all_rows[all_rows["date"].eq(signal_date)])
    pending = _pending_candidates(scored, paper_config.backtest_entry_threshold)
    equity_last = equity.iloc[-1] if not equity.empty else pd.Series(dtype=float)
    summary_row = {
        "date": signal_date,
        "total_equity": equity_last.get("total_equity", account["initial_capital"]),
        "cash": equity_last.get("cash", account["initial_capital"]),
        "num_positions": len(holdings),
        "cumulative_return": equity_last.get("total_equity", account["initial_capital"]) / float(account["initial_capital"]) - 1,
        "next_open_candidate_count": int(pending.get("candidate_for_next_open", pd.Series(dtype=bool)).sum()),
        "model_bundle_sha256": model_hash,
        "decision_profile": get_final_score_profile_info()["profile"],
    }
    if not summaries.empty:
        summaries = summaries[~summaries["date"].eq(signal_date)]
    summaries = pd.concat([summaries, pd.DataFrame([summary_row])], ignore_index=True, sort=False).sort_values("date")
    _write_csv(paths["daily_rows"], all_rows)
    _write_csv(paths["signals"], all_rows[all_rows.get("paper_signal_generated", pd.Series(False, index=all_rows.index)).astype(str).str.lower().eq("true")])
    _write_csv(paths["equity"], equity)
    _write_csv(paths["trades"], trades)
    _write_csv(paths["transactions"], transactions)
    _write_csv(paths["orders"], transactions[transactions.get("side", pd.Series("", index=transactions.index)).eq("BUY")])
    _write_csv(paths["holdings"], holdings)
    _write_csv(paths["pending"], pending)
    _write_csv(paths["summary"], summaries)
    _write_json(paths["latest_run"], {"signal_date": signal_date, "model_bundle_sha256": model_hash, "summary": summary_row})
    print(f"Paper trading 完成：{signal_date.date()}；帳戶總值 {float(summary_row['total_equity']):,.2f}；持倉 {len(holdings)}；下開盤候選 {summary_row['next_open_candidate_count']}")
    return {"account": account, "summary": summary_row, "equity": equity, "trades": trades, "holdings": holdings, "pending": pending}
