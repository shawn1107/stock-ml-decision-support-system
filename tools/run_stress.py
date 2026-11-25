"""實驗七：歷史壓力情境（成果版本）。

和 pipeline_backtest_historical.py 相同的事件視窗與流程，另外做三件事：
1. 時點股票池：每個事件用「測試開始前一個交易日」的成交金額前 30 名選股（tools/build_pit_pool.py），
   取代原本以今天排名選股的做法，消除選股前視偏誤。加 --fixed-pool <csv> 則改用固定股票池。
2. 歷史資料快取：每檔股票、每個事件的抓取結果存到 data/raw_hist/，中斷後重跑不必重抓。
3. 存檔：每個事件的 Portfolio 輸入（樣本外訊號、大盤資料、設定）與結果存到 output/stress/<事件>/，
   供之後在不重新訓練的情況下比較「關閉大盤過濾」等反事實版本。

用法（在專題資料夾執行）：
    python tools/run_stress.py
    python tools/run_stress.py --events 2022_rate_hike_bear          # 只跑一個事件
預設事件：2018_trade_war 2020_covid_crash 2021_bull_market 2022_rate_hike_bear
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import pandas as pd  # noqa: E402

import pipeline_backtest_historical as hist  # noqa: E402
import pipeline_data  # noqa: E402
import pipeline_model_output  # noqa: E402
from build_pit_pool import build_pit_pool  # noqa: E402

CACHE = ROOT / "data" / "raw_hist"
OUT = ROOT / "output" / "stress"
DEFAULT_EVENTS = ["2018_trade_war", "2020_covid_crash", "2021_bull_market", "2022_rate_hike_bear"]


# ── 1. 歷史資料快取 ─────────────────────────────────────────────
_orig_stock = pipeline_data.get_historical_trading_data
_orig_index = pipeline_data.get_historical_market_index_data


def _cached(kind: str, key: str, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{kind}_{key}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    df = fn()
    if df is not None and not df.empty:
        df.to_pickle(path)
    return df


def cached_stock(config, start_date, end_date, burn_in_months=12):
    key = f"{config.stock_no}_{str(start_date)[:10]}_{str(end_date)[:10]}_{burn_in_months}"
    return _cached("stock", key, lambda: _orig_stock(config=config, start_date=start_date,
                                                     end_date=end_date, burn_in_months=burn_in_months)).copy()


def cached_index(config, start_date, end_date, burn_in_months=12):
    key = f"TAIEX_{str(start_date)[:10]}_{str(end_date)[:10]}_{burn_in_months}"
    return _cached("index", key, lambda: _orig_index(config=config, start_date=start_date,
                                                     end_date=end_date, burn_in_months=burn_in_months)).copy()


for mod in list(sys.modules.values()):
    name = getattr(mod, "__name__", "")
    if name.startswith("pipeline"):
        if hasattr(mod, "get_historical_trading_data"):
            mod.get_historical_trading_data = cached_stock
        if hasattr(mod, "get_historical_market_index_data"):
            mod.get_historical_market_index_data = cached_index


# ── 2. 存下 Portfolio 輸入與結果 ─────────────────────────────────
CURRENT = {"event": None}
_orig_pf = hist.run_portfolio_backtest


def pf_hook(**kw):
    res = _orig_pf(**kw)
    d = OUT / CURRENT["event"]
    d.mkdir(parents=True, exist_ok=True)
    pickle.dump(kw, open(d / "pf_inputs.pkl", "wb"))
    pickle.dump(res, open(d / "pf_result.pkl", "wb"))
    ec, tl, _ = res
    ec.to_csv(d / "equity_curve.csv", index=False, encoding="utf-8-sig")
    tl.to_csv(d / "trade_log.csv", index=False, encoding="utf-8-sig")
    return res


hist.run_portfolio_backtest = pf_hook


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="*", default=DEFAULT_EVENTS)
    ap.add_argument("--fixed-pool", default=None, help="改用固定股票池 CSV（不建時點股票池）")
    ap.add_argument("--top-n", type=int, default=30)
    args = ap.parse_args()

    windows = {e["event_name"]: e for e in hist.HISTORICAL_EVENT_WINDOWS}
    summary = {}
    t_all = time.time()
    for name in args.events:
        ev = windows[name]
        CURRENT["event"] = name
        t0 = time.time()
        if args.fixed_pool:
            pool = pd.read_csv(args.fixed_pool, dtype={"symbol": str})
            pool_src = args.fixed_pool
        else:
            pool_date = (datetime.strptime(ev["test_start"], "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
            pool, src = build_pit_pool(pool_date, args.top_n)
            pool_path = ROOT / "pools" / f"pool_top{args.top_n}_{src.replace('-', '')}.csv"
            pool.to_csv(pool_path, index=False, encoding="utf-8-sig")
            pool_src = str(pool_path.relative_to(ROOT))
        symbols = pool["symbol"].astype(str).tolist()
        print(f"\n[STRESS] {name}：股票池 {pool_src}（{len(symbols)} 檔）")

        def _pool_loader(run_config, top_n, force_refresh=False, _pool=pool, _sym=symbols):
            return _pool, _sym
        hist._load_or_build_stock_pool = _pool_loader

        hist.run_historical_backtest(event_names=[name], top_n=args.top_n)
        summary[name] = {"pool": pool_src, "symbols": symbols, "minutes": round((time.time() - t0) / 60, 1)}
        OUT.mkdir(parents=True, exist_ok=True)
        json.dump(summary, open(OUT / "stress_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n[STRESS] 全部完成，共 {(time.time() - t_all) / 60:.1f} 分鐘；輸出在 {OUT}")


if __name__ == "__main__":
    main()
