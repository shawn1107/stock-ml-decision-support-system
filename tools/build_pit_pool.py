"""建立「時點股票池」（point-in-time pool）：用指定日期當天的成交金額排名選股，避免以期末排名選股的前視偏誤。

選股規則與主程式 fetch_twse_top_turnover_stocks() 相同：上市普通股（代號 1～9 開頭的 4 碼）、當日成交金額前 N 名。
資料來源：證交所「每日收盤行情」MI_INDEX（type=ALLBUT0999）。指定日期若非交易日，自動往前找最近的交易日。

用法：
    python tools/build_pit_pool.py --date 2025-01-21
    python tools/build_pit_pool.py --date 2018-09-28 --top-n 30
輸出：pools/pool_top{N}_{實際交易日}.csv（欄位與現有股票池相同，可直接給 --pool-csv 使用）
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def _num(s) -> float:
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return float("nan")


def fetch_day(date: datetime) -> pd.DataFrame:
    """抓某一天的全部上市股票收盤行情；非交易日回傳空表。"""
    params = {"date": date.strftime("%Y%m%d"), "type": "ALLBUT0999", "response": "json"}
    r = requests.get(URL, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    js = r.json()
    tables = js.get("tables") or []
    for t in tables:
        fields = t.get("fields") or []
        if "證券代號" in fields and "成交金額" in fields and t.get("data"):
            df = pd.DataFrame(t["data"], columns=fields)
            return df
    # 舊版格式（部分年份回傳 data9 / fields9）
    for k in sorted(js):
        if k.startswith("fields") and "證券代號" in (js.get(k) or []):
            d = js.get(k.replace("fields", "data"))
            if d:
                return pd.DataFrame(d, columns=js[k])
    return pd.DataFrame()


def build_pit_pool(date_str: str, top_n: int = 30, max_back: int = 10, sleep: float = 3.0) -> tuple[pd.DataFrame, str]:
    day = datetime.strptime(date_str[:10], "%Y-%m-%d")
    for _ in range(max_back + 1):
        df = fetch_day(day)
        if not df.empty:
            break
        print(f"{day.date()} 沒有資料（非交易日），往前一天")
        day -= timedelta(days=1)
        time.sleep(sleep)
    else:
        raise RuntimeError(f"{date_str} 往前 {max_back} 天都抓不到資料")
    work = pd.DataFrame({
        "symbol": df["證券代號"].astype(str).str.strip(),
        "name": df["證券名稱"].astype(str).str.strip(),
        "turnover": df["成交金額"].map(_num),
    })
    work = work[work["symbol"].str.fullmatch(r"[1-9]\d{3}", na=False)]
    work = work.dropna(subset=["turnover"])
    work = work[work["turnover"] > 0].sort_values("turnover", ascending=False).head(top_n).reset_index(drop=True)
    src = day.strftime("%Y-%m-%d")
    work["source_date"] = src
    work["cached_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    work["stock_name"] = work["name"]
    work["today_turnover"] = work["turnover"]
    return work, src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="選股日期 YYYY-MM-DD（非交易日自動往前找）")
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    pool, src = build_pit_pool(args.date, args.top_n)
    out = Path(args.out) if args.out else ROOT / "pools" / f"pool_top{args.top_n}_{src.replace('-', '')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"時點股票池（{src} 成交金額前 {args.top_n} 名）已輸出：{out}")
    for i, r in pool.iterrows():
        print(f"{i + 1:>2}. {r['name']} {r['symbol']}  成交金額 {int(r['turnover']):,}")


if __name__ == "__main__":
    main()
