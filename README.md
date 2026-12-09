# 台股量化交易決策支援系統

> 以台股上市股票為對象的日頻決策支援研究管線：先讓數字可信，再討論策略是否有效。
> **作品展示頁：** https://claude.ai/artifact/XHbAuN7zkXLGXRAYMuXyuV

*English summary:* A daily decision-support pipeline for Taiwan-listed stocks with four layers: an ML cross-sectional ranker (ExtraTrees, purged expanding walk-forward), a rule-based technical score, a trade-plan layer (support/resistance/ATR stops and targets, risk–reward veto), and a read-only LLM explanation layer (Claude) audited by a rule-based critic. Fully reproducible offline from a fixed stock pool and as-of date. Findings: fixing three measurement issues cut the backtest from 211% to 110% (Sharpe 3.20 → 2.14); the downside-risk model is strong (IC 0.29, t 8.3) while the return model has no predictive power; against a 10,000-draw block bootstrap the strategy does not beat TAIEX buy-and-hold on return, but its max drawdown is −6.2% vs −26.7%.

## 重點發現

- **量測修正**：依序修正樞紐點時間對齊、股票適用性篩選的前視、交易成本未從現金扣除，回測總報酬由 211% 降為 110%（Sharpe 3.20 → 2.14）。更早也修正了標籤重疊（purging）與除權息／面額變更還原。
- **模型能預測風險，不能預測報酬**：下行風險模型 IC 0.29（t 8.3，各年 0.28–0.32）；報酬模型 IC 0.005、最終分數對未來報酬 IC 0.003，皆不顯著。
- **基準比較（區塊拔靴 10,000 次、Holm 校正）**：總報酬 110% 對加權指數買進持有 119%，Sharpe 差異不顯著；最大回撤 −6.2% 對 −26.7%。同股票池等權持有為 541%，顯示股票池有後見之明偏誤。
- **分數組成**：拿掉報酬模型後三種設定平均 Sharpe 幾乎不變；系統的價值在風險過濾與部位管理。
- **有邊界的 AI 層**：Claude 只能解釋、不能改數字；每句引用事實編號，Critic 稽核五項，失敗時退回確定性範本。

完整實驗紀錄與結果檔見 [`output/results_20261125/`](output/results_20261125/README.md)，股票池與參數說明見 [`pools/README.md`](pools/README.md)。

## 系統架構

| 層 | 內容 | 輸出 |
|---|---|---|
| 資料 | 證交所／FinMind 日線、本機快取、除權息與面額變更還原 | 還原後價量 |
| 第一層 | ExtraTrees 預測未來 10 日相對下行風險與報酬排名；12 折擴張式 walk-forward，清洗期 10／20 日 | 安全／報酬分數 |
| 第二層 | 九類技術指標規則評分，門檻依據分 A／B／C 三級 | pass／watch／fail |
| 第三層 | 支撐、壓力、ATR 推出進場價、停損、兩段停利；R/R 評分與否決 | 交易計畫、最終分數 |
| 第四層 | Claude 分析師與決策代理（tool use），只讀不寫 | 白話說明 |

| 模組 | 職責 |
|---|---|
| `Pipeline_clean.py` | 主程式進入點 |
| `pipeline_data.py` | 資料抓取、快取、價格還原、可重現模式 |
| `pipeline_features.py` | 技術指標、市場結構（FVG、Pivot、Order Block、Fibonacci）、大盤環境 |
| `pipeline_model_core.py` | 標籤、特徵集、walk-forward 切分與清洗期、驗證指標 |
| `pipeline_risk.py` | 規則評分、交易計畫、最終分數與倉位 |
| `pipeline_backtest_engine.py` | 樣本外預測、投組回測引擎、績效指標 |
| `pipeline_ai.py`、`pipeline_agent.py` | AI 分析師、Critic 稽核、決策代理 |
| `app.py` | Streamlit 儀表板 |
| `tools/experiments/` | IC 分析、拔靴 Monte Carlo、實驗變體執行 |

## 主要結果（成果版，固定股票池 `pools/pool_top30_20261025.csv`，as-of 2026-10-25）

| 對照 | 總報酬 | Sharpe | MDD |
|---|---|---|---|
| 成果版策略 | 110.3% | 2.21 | −6.2% |
| 加權指數買進持有 | 119.5% | 1.90 | −26.7% |
| 同曝險加權指數 | 36.9% | 2.37 | −3.1% |
| 同股票池等權持有 | 540.8% | 3.12 | −30.8% |

回測期間 2025-02-03 至 2026-10-07；Sharpe 為拔靴計算口徑。9/21 股票池的成果版為 61%／1.66／−9.2%。

## 研究限制

- 股票池以基準日成交金額前 30 名選出，有後見之明偏誤；結論以同池相對比較為主。下一步以期初時點股票池（`tools/build_pit_pool.py`）做前推驗證。
- 最多 8 個持股名額，結果對交易路徑敏感。
- 以訊號日收盤價成交，未考慮漲跌停與大額衝擊成本。

## 重現

`data/raw/` 快取未納入版本控制；第一次執行會從證交所與 FinMind 抓取資料，之後可用 `--as-of` 離線重現。

```bash
pip install -r requirements.txt
python Pipeline_clean.py --mode backtest --symbol ALL --top-n 30 --no-investor-mode \
  --pool-csv pools/pool_top30_20261025.csv --as-of 2026-10-25
streamlit run app.py
```

本專案為研究用途，非投資建議。

作者：趙晨翔（Shawn Chao），國立清華大學工業工程與工程管理學系
