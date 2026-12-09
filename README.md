# 台股量化交易決策支援系統

這是我大學的專題，一個每天收盤後幫忙判斷台股上市股票「要不要進場、買多少、停損停利放哪裡」的系統。架構和程式都是我自己寫的。

作品介紹頁（圖表比較完整）：https://claude.ai/artifact/XHbAuN7zkXLGXRAYMuXyuV

*In English:* My undergraduate capstone. A daily decision-support pipeline for Taiwan-listed stocks: an ML ranker, a rule-based technical score, a trade-plan layer that sets stops and targets, and an LLM layer that only explains the decision and can't change it. After I fixed several look-ahead and accounting bugs, the backtest went from 211% to 110%. The downside-risk model works (IC 0.29); the return model doesn't. Against TAIEX buy-and-hold it doesn't win on return, but the max drawdown is much smaller (−6.2% vs −26.7%).

## 系統怎麼運作

系統分四層。第一層用 ExtraTrees 預測每檔股票未來 10 天相對於股票池其他股票的下跌風險和報酬排名，訓練和測試用有清洗期的 walk-forward 切開。第二層用九類技術指標打分數。第三層根據支撐、壓力和 ATR 算出進場價、停損和兩段停利，風險報酬比不夠就否決。前三層的分數加權之後就是最終決策分數，拿去跑投組回測。

第四層是用 Claude 寫的說明，把「0.49 分」翻成「為什麼沒過門檻、差多少、價格到哪裡會改變決定」。這一層只能讀不能改，每句話都要引用系統算出來的事實，另外有一個檢查程式確認它沒有亂講數字、沒有保證獲利、沒有在系統否決時叫人買。API 掛掉或檢查沒過，就改用固定的範本。

| 檔案 | 做什麼 |
|---|---|
| `Pipeline_clean.py` | 主程式 |
| `pipeline_data.py` | 抓資料、快取、除權息和減資還原 |
| `pipeline_features.py` | 技術指標、支撐壓力、Order Block、大盤環境 |
| `pipeline_model_core.py` | 標籤、walk-forward 切分和清洗期 |
| `pipeline_risk.py` | 規則分數、交易計畫、最終分數 |
| `pipeline_backtest_engine.py` | 投組回測引擎 |
| `pipeline_ai.py`、`pipeline_agent.py` | AI 說明和一句話提問的決策代理 |
| `app.py` | Streamlit 介面 |
| `tools/experiments/` | IC 分析、拔靴法、實驗腳本 |

## 我學到的事

專題做到一半時，回測是 211%、Sharpe 3.20，看起來很漂亮。後來我一項一項回去查有沒有偷看到未來的地方，結果找到好幾個：樞紐點要右邊三天確認，但我在確認前就拿來用了；挑掉不適合股票的那一步，用到了正式評估期的交易結果；交易成本只算在每筆報酬裡，沒有真的從帳戶現金扣掉。每修一項我就重跑一次，最後是 110%、Sharpe 2.14。

| 修正 | Sharpe |
|---|---|
| 修正前 | 3.20 |
| 樞紐點時間對齊 | 2.78 |
| 篩選只用前 2 折 | 2.36 |
| 成本從現金扣除（目前版本） | 2.14 |

更早之前我也修過訓練和測試標籤重疊的問題。修完之後報酬模型的 IC 從 0.020 掉到 0.003，回測報酬卻變高。我一開始以為模型變好了，後來才確認只是換到不同的股票、走了不同的路徑，跟模型無關。

另一個發現是模型其實只會預測風險。下跌風險模型的 IC 是 0.29（t 8.3），2024 到 2026 每年都差不多；報酬模型和最終分數對未來報酬的 IC 都接近 0。把報酬模型的權重拿掉，回測幾乎沒變。所以我現在覺得這套系統比較像風險過濾器，不是選股工具。

## 跟大盤比

我用區塊拔靴法抽了 10,000 次，跟幾種基準比較（Holm 校正）。

| | 總報酬 | Sharpe | 最大回撤 |
|---|---|---|---|
| 這個系統 | 110.3% | 2.21 | −6.2% |
| 加權指數買進持有 | 119.5% | 1.90 | −26.7% |
| 同樣曝險的加權指數 | 36.9% | 2.37 | −3.1% |
| 同股票池等權持有 | 540.8% | 3.12 | −30.8% |

報酬沒有贏大盤，Sharpe 的差距也不顯著，但回撤淺很多，因為平均只有 36% 的資金在場內。如果跟同樣曝險的大盤比，Sharpe 反而輸一點。等權持有同一個股票池就有 541%，這代表我的股票池本身就挑到了事後看來很強的股票，所以絕對報酬不能當真。回測期間是 2025-02-03 到 2026-10-07。

## 還沒解決的問題

股票池是用基準日的成交金額前 30 名選的，有後見之明偏誤，換成 9/21 的股票池結果就只剩 61%。我已經寫了用期初時點選股票池的工具（`tools/build_pit_pool.py`），下一步要用它做前推測試。另外回測假設用訊號當天收盤價成交，沒有考慮漲跌停買不到。最多只拿 8 檔，所以一筆交易不同整條曲線就會變，比較方案時我都看好幾種設定的平均。

所有實驗的紀錄和結果在 [`output/results_20261125/`](output/results_20261125/README.md)，股票池和參數說明在 [`pools/README.md`](pools/README.md)。

## 怎麼跑

`data/raw/` 沒有放進 repo，第一次執行會從證交所和 FinMind 抓資料，之後用 `--as-of` 就能離線重跑出一樣的結果。

```bash
pip install -r requirements.txt
python Pipeline_clean.py --mode backtest --symbol ALL --top-n 30 --no-investor-mode \
  --pool-csv pools/pool_top30_20261025.csv --as-of 2026-10-25
streamlit run app.py
```

這是研究用的專題，不是投資建議。

趙晨翔（Shawn Chao），清大工工
