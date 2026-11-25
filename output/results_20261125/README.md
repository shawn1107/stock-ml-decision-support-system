# 實驗結果（成果版本 2026-11-25）

所有數字都在 Claude 雲端沙盒以專題程式碼重跑取得（Python 3.13、numpy 2.4.5、pandas 3.0.3、scikit-learn 1.8.0），
股票池與資料基準日固定，可在本機用 `tools/experiments/` 的腳本重現。完整解讀見 Claude 文件「實驗數據與實驗結果（成果版本 2026-11-25）」。

## 執行紀錄（logs/）
每個 log 是一次完整的 `Pipeline_clean.py --mode backtest --symbol ALL --top-n 30 --no-investor-mode`，
經 `tools/experiments/run_variant.py` 以開關控制五項修正（pivot＝樞紐點確認、elig＝篩選只用前 2 折、cost＝成本扣現金、note＝中性說明不扣分）。

| log | 修正 | 其他參數 | 總報酬／Sharpe／MDD |
|---|---|---|---|
| v_none | 全關（＝原版） | 10/25 池、--as-of 2026-10-25 | 211.06%／3.20／−5.63% |
| v_p | pivot | 同上 | 178.73%／2.78／−6.12% |
| v_pe | pivot, elig | 同上 | 127.65%／2.36／−6.00% |
| **v_all** | **全開（成果版）** | 同上 | **110.28%／2.14／−6.18%** |
| v_s7 | 全開 | 種子 7 | 111.31%／2.15／−6.18% |
| v_p921 | 全開 | 9/21 池、--as-of 2026-09-21 | 61.01%／1.66／−9.21% |
| v_old921 | 全關 | 9/21 池 | 136.38%／2.93／−6.95% |
| v_step0 | 全關 | --purge-days 0 --no-price-adjust | 73.13%／2.17／−5.60% |
| v_step0_s7 | 全關 | 同上、種子 7 | 73.32%／2.17／−5.60% |
| v_step1 | 全關 | --no-price-adjust | 109.30%／2.65／−5.57% |
| v_step2 | 全關 | 移除 dividends.csv（只做面額變更還原） | 99.55%／2.54／−6.19% |
| v_chip / v_chip_s7 / v_chip_921 | 全開 | --chip-features | 144.40%／2.45、142.98%／2.46、64.97%／1.78 |
| v_algo_hgb | 全開 | 報酬模型換 HistGradientBoosting | 147.27%／2.46／−6.14% |
| v_algo_lgbm | 全開 | 報酬模型換 LightGBM 一般 | 122.58%／2.16／−5.99% |
| v_algo_lgbmc | 全開 | 三個模型換 LightGBM 保守 | 104.07%／2.52／−5.80% |

## 結果檔
- `exp2_score.json`、`exp_score_s7.json`、`exp_score_921.json`：實驗二（B0、S1、S2、S2＋安全閘門），含全期與 2025／2026／關稅崩跌分期
- `exp_score_chip*.json`：實驗四 2×2 的「＋籌碼」兩格
- `exp5_sens.json`：實驗五 21 個敏感度版本
- `exp_ablate*.json`：關閉大盤 20MA 過濾；`exp_noscreen*.json`：不做股票適用性篩選
- `mc_main.json`、`mc_s7.json`、`mc_921.json`：區塊拔靴 Monte Carlo（10,000 次、區塊 20 日、Holm 校正）
- `ic_*.json`：模型層 IC、t 值（每 10 日取樣）、五分位分組
- `trade_main.json`、`trade_main_trades.csv`：成果版 142 筆交易的行為分析
- `chip_feature_ic.csv`：18 項籌碼營收特徵的分期 IC
- `equity_curve_main.csv`、`equity_curve_main_nofilter.csv`：成果版與關閉大盤過濾的淨值曲線
