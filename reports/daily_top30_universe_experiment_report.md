# `daily-top30-universe` 分支實驗報告

產生日期：2026-11-14
分支：`daily-top30-universe`（相對 `main` 的功能實驗分支）

## 1. 範圍與判讀原則

本報告將「交易規則或資料正確性修正」與「可用績效指標評估的策略實驗」分開處理。

- 可比較實驗必須固定 OOS 期間、模型、交易成本、D 日訊號 / D+1 開盤成交與換股頻率；只改一個因素。
- 資料洩漏、除權息、零價 OHLC、D+1 成交等修正的目的，是提高回測可信度，而非追求較高報酬。其修正前結果不可作為正式績效基準。
- 所有績效均為歷史回測，並非未來報酬保證。

除非另註明，受控實驗的共同設定為：TWSE、ExtraTrees、`selected_v2`、12-fold walk-forward OOS、10 個交易日 purge、原始 safety target `target_safety_10d_cs_rank` 或表內指明的替代 target、交易成本已納入、D 日收盤訊號 / D+1 開盤成交、投資組合評估期間 `2025-02-03` 至 `2026-10-07`。

## 2. 目前採用設定

目前建議保留的回測設定為：

| 項目 | 採用值 |
| --- | --- |
| 股票池 | 成交量 Top 30 |
| 換股頻率 | 季度；每季最後交易日依前 20 個交易日平均成交量選出股票池 |
| Safety target | `target_safety_10d_cs_rank` |
| 模型 | ExtraTrees，`selected_v2` |
| 訓練驗證 | 12-fold walk-forward，10 日 purge，expanding window |
| 成交規則 | D 日收盤訊號，D+1 開盤成交 |
| 價格資料 | 除權息 / 面額變更還原啟用；無效 OHLC 不交易 |

最新同條件結果：總報酬 **114.62%**、CAGR **57.86%**、最大回撤 **-8.31%**、Sharpe **2.71**、Calmar **6.96**、期末資產 NT$2,146,226.92。

來源：`output/TWSE_daily_volume_top30_portfolio_20261111_205024_equity_curve.csv`。

## 3. 已完成的受控實驗

### 3.1 成交量與成交金額排名

動機：成交量衡量可交易股數與流動性；成交金額較偏向資金規模。兩者都可能是合理的股票池條件，必須用相同策略設定比較。

本組固定：季度換股、20 日平均排行、`mae_quantile_90` safety target，其他條件相同。

| 股票池排序 | 總報酬 | CAGR | 最大回撤 | Sharpe | Calmar |
| --- | ---: | ---: | ---: | ---: | ---: |
| 成交金額 Top 30 | 92.36% | 47.86% | -7.30% | 2.36 | 6.56 |
| 成交量 Top 30 | **102.90%** | **52.65%** | **-7.19%** | **2.60** | **7.32** |

結論：在此固定設定下，成交量優於成交金額：總報酬多 10.54 個百分點、Sharpe 較高、最大回撤略小。因此目前分支預設改用 `volume`。

來源：
- `output/TWSE_daily_turnover_top30_portfolio_20261111_204109_equity_curve.csv`
- `output/TWSE_daily_volume_top30_portfolio_20261111_155527_equity_curve.csv`

### 3.2 原始安全排名 target 與 q90 adverse-excursion target

動機：原始 safety target 是未來 10 日下行風險的橫斷面排名；q90 target 則直接預測 D+1 開盤後 10 日最大不利變動（MAE）的 90% 分位數，再轉為橫斷面安全分數。q90 應更保守，但不保證有較高報酬。

本組固定：成交量 Top 30、季度換股、20 日平均排行，其他條件相同。

| Safety target | 總報酬 | CAGR | 最大回撤 | Sharpe | Calmar |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mae_quantile_90` | 102.90% | 52.65% | **-7.19%** | 2.60 | **7.32** |
| `target_safety_10d_cs_rank` | **114.62%** | **57.86%** | -8.31% | **2.71** | 6.96 |

結論：原始 `cs_rank` 具有較高報酬與 Sharpe；q90 的最大回撤較小且 Calmar 較高。由於研究目前以整體策略報酬與 Sharpe 為主，正式設定保留 `cs_rank`；q90 保留為風險保守版候選，不作為預設。

來源：
- `output/TWSE_daily_volume_top30_portfolio_20261111_155527_equity_curve.csv`
- `output/TWSE_daily_volume_top30_portfolio_20261111_205024_equity_curve.csv`

### 3.3 Expanding window 與 24 個月 fixed rolling window

動機：若市場結構漂移，較短 rolling window 可能更能適應近期資料；若訊號較弱，縮短資料窗也可能提高估計雜訊。

本組固定：成交量 Top 30、季度換股、q90 target，其他條件相同。

| 訓練窗 | 總報酬 | CAGR | 最大回撤 | Sharpe | Calmar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expanding window | **102.90%** | **52.65%** | **-7.19%** | **2.60** | **7.32** |
| Fixed rolling 24 個月 | 101.83% | 52.16% | -7.21% | 2.58 | 7.23 |

結論：24 個月窗略遜於 expanding window，差距很小，尚不足以主張固定 rolling window 改善策略。因此目前正式回測仍採 expanding window；rolling window 保留為可重現的實驗選項，並輸出每折訓練期間 audit。

來源：
- `output/TWSE_daily_volume_top30_portfolio_20261111_155527_equity_curve.csv`
- `output/TWSE_daily_volume_top30_portfolio_20261111_154916_equity_curve.csv`
- `output/model_fold_audit_20261111_154909.csv`

### 3.4 Differential Evolution 權重最佳化

動機：最終分數由 safety、return、rule 與 risk/reward 分數組成。固定手動權重可能不是最佳組合，因此以 DE 在前 8 個 OOS folds 找權重，最後 4 個 OOS folds 作外層測試。

| 項目 | Baseline | DE 最佳化 |
| --- | ---: | ---: |
| 外層 OOS 總報酬 | **20.47%** | 4.56% |
| CAGR | **36.60%** | 7.75% |
| 最大回撤 | -6.45% | **-2.51%** |
| Sharpe | **2.08** | 0.89 |
| Calmar | **5.67** | 3.09 |
| 進場數 | 30 | 9 |

最新 DE 嘗試把門檻調高到 0.7815，交易大幅減少，雖降低回撤但犧牲報酬與 Sharpe。結論是：**不應把目前 DE 權重自動套入主策略**。最佳化器保留作研究工具，必須以外層 OOS 結果優於 baseline 才能採用。

來源：`output/optimization/de_score_weights_20261109_224957_summary.json`。另一次較早的 DE run 曾在外層 OOS 改善 Sharpe，但結果不穩定，不能用單次成功取代此結論。

## 4. 分支改動與驗證狀態

| 改動 | 為何要改 | 實驗 / 驗證狀態 | 結論 |
| --- | --- | --- | --- |
| 歷史每日 Top-N universe | 避免用今天的固定股票池回看過去，降低倖存者偏差與流動性偏差 | 與固定池的舊 baseline 非同一策略，不能直接以報酬宣稱改善 | 保留，屬研究有效性修正 |
| D 日訊號、D+1 開盤成交 | 當日收盤完整資料形成後，不能假設同一收盤成交 | 時序規則已寫入回測；此修正本質上排除同收盤成交偏誤 | 保留，屬無前視偏誤修正 |
| 成交量取代成交金額 | 以可交易股數衡量流動性 | 已完成受控比較，見 3.1 | 採用成交量 |
| 月度換股 | 測試較快換股是否改善時效性 | 曾實作後回退；無完整、同條件留存產物 | 不採用，除非補跑受控實驗 |
| 季度換股 | 降低每日股票池變動與換股噪音 | 目前最佳正式策略設定為季度；但尚缺同版本 daily / monthly 三組完整受控表 | 暫採用季度，並列入待補實驗 |
| 固定評估截止日 | 讓不同策略比較同一 OOS 區間 | 功能驗證；不改變策略訊號 | 保留，屬實驗設計修正 |
| 除權息 / 面額變更還原 | 避免除權息日的非交易性價格跳空扭曲報酬與停損 | 已有單元測試；缺少與目前最終設定完全一致的 before/after 回測表 | 保留，屬資料正確性修正 |
| 零價 OHLC 防護 | 避免 0 價成交造成資產歸零等資料錯誤 | 引擎會拒絕無效價格；缺少有意保留 bug 的對照實驗 | 保留，不能把錯誤資料結果當對照組 |
| close-confirm stop gap 修正 | 修正開盤落在 stop*0.99 與 stop 間時未正確停損的案例 | 已有 `tests/test_stop_loss.py`；尚無完整績效消融 | 保留，屬交易邏輯正確性修正 |
| DE 權重最佳化 | 用前段 OOS 尋找分數權重與進場門檻 | 已完成 nested OOS，見 3.4 | 不自動採用，目前結果不穩定 |
| OOS cache / checkpoint | 降低最佳化重複重建 12-fold 特徵與 OOS 預測的成本 | 功能與可恢復性改進，不應改變輸出 | 保留 |
| q90 safety target | 嘗試直接建模尾端下行風險 | 已完成受控比較，見 3.2 | 保留為實驗選項，不作預設 |
| Fixed rolling windows | 測試 Concept Drift 下近期資料是否較有效 | 已完成 24 個月受控比較，見 3.3 | 暫不採用 |
| Paper trading | 將策略改成逐日不可變 snapshot、D+1 開盤成交與帳戶紀錄 | 已完成模型封包訓練；尚未開始新版 live track record | 待網路恢復後啟用 |

## 5. `main` 基準與可比性限制

`main` 的固定股票池 baseline 在相同投資組合日期報酬為 203.46%，高於目前動態季度成交量 Top 30 的 114.62%。但兩者不是單一因素比較：固定池使用 2026-10-25 的成交金額 Top 30 回看整段歷史，且分支同時改變了股票池時點、成交時序與資料處理。因此不能宣稱「動態 Top 30 降低了 88.84 個百分點績效」；正確說法是：更嚴格、較接近可交易條件的設定得到較低但可信度更高的歷史結果。

`main` baseline 來源：`../stock-ml-decision-support-system-main/output/main_baseline_20261107_172531_summary.md`。

## 6. 最新共同雙模型訓練

為供新版 paper trading 使用，本次以本地可重現資料重新訓練共同雙模型：

| 項目 | 值 |
| --- | --- |
| 資料基準日 | 2026-11-06 |
| 股票池 | 當日成交量 Top 30 |
| 訓練範圍 | 2023-11-06 至 2026-11-06 |
| 資料筆數 | 21,586 |
| 特徵數 | 40 |
| 驗證方式 | 8-fold walk-forward |
| Safety MAE / baseline MAE | 0.2128 / 0.2490 |
| Safety Spearman | 0.4593 |
| Return MAE / baseline MAE | 0.2518 / 0.2497 |
| Return Spearman | -0.0106 |
| 模型封包 SHA-256 | `661fabcb54dd81189af2f3be62bc841dbe41ab05160597128d4864d2618c6fa2` |

Safety 模型相對 baseline 有較好誤差與排序能力；return 模型目前未優於 baseline，因此 return 分數只能作輔助，不應單獨交易。

模型檔：`models/TWSE_common_model_bundle.joblib`。

## 7. 尚待補跑的受控實驗

以下不以不完整或不同版本產物強行下結論。待 TWSE DNS 可用後，以同一快取、相同 OOS 日期與相同 costs 補跑：

1. 每日、月度、季度換股三組比較；固定成交量 Top 30、同一 target 與 D+1 開盤成交。
2. 固定股票池、每日 Top 30、季度 Top 30 三組比較；明確區分「績效」與「避免倖存者偏差」兩個問題。
3. 除權息還原開 / 關比較；只用於量化資料處理對績效計算的影響，正式結果一律使用還原價格。
4. D+1 開盤與同日收盤比較；同日收盤只作偏誤敏感度檢查，不作正式策略。
5. close-confirm stop gap 修正前 / 後比較；同時列出受影響交易筆數，而非只比總報酬。
6. 12、24、36 個月 rolling window 與 expanding window 的完整比較。

### 7.1 本次補跑狀態

2026-11-14 已嘗試以完全相同設定補跑「每日換股」對照組：成交量 Top 30、`cs_rank`、`2025-02-03` 至 `2026-10-07`、`as-of=2026-10-25` 與共享個股原始快取。程式在建立歷史 daily universe 時發現本地少了 27 個 2023 年交易日快照（首筆為 2023-10-25）；TWSE DNS 目前無法解析，無法安全補抓。

因此本報告**不以舊的、設定不明確的 daily 結果替代控制組**。待快取補齊後，應先完成 daily / monthly / quarterly 三組同條件測試，再把季度換股標示為具有完整受控證據的最終選擇。

## 8. 現階段結論

目前唯一足以直接採用的策略選擇是：成交量 Top 30、季度換股、原始 `cs_rank` safety target、expanding window、D 日訊號 / D+1 開盤成交。DE 權重最佳化、q90 target 與 rolling window 保持為研究實驗，不應自動覆蓋主策略。
