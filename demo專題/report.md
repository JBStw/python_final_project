# 訊息重要性分流：BERT 微調 demo 報告

## 資料概況
- 兩份假聊天訊息，各 100 列，欄位 sender、message、label。
- label 三類：urgent / normal / low。每份各 30 / 35 / 35。
- 合併 200 列，依 message 去重後剩 199 列（去掉 1 列）。
- 資料由 AI 產生，邊界案例的標籤沒有人複查。

全部資料標籤分布：normal 70、low 69、urgent 60

## 切分
- 依 label 分層 80/20，random_state=42。
- train 159 筆，test 40 筆。
- test 分布：low 14、normal 14、urgent 12。
- test 集只用來最後評估，沒有用來挑 epoch 或調參。

## 設定
- 輸入：「寄件人：訊息」。
- 模型：google-bert/bert-base-chinese，3 類。
- max_length 64、batch 16、lr 2e-5、5 epoch、AdamW、seed 42。
- 只跑一次。裝置：mps，訓練加推論 31.0 秒。
- 對照組 (a)：永遠猜訓練集最多數類（normal）。
- 對照組 (b)：TF-IDF 字元 1-2 gram + LogisticRegression。
- 重跑與上次差異：無。accuracy 0.900、macro-F1 0.893 與上次相同，混淆矩陣與 4 筆分錯清單一致；僅訓練秒數 32.7 -> 31.0。這次另存模型至 ./model/ 並輸出 preds.json（199 筆）。每 epoch 平均 train loss：1.0812、0.9043、0.6696、0.3765、0.1845。

## 結果對照

| 模型 | accuracy | macro-F1 |
|---|---|---|
| 多數類 | 0.350 | 0.173 |
| TF-IDF + LR | 0.700 | 0.684 |
| BERT 微調 | 0.900 | 0.893 |

### BERT 每類指標

| 類別 | precision | recall | F1 | 筆數 |
|---|---|---|---|---|
| urgent | 0.900 | 0.750 | 0.818 | 12 |
| normal | 0.867 | 0.929 | 0.897 | 14 |
| low | 0.933 | 1.000 | 0.966 | 14 |

### BERT 混淆矩陣（列=真標籤，欄=預測）

| 真＼預測 | urgent | normal | low |
|---|---|---|---|
| urgent | 9 | 2 | 1 |
| normal | 1 | 13 | 0 |
| low | 0 | 0 | 14 |

## BERT 分錯清單（4 筆）

| 寄件人 | 訊息 | 真標籤 | 預測 |
|---|---|---|---|
| 同事阿德 | 那個，伺服器好像怪怪的 | urgent | low |
| 客戶陳小姐 | 合約我們這邊今天一定要簽，請問可以現在寄電子檔過來嗎 | urgent | normal |
| 房東陳太太 | 下週三下午我找師傅來檢查熱水器，你方便嗎 | normal | urgent |
| 客戶王經理 | 隨時有空再看就好，不過合約最後期限是今天喔 | urgent | normal |

## 誠實結論
- 這組設定下，BERT 在 test 上 accuracy 0.900，高於 TF-IDF 的 0.700 和多數類的 0.350。看起來能分出嚴重性。
- 但 test 只有 40 筆。一筆就差 2.5 個百分點。BERT 與 TF-IDF 的差距只有幾筆，不確定性很大。
- 只跑一次、一個 seed。沒有重複實驗，不知道換 seed 會不會變。
- 資料是 AI 產生的，語句型態可能很規律，模型可能學到產生風格而非真正的緊急程度。
- 邊界案例標籤沒有人複查。分錯的幾筆也可能是標籤本身有爭議。
- 真實訊息上表現可能更差。這只能當 demo，不能當效能保證。
