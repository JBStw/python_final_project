# Python期末專案
## 成員
01457001: 陳宥宏 好電 <br>
01457003: 詹秉順 不電 <br>
01457025: 許恆睿 好電 <br>
01457045: 陳建恩 好電 <br>

## 環境需求

- Python 3.10 以上（建議 3.12 或 3.13）

## 安裝套件

demo版
```bash
python -m pip install pandas joblib scikit-learn
```

machine_learning資料夾
```bash
python -m pip install pandas numpy joblib scikit-learn google-api-python-client google-auth-httplib2 google-auth-oauthlib
```

A2_message_data資料夾<br>
```bash
python -m pip install pandas scikit-learn openpyxl
```

## machine_learning
```bash
cd machine_learning
```
### train.py 
- 訓練模型 (以下為執行範例)
- 預設，每次從頭訓練
```bash
python train.py --mode full
```
- 只學「從沒看過的新資料」，重複餵同樣資料不會有任何影響 
```bash
python train.py --mode incremental
```

### predict.py
- 預測訊息用的，開發時預設用test_data裡面的資料，要應用時路徑需要換成對應的路徑
- predict.py功能 : 輸出一組資料夾(output_data)裡面有 total(全部資料) 和 分流資料(urgent, normal, low)
<br>注意: 重複執行時 total會覆寫，分流資料會在尾端加上新資料

```bash
python predict.py
```

<<<<<<< HEAD
### read_email.py -> 指令列版 Gmail 抓信程式，讀取 email_API/ 的 OAuth 憑證抓取信件 (放 machine_learning/ 底下執行)

```bash
python read_email.py
```

- read_email.py功能 : 輸出 UTF-8-SIG 編碼的清理後信件到 output_data/email/email.csv(含 id、sender、message 等 11 欄，上限 30 封)，並用 output_data/email/seen_ids.txt 紀錄已抓過的信件 ID；會自動略過附件、純文字過短時改抓 HTML、清除網址／零寬字元／電子報裝飾符號、去除開頭重複主旨並做頭尾截取。抓信完成後再執行 python predict.py 進行分類
- 注意: 首次使用請先於 Google Cloud Console 啟用 Gmail API、加入測試使用者並建立「桌面應用程式」OAuth 用戶端，將 credentials.json 放進 machine_learning/email_API/；首次執行會開瀏覽器授權並產生 email_API/token.json。遇到 RefreshError 會自動重新授權，專案在測試狀態下 refresh token 7 天後會過期。credentials.json、token.json、output_data/email/seen_ids.txt 及 output_data/ 內的真實信件資料切勿上傳 Git

### email_gui.py -> 獨立的視窗介面版(GUI) Gmail 抓信與分類檢視程式，不依賴 read_email.py (放 machine_learning/ 底下執行；若放其他目錄請從該目錄執行)

```bash
python email_gui.py
```

- email_gui.py功能 : 與 read_email.py 共用 email_API/、output_data/email/email.csv 和 output_data/email/seen_ids.txt；於背景執行緒抓信並可自動或手動呼叫 predict.py 分類，表格顯示分類與信心分數(urgent 淡紅 / normal 淡黃 / low 淡綠)、分類篩選統計、切換檢視 email.csv / predictions.csv / 三個分流 CSV，以及「分類執行紀錄」分頁
- 注意: 取消勾選「跳過已抓過的信」重抓時不會改動 seen_ids.txt；請勿和 read_email.py 同時執行，避免同時寫入 email.csv 或 seen_ids.txt

## A2_message_data

```bash
cd A2_message_data
```

### message_data_CUT.py -> 切分訓練集和測試集 (放 A2_message_data/ 底下執行)
=======
### message_data_CUT.py
- 切分訓練集和測試集 (放 A2_message_data/ 底下執行)
- message_data_CUT.py功能 : 清理前後空白與換行符號後，依「標籤(urgent, normal, low) × 資料類型(中文短訊, 中文長信, 英文)」做 8:2 雙重分層切分，輸出 UTF-8-SIG 的 train.csv(160筆) 和 test_labeled.csv(40筆)
- 固定隨機種子為 42，test_labeled.csv 僅供評估用，不可拿去訓練
>>>>>>> 7c9773b7bdec359d5494c03c91876278c5d1ccd5

```bash
python message_data_CUT.py
```

<<<<<<< HEAD
- message_data_CUT.py功能 : 清理前後空白與換行符號後，依「標籤(urgent, normal, low) × 資料類型(中文短訊, 中文長信, 英文)」做 8:2 雙重分層切分，輸出 UTF-8-SIG 的 train.csv(160筆) 和 test_labeled.csv(40筆)
- 注意: 固定隨機種子為 42；test_labeled.csv 僅供評估用，不可拿去訓練

### check_data.py -> 檢查資料集格式與是否有資料洩漏 (放 A2_message_data/ 底下執行)

=======
### check_data.py 
- 檢查資料集格式與是否有資料洩漏 (放 A2_message_data/ 底下執行)
- check_data.py功能 : 檢查 train.csv 和 test_labeled.csv 的欄位名稱(sender, message, label)、空值、換行符號、標籤合法性、重複筆數、最長字數與各類數量，並驗證兩者零重疊

>>>>>>> 7c9773b7bdec359d5494c03c91876278c5d1ccd5
```bash
python check_data.py
```

### read_email.py 
- 指令列版 Gmail 抓信程式，讀取 email_API/ 的 OAuth 憑證抓取信件 (放 machine_learning/ 底下執行)
- read_email.py功能 : 輸出清理後的信件到 output_data/email/email.csv(含 sender、message 欄位，上限 30 封)，並用 seen_ids.txt 紀錄已抓過的信件 ID；會自動略過附件、純文字過短時改抓 HTML、清除網址／零寬字元／電子報裝飾符號、去除開頭重複主旨並做頭尾截取
- 注意: 首次執行會開瀏覽器授權並產生 token.json；遇到 RefreshError 會自動重新授權，專案在測試狀態下 refresh token 7 天後會過期。credentials.json、token.json 與 output_data/ 內的真實信件資料切勿上傳 Git

<<<<<<< HEAD
- message_data_CUT.py功能 : 清理前後空白與換行符號後，依「標籤(urgent, normal, low) × 資料類型(中文短訊, 中文長信, 英文)」做 8:2 雙重分層切分，輸出 UTF-8-SIG 的 train.csv(160筆) 和 test_labeled.csv(40筆)
- 注意: 固定隨機種子為 42；test_labeled.csv 僅供評估用，不可拿去訓練

### check_data.py -> 檢查資料集格式與是否有資料洩漏 (放 A2_message_data/ 底下執行)

=======
>>>>>>> 7c9773b7bdec359d5494c03c91876278c5d1ccd5
```bash
python check_data.py
```

<<<<<<< HEAD
- check_data.py功能 : 檢查 train.csv 和 test_labeled.csv 的欄位名稱(sender, message, label)、空值、換行符號、標籤合法性、重複筆數、最長字數與各類數量，並驗證兩者零重疊
=======
### email_gui.py 
- 獨立的視窗介面版(GUI) Gmail 抓信與分類檢視程式 (不依賴 read_email.py)
- email_gui.py功能 : 與 read_email.py 共用 email_API/、output_data/email/email.csv 和 seen_ids.txt；於背景執行緒抓信並可自動或手動呼叫 predict.py 分類，表格顯示分類與信心分數(淡紅/淡黃/淡綠區分)、分類篩選統計、切換檢視 email.csv / predictions.csv / 三個分流 CSV，以及「分類執行紀錄」分頁
- 注意: 取消勾選「跳過已抓過的信」重抓時不會改動 seen_ids.txt；請勿和 read_email.py 同時執行，避免同時寫入 email.csv 或 seen_ids.txt

```bash
python email_gui.py
```
>>>>>>> 7c9773b7bdec359d5494c03c91876278c5d1ccd5

## demo
### demo_gui.py
- 課堂上執行的展示版，抓取範例資料，並用gui顯示<br>
```bash
cd machine_learning
```
```bash
python demo_gui.py
<<<<<<< HEAD
=======
```

### predict_for_demo.py
- demo展示抓取範例資料的預測程式<br>

```bash
cd demo
```

```bash
python predict_for_demo.py
>>>>>>> 7c9773b7bdec359d5494c03c91876278c5d1ccd5
```