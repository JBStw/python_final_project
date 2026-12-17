# Python期末專案
## 成員
01457001: 陳宥宏 <br>
01457003: 詹秉順 <br>
01457025: 許恆睿 <br>
01457045: 陳健恩 <br>

## 分工
(應該可以等GUI生成出來再寫，最後再做個小總結)

## 檔案簡要說明
### machine_learning
- train.py -> 訓練模型 (以下為執行範例)
<br>python train.py --mode full : 預設，每次從頭訓練
<br>python train.py --mode incremental : 只學「從沒看過的新資料」，重複餵同樣資料不會有任何影響

- predict.py -> 預測訊息用的，開發時預設用test_data裡面的資料，要應用時路徑需要換成對應的路徑
- predict.py功能 : 輸出一組資料夾(output_data)裡面有 total(全部資料) 和 分流資料(urgent, normal, low)
<br>注意: 重複執行時 total會覆寫，分流資料會在尾端加上新資料
