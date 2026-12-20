import argparse
import re
import tempfile
import unicodedata
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "label_model.joblib"
TEST_CSV_PATH = BASE_DIR.parent / "output_data" / "email" / "email.csv"

OUTPUT_CSV_PATH = BASE_DIR.parent / "output_data"
OUTPUT_CSV_PATH_ALL = OUTPUT_CSV_PATH / "total" / "predictions.csv"         # 包含所有資料，每次執行覆寫
OUTPUT_CSV_PATH_URGENT = OUTPUT_CSV_PATH / "urgent" / "urgent_message.csv"  # 每次執行追加
OUTPUT_CSV_PATH_NORMAL = OUTPUT_CSV_PATH / "normal" / "normal_message.csv"  # 每次執行追加
OUTPUT_CSV_PATH_LOW = OUTPUT_CSV_PATH / "low" / "low_message.csv"           # 每次執行追加

# 預測出的 label -> 要追加寫入的檔案（鍵必須與訓練資料小寫 label 一致）
LABEL_TO_PATH = {
    "urgent": OUTPUT_CSV_PATH_URGENT,
    "normal": OUTPUT_CSV_PATH_NORMAL,
    "low": OUTPUT_CSV_PATH_LOW,
}


def normalize_text(value, lower=False) -> str:
    # 必須和 train.py 的清理方式完全一致，否則特徵會對不上。
    s = unicodedata.normalize("NFKC", str(value))
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if lower else s


def append_csv(df: pd.DataFrame, path: Path) -> int:
    """把 df 追加到 path 後面；若含 id 欄位則自動略過已存在資料，並回傳實際寫入筆數。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_empty = (not path.exists()) or (path.stat().st_size == 0)
    if not is_empty:
        # 處理只有 BOM 或空白字元的空檔案
        is_empty = not path.read_text(encoding="utf-8-sig").strip()

    if not is_empty:
        old_df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        old_columns = old_df.columns
        if "id" in old_columns and "id" in df.columns:
            existing_ids = set(old_df["id"].dropna())
            df = df[~df["id"].isin(existing_ids)]
            if df.empty:
                return 0
        elif "id" in df.columns and "id" not in old_columns:
            print(
                f"  [警告] {path.name} 的舊檔沒有 id 欄位，無法依 id 去重，"
                "且新資料的 id 等欄位會被對齊舊檔而略過。"
            )
        df = df.reindex(columns=old_columns)
        df.to_csv(path, mode="a", header=False, index=False, encoding="utf-8-sig")
        return len(df)
    else:
        df.to_csv(path, mode="w", header=True, index=False, encoding="utf-8-sig")
        return len(df)


def classify_messages(test_df):
    """分類記憶體中的資料，保留原始欄位，不寫入信箱檔案。"""
    test_df = test_df.copy()
    # 1. 載入訓練好的模型與特徵轉換器
    bundle = joblib.load(MODEL_PATH)
    vectorizer = bundle["vectorizer"]
    clf = bundle["model"]

    missing = [c for c in ["sender", "message"] if c not in test_df.columns]
    if missing:
        raise ValueError(f"資料缺少欄位：{missing}，請確認欄位名稱。")

    # 保留原始資料列；另建一份清理過的副本給模型使用
    features = pd.DataFrame(
        {
            "sender": test_df["sender"].fillna("").map(lambda s: normalize_text(s, lower=True)),
            "message": test_df["message"].fillna("").map(normalize_text),
        }
    )
    X_test = vectorizer.transform(features)

    # 3. 預測 label
    test_df["predicted_label"] = clf.predict(X_test)

    # 附上最高類別的信心機率（方便人工抽查）
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_test)
        test_df["confidence"] = probs.max(axis=1).round(4)

    return test_df


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到模型檔：{MODEL_PATH}。請先執行訓練程式產生模型檔。"
        )

    if not TEST_CSV_PATH.exists():
        raise FileNotFoundError(f"找不到測試資料檔：{TEST_CSV_PATH}")

    # 2. 讀取 email.csv（需要 sender、message 兩欄）
    try:
        test_df = pd.read_csv(TEST_CSV_PATH, dtype=str, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        print("email.csv 為空白檔，略過預測。")
        return

    if test_df.empty:
        print("email.csv 沒有待預測的信件，略過預測。")
        return

    test_df = classify_messages(test_df)

    # 4. 輸出結果 CSV
    # 4-1. 總表：包含本次抓取的所有資料，每次執行覆寫
    OUTPUT_CSV_PATH_ALL.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(OUTPUT_CSV_PATH_ALL, index=False, encoding="utf-8-sig")
    print(f"預測完成，共 {len(test_df)} 筆，總表已輸出：{OUTPUT_CSV_PATH_ALL}")

    # 4-2. 依預測結果分流：每次執行追加到對應檔案後面（依 id 去重）
    for label, path in LABEL_TO_PATH.items():
        subset = test_df[test_df["predicted_label"] == label]
        if subset.empty:
            print(f"  {label}: 0 筆，略過")
            continue
        added = append_csv(subset, path)
        skipped = len(subset) - added
        if added == 0:
            print(f"  {label}: 新增 0 筆（略過 {skipped} 筆重複）")
        elif skipped > 0:
            print(f"  {label}: 新增 {added} 筆（略過 {skipped} 筆重複），已追加到 {path}")
        else:
            print(f"  {label}: 新增 {added} 筆，已追加到 {path}")

    # 預測出的 label 若不在分流表裡（例如 label 名稱不一致），提醒使用者
    unrouted = test_df[~test_df["predicted_label"].isin(LABEL_TO_PATH.keys())]
    if not unrouted.empty:
        labels = sorted(unrouted["predicted_label"].unique())
        print(
            f"[警告] {len(unrouted)} 筆預測為 {labels}，不在分流表中，只存在總表。"
            "請檢查 LABEL_TO_PATH 的名稱是否和訓練資料的 label 一致。"
        )


def run_demo(dataset):
    """先預測，再對答案。範例輸出和 Gmail 信箱分開儲存。"""
    inputs = {
        "40": BASE_DIR / "A2_message_data" / "test_labeled.csv",
        "60": BASE_DIR / "demo_data" / "demo_test_labeled.csv",
    }
    data = pd.read_csv(inputs[dataset], encoding="utf-8-sig", dtype=str).fillna("")
    if len(data) != int(dataset) or not data["label"].isin(LABEL_TO_PATH).all():
        raise ValueError("範例資料筆數或標籤有誤，請檢查測試檔。")

    # 分類器只拿到寄件人與訊息，人工標籤留到最後才加入。
    results = classify_messages(data[["sender", "message"]])
    results["label"] = data["label"]
    correct = (results["predicted_label"] == results["label"]).sum()
    output = OUTPUT_CSV_PATH / "demo" / f"predictions_{dataset}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        results.to_csv(path, index=False, encoding="utf-8-sig")
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    print(f"答對 {correct}/{len(data)} 筆，準確率 {correct / len(data):.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", choices=["40", "60"])
    args = parser.parse_args()
    if args.demo:
        run_demo(args.demo)
    else:
        main()
