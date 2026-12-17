import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "label_model.joblib"
TEST_CSV_PATH = BASE_DIR / "test_data" / "test.csv"
OUTPUT_CSV_PATH = BASE_DIR / "target_data" / "predictions.csv"


def normalize_text(value, lower=False) -> str:
    #必須和 train.py 的清理方式完全一致，否則特徵會對不上。
    s = unicodedata.normalize("NFKC", str(value))
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if lower else s


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"找不到模型檔：{MODEL_PATH}。請先執行訓練程式產生模型檔。"
        )

    if not TEST_CSV_PATH.exists():
        raise FileNotFoundError(f"找不到測試資料檔：{TEST_CSV_PATH}")

    # 1. 載入訓練好的模型與特徵轉換器
    bundle = joblib.load(MODEL_PATH)
    vectorizer = bundle["vectorizer"]
    clf = bundle["model"]

    # 2. 讀取 test.csv（需要 sender、message 兩欄；label 欄位有的話會保留，方便對照）
    test_df = pd.read_csv(TEST_CSV_PATH, dtype=str)
    missing = [c for c in ["sender", "message"] if c not in test_df.columns]
    if missing:
        raise ValueError(f"test.csv 缺少欄位：{missing}，請確認欄位名稱。")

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

    # 4. 輸出結果 CSV（先確保輸出資料夾存在）
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"預測完成，共 {len(test_df)} 筆，已輸出：{OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()