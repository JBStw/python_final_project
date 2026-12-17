#用 sender + message 預測 label 的訓練程式。

#兩種模式：
#  python train.py --mode full          # 預設。每次用「去重後的全部資料」從頭訓練（最穩）
#  python train.py --mode incremental   # 只學「從沒看過的新資料」，重複餵同樣資料不會有任何影響
#
import argparse
import os
import re
import tempfile
import unicodedata
import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV_PATH = BASE_DIR.parent / "A2_message_data" / "train.csv"
MODEL_PATH = BASE_DIR / "model" / "label_model.joblib"

REQUIRED_COLUMNS = ["sender", "message", "label"]


# ---------------------------------------------------------------- 資料處理
def normalize_text(value, lower=False) -> str:
    #全半形統一(NFKC)、壓縮空白、去頭尾空白。
    s = unicodedata.normalize("NFKC", str(value))
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if lower else s


def make_key(sender: str, message: str) -> str:
    #一筆資料的唯一識別：sender + message（不含 label）。
    raw = f"{sender}\x1f{message}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"train.csv 缺少欄位：{missing}（需要 {REQUIRED_COLUMNS}）")

    df = df[REQUIRED_COLUMNS].copy()
    df["sender"] = df["sender"].fillna("").map(lambda s: normalize_text(s, lower=True))
    df["message"] = df["message"].fillna("").map(normalize_text)
    df["label"] = df["label"].fillna("").map(lambda s: normalize_text(s, lower=True))
    df = df[(df["message"] != "") & (df["label"] != "")]
    if df.empty:
        raise ValueError("清理後沒有資料，請檢查 sender/message/label 欄位。")

    df["key"] = [make_key(s, m) for s, m in zip(df["sender"], df["message"])]

    # 同一個 (sender, message) 出現多次 → 只留一筆；若標籤互相矛盾，以最後一筆為準並警告
    conflict = df.groupby("key")["label"].nunique()
    n_conflict = int((conflict > 1).sum())
    if n_conflict:
        print(f"[警告] 有 {n_conflict} 筆相同 sender+message 卻標了不同 label，以 CSV 最後一筆為準。")
    before = len(df)
    df = df.drop_duplicates(subset="key", keep="last").reset_index(drop=True)
    print(f"資料筆數：{before} → 去重後 {len(df)}")
    return df


# ---------------------------------------------------------------- 模型元件
def build_features() -> ColumnTransformer:
    #sender、message 各自獨立的 hashing 特徵，再拼接。HashingVectorizer 無狀態，可用於增量訓練。
    return ColumnTransformer(
        [
            ("sender", HashingVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                                         n_features=2**14, alternate_sign=False), "sender"),
            ("message", HashingVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                                          n_features=2**16, alternate_sign=False), "message"),
        ]
    )


def new_classifier(**kwargs) -> SGDClassifier:
    return SGDClassifier(loss="log_loss", random_state=42, **kwargs)


def balanced_weights(counts: Counter) -> dict:
    #用「累積」類別數量算 balanced 權重：n_total / (n_classes * n_c)。
    total = sum(counts.values())
    k = len(counts)
    return {c: total / (k * n) for c, n in counts.items()}


def save_bundle(bundle: dict) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle["meta"] = {
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_samples_seen": len(bundle["registry"]),
        "class_counts": dict(bundle["class_counts"]),
    }
    # 先寫暫存檔再替換，避免寫到一半失敗把舊模型弄壞
    fd, tmp_name = tempfile.mkstemp(dir=MODEL_PATH.parent, suffix=".tmp")
    os.close(fd)
    try:
        joblib.dump(bundle, tmp_name)
        os.replace(tmp_name, MODEL_PATH)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def print_report(y_true, y_pred, title):
    print(f"=== {title} ===")
    print(classification_report(y_true, y_pred, zero_division=0))


# ---------------------------------------------------------------- 模式 A：每次從頭訓練
def train_full(df: pd.DataFrame) -> None:
    X = df[["sender", "message"]]
    y = df["label"]
    n_classes = y.nunique()
    if n_classes < 2:
        raise ValueError("label 只有一種類別，無法訓練分類器。")

    val_size = int(round(len(df) * 0.2))
    can_validate = y.value_counts().min() >= 2 and val_size >= n_classes
    if can_validate:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=val_size, random_state=42, stratify=y
        )
        feat = build_features().fit(X_tr)
        clf = new_classifier(class_weight="balanced").fit(feat.transform(X_tr), y_tr)
        # 這份報告來自「沒看過驗證集」的模型，數字可信
        print_report(y_val, clf.predict(feat.transform(X_val)), "驗證集評估（模型未看過這些資料）")
    else:
        print("資料量太少或某類別少於 2 筆，略過驗證集。")

    # 最終模型：用全部（已去重）資料重新訓練。fit 支援 class_weight="balanced"，不需手動處理
    feat = build_features().fit(X)
    clf = new_classifier(class_weight="balanced").fit(feat.transform(X), y)

    save_bundle(
        {
            "vectorizer": feat,
            "model": clf,
            "classes": clf.classes_,
            "registry": dict(zip(df["key"], df["label"])),
            "class_counts": Counter(y),
        }
    )
    print("全新模型建立完成（full 模式），已輸出模型檔。")


# ---------------------------------------------------------------- 模式 B：只學沒看過的新資料
def train_incremental(df: pd.DataFrame, epochs: int) -> None:
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        feat, clf = bundle["vectorizer"], bundle["model"]
        registry: dict = bundle["registry"]
        counts: Counter = Counter(bundle["class_counts"])
        known_classes = np.array(clf.classes_)
        first_time = False
        print(f"載入舊模型：已看過 {len(registry)} 筆資料")
    else:
        feat = build_features().fit(df[["sender", "message"]])
        clf = new_classifier()
        registry, counts = {}, Counter()
        known_classes = np.array(sorted(df["label"].unique()))
        first_time = True
        print("未偵測到舊模型，建立新模型。")

    # 1) 過濾：只留下從沒學過的資料 → 重複餵資料不會再被重複學習
    is_new = ~df["key"].isin(registry.keys())
    new = df[is_new].copy()
    seen = df[~is_new]
    # 看過、但標籤被改掉的資料：partial_fit 無法「忘記」舊標籤，只能警告
    changed = seen[seen["label"] != seen["key"].map(registry)]
    if len(changed):
        print(f"[警告] {len(changed)} 筆資料的 label 與模型當初學的不同，增量模式無法修正，"
              f"請改用 --mode full 重新訓練。")
    print(f"本次資料 {len(df)} 筆：新資料 {len(new)} 筆、已學過 {len(seen)} 筆（略過）")
    if new.empty:
        print("沒有新資料，模型不更新。")
        return

    # 2) 新標籤檢查：SGDClassifier 第一次 partial_fit 之後類別就固定了
    unknown = set(new["label"]) - set(known_classes)
    if unknown:
        raise ValueError(f"出現模型沒見過的新 label：{sorted(unknown)}。"
                         f"增量模式不能新增類別，請改用 --mode full。")

    X_new = feat.transform(new[["sender", "message"]])
    y_new = new["label"]

    # 3) 先評估再訓練（prequential）：新資料在被學習之前先拿來測，沒有資料洩漏
    if not first_time:
        print_report(y_new, clf.predict(X_new), "新資料評估（模型學習這批資料之前的表現）")

    # 4) 用「累積」類別數量算權重，透過 sample_weight 處理不平衡（partial_fit 不支援 class_weight="balanced"）
    counts.update(y_new)
    for c in known_classes:
        counts.setdefault(c, 0)
    weights = balanced_weights(Counter({c: n for c, n in counts.items() if n > 0}))
    sample_weight = y_new.map(lambda c: weights[c]).to_numpy()

    rng = np.random.default_rng(42)
    for _ in range(epochs):
        order = rng.permutation(len(new))
        clf.partial_fit(X_new[order], y_new.to_numpy()[order],
                        classes=known_classes, sample_weight=sample_weight[order])

    registry.update(zip(new["key"], new["label"]))
    save_bundle(
        {
            "vectorizer": feat,
            "model": clf,
            "classes": clf.classes_,
            "registry": registry,
            "class_counts": counts,
        }
    )
    print(f"接續訓練完成（incremental 模式），本次學了 {len(new)} 筆新資料。")


# ---------------------------------------------------------------- 預測
def predict(sender: str, message: str, top_k: int = 3):
    #載入模型並預測單筆資料，回傳機率最高的前幾個 label。
    bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame(
        {"sender": [normalize_text(sender, lower=True)], "message": [normalize_text(message)]}
    )
    proba = bundle["model"].predict_proba(bundle["vectorizer"].transform(row))[0]
    order = np.argsort(proba)[::-1][:top_k]
    return [(bundle["model"].classes_[i], float(proba[i])) for i in order]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "incremental"], default="full")
    parser.add_argument("--epochs", type=int, default=3, help="incremental 模式對新資料的訓練輪數")
    args = parser.parse_args()

    if not TRAIN_CSV_PATH.exists():
        raise FileNotFoundError(f"找不到訓練資料檔：{TRAIN_CSV_PATH}")

    df = load_and_clean_data(TRAIN_CSV_PATH)
    if args.mode == "full":
        train_full(df)
    else:
        train_incremental(df, args.epochs)


if __name__ == "__main__":
    main()