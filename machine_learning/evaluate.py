"""
evaluate.py —— B2 評估與比較（放在 machine_learning/ 資料夾，和 train.py 同一層）

用「沒訓練過的測試集」評估訊息分流模型，並和對照組比較。
欄位與標籤沿用專案的格式：sender, message, label（low / normal / urgent）。

比較的模型（同一份測試集）：
  majority   猜多數類（最低門檻）
  rules      簡單關鍵字規則（機器學習有沒有比人寫規則好？）
  tfidf      TF-IDF + LogisticRegression，只看訊息
  tfidf_s    同上，但把寄件人也併進去
  sgd_msg    train.py 的架構，只用訊息（拿掉 sender 的消融實驗）
  sgd_full   train.py 的架構（sender + message），用 train.csv 重新訓練
  ours       已存的模型檔 model/label_model.joblib（實際上線的那個）

輸出到 results/：results.json、summary.md、errors.csv、confusion_matrix.png、
  model_comparison.png（完整 7 根）、model_comparison_simple.png（簡報用 4 根）

用法（在 machine_learning/ 底下）：
  python evaluate.py
  python evaluate.py --train A2_message_data/train.csv --test A2_message_data/test_labeled.csv
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

# 直接沿用 train.py 的清理方式與模型架構，確保評估的就是同一套東西
from train import MODEL_PATH, build_features, make_key, new_classifier, normalize_text

BASE_DIR = Path(__file__).resolve().parent

TEXT_COL, LABEL_COL, SENDER_COL = "message", "label", "sender"
LABELS = ["low", "normal", "urgent"]                 # 混淆矩陣依此順序
LABEL_ZH = {"low": "不重要", "normal": "普通", "urgent": "重要"}
MODEL_ZH = {
    "majority": "猜多數類", "rules": "關鍵字規則", "tfidf": "TF-IDF+LR",
    "tfidf_s": "TF-IDF+LR(含寄件人)", "sgd_msg": "train.py架構(只看訊息)",
    "sgd_full": "train.py架構(重訓)", "ours": "已存模型(實際使用)",
}
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
N_BOOTSTRAP = 500
SEED = 42

DEFAULT_TRAIN = BASE_DIR / "A2_message_data" / "train.csv"
DEFAULT_TEST = BASE_DIR / "A2_message_data" / "test_labeled.csv"
DEFAULT_OUT = BASE_DIR / "results"

# 關鍵字規則（簡單版，只當對照組；可依資料自行調整）
URGENT_KW = ["緊急", "立即", "立刻", "馬上", "盡快", "當天", "今天內", "最後一天", "最後期限",
             "無法", "失敗", "當機", "異常", "盜刷", "凍結", "報警", "urgent", "asap",
             "immediately", "right now", "down", "error"]
LOW_KW = ["優惠", "折扣", "折價", "免運", "限時", "促銷", "推薦", "訂閱", "電子報", "廣告",
          "抽獎", "digest", "newsletter", "unsubscribe"]


# ================================================================ 資料
def load_labeled_csv(path: Path) -> pd.DataFrame:
    """讀 csv，清理方式與 train.py 一致（sender 小寫、全半形統一）。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到檔案：{path}")
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    for col in (SENDER_COL, TEXT_COL, LABEL_COL):
        if col not in df.columns:
            raise ValueError(f"{path.name} 缺少欄位 '{col}'，目前欄位：{list(df.columns)}")
    df = df[[SENDER_COL, TEXT_COL, LABEL_COL]].copy()
    df[SENDER_COL] = df[SENDER_COL].fillna("").map(lambda s: normalize_text(s, lower=True))
    df[TEXT_COL] = df[TEXT_COL].fillna("").map(normalize_text)
    df[LABEL_COL] = df[LABEL_COL].fillna("").map(lambda s: normalize_text(s, lower=True))
    df = df[(df[TEXT_COL] != "") & (df[LABEL_COL] != "")]
    bad = set(df[LABEL_COL]) - set(LABELS)
    if bad:
        raise ValueError(f"{path.name} 出現未定義標籤 {bad}，只允許 {LABELS}")
    return df.reset_index(drop=True)


def data_checks(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """資料品質檢查：分布、重複、洩漏、類別不平均。有問題直接印警告。"""
    leak = sorted(set(train[TEXT_COL]) & set(test[TEXT_COL]))
    info = {
        "n_train": len(train), "n_test": len(test),
        "train_distribution": train[LABEL_COL].value_counts().to_dict(),
        "test_distribution": test[LABEL_COL].value_counts().to_dict(),
        "train_duplicates": int(train.duplicated([SENDER_COL, TEXT_COL]).sum()),
        "test_duplicates": int(test.duplicated([SENDER_COL, TEXT_COL]).sum()),
        "leakage_count": len(leak), "leakage_examples": leak[:10],
    }
    if leak:
        print(f"[警告] {len(leak)} 筆測試訊息也出現在訓練集（資料洩漏），分數會虛高！")
    if info["train_duplicates"] or info["test_duplicates"]:
        print(f"[警告] 重複資料：訓練集 {info['train_duplicates']} 筆、測試集 {info['test_duplicates']} 筆")
    counts = train[LABEL_COL].value_counts()
    missing = [l for l in LABELS if l not in counts.index]
    if missing:
        print(f"[警告] 訓練集沒有這些類別：{missing}")
    elif counts.max() / counts.min() > 3:
        print(f"[警告] 訓練集類別不平均（{counts.max()}/{counts.min()}），結果要小心解讀")
    if len(test) < 60:
        print(f"[提醒] 測試集只有 {len(test)} 筆，一筆約差 {100 / len(test):.1f} 個百分點，請看信賴區間")
    return info


def with_sender(df: pd.DataFrame) -> pd.Series:
    return df[SENDER_COL] + "：" + df[TEXT_COL]


# ================================================================ 模型（fit_predict(train, test) -> (預測, 信心度或None)）
def fp_majority(train, test):
    return np.array([train[LABEL_COL].value_counts().idxmax()] * len(test)), None


def fp_rules(train, test):
    def rule(text):
        t = text.lower()
        if any(k in t for k in URGENT_KW):
            return "urgent"
        if any(k in t for k in LOW_KW):
            return "low"
        return "normal"
    return np.array([rule(t) for t in test[TEXT_COL]]), None


def _tfidf(train, test, use_sender):
    x_tr = with_sender(train) if use_sender else train[TEXT_COL]
    x_te = with_sender(test) if use_sender else test[TEXT_COL]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(vec.fit_transform(x_tr), train[LABEL_COL])
    proba = clf.predict_proba(vec.transform(x_te))
    return clf.classes_[proba.argmax(1)], proba.max(1)


def fp_tfidf(train, test):
    return _tfidf(train, test, False)


def fp_tfidf_sender(train, test):
    return _tfidf(train, test, True)


def _sgd(train, test, features):
    clf = new_classifier(class_weight="balanced")
    clf.fit(features.fit_transform(train[[SENDER_COL, TEXT_COL]]), train[LABEL_COL])
    proba = clf.predict_proba(features.transform(test[[SENDER_COL, TEXT_COL]]))
    return clf.classes_[proba.argmax(1)], proba.max(1)


def fp_sgd_full(train, test):
    """train.py 的 full 模式：sender + message，用訓練集從頭訓練。"""
    return _sgd(train, test, build_features())


def fp_sgd_msg(train, test):
    """同樣的架構但拿掉 sender，只看訊息（消融實驗：寄件人有沒有幫助）。"""
    feat = ColumnTransformer([("message", HashingVectorizer(
        analyzer="char_wb", ngram_range=(1, 3), n_features=2 ** 16, alternate_sign=False), TEXT_COL)])
    return _sgd(train, test, feat)


def predict_ours(test: pd.DataFrame, model_path: Path):
    """評估已存的模型檔。回傳 (預測, 信心度, 模型資訊)；找不到模型回傳 None。
    同時檢查：這個模型訓練時是否看過測試集（增量訓練可能不小心餵過）。"""
    if not model_path or not Path(model_path).exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = joblib.load(model_path)
    meta = dict(bundle.get("meta", {}))
    if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
        print(f"[提醒] 模型是用 sklearn {meta['sklearn_version']} 存的，目前是 {sklearn.__version__}，"
              "版本不同時結果可能不可靠，建議在同一版本重新訓練。")
    seen = bundle.get("registry", {})
    keys = [make_key(s, m) for s, m in zip(test[SENDER_COL], test[TEXT_COL])]
    n_seen = sum(k in seen for k in keys)
    meta["test_rows_seen_in_training"] = n_seen
    if n_seen:
        print(f"[嚴重警告] 已存模型訓練時看過 {n_seen} 筆測試資料！ours 的分數不可信，"
              "請用 python train.py --mode full 重新訓練後再評估。")
    proba = bundle["model"].predict_proba(bundle["vectorizer"].transform(test[[SENDER_COL, TEXT_COL]]))
    return bundle["model"].classes_[proba.argmax(1)], proba.max(1), meta


# ================================================================ 指標
def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "report": classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def bootstrap_ci(y_true, y_pred, n_boot=N_BOOTSTRAP) -> dict:
    """重抽樣 95% 信賴區間：測試集小時，用來誠實呈現不確定性。"""
    rng = np.random.default_rng(SEED)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        accs.append((y_true[idx] == y_pred[idx]).mean())
        f1s.append(f1_score(y_true[idx], y_pred[idx], labels=LABELS, average="macro", zero_division=0))
    return {"accuracy_ci": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "macro_f1_ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]}


def cross_validate_train(fp, train, k=5):
    """只在訓練集上做分層 k 折交叉驗證，看模型穩不穩（不碰測試集）。"""
    if train[LABEL_COL].value_counts().min() < k:
        return None
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    for tr_idx, va_idx in skf.split(train, train[LABEL_COL]):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        pred, _ = fp(tr, va)
        accs.append(accuracy_score(va[LABEL_COL], pred))
        f1s.append(f1_score(va[LABEL_COL], pred, labels=LABELS, average="macro", zero_division=0))
    return {"k": k, "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s))}


def confidence_analysis(y_true, pred, conf) -> list:
    """只接受信心 >= 門檻的預測，其餘轉人工確認。可給 GUI 決定「需人工確認」的門檻。"""
    y_true, pred, conf = np.asarray(y_true), np.asarray(pred), np.asarray(conf)
    rows = []
    for t in THRESHOLDS:
        mask = conf >= t
        n = int(mask.sum())
        rows.append({"threshold": t, "n_accepted": n, "coverage": round(n / len(conf), 4),
                     "accuracy_on_accepted": round(float((y_true[mask] == pred[mask]).mean()), 4) if n else None})
    return rows


def breakdown_by_group(test, pred) -> dict:
    """依訊息長度與語言拆開看準確率，找出模型的弱點。"""
    s = test[TEXT_COL]
    length = pd.cut(s.str.len(), [0, 20, 60, 10_000], labels=["短(≤20字)", "中(21~60字)", "長(>60字)"])
    is_en = s.apply(lambda x: sum(c.isascii() and c.isalpha() for c in x) / max(len(x), 1) > 0.5)
    correct = test[LABEL_COL].to_numpy() == np.asarray(pred)
    out = {"length": {}, "language": {}}
    for g in length.cat.categories:
        m = (length == g).to_numpy()
        if m.sum():
            out["length"][g] = {"n": int(m.sum()), "accuracy": round(float(correct[m].mean()), 4)}
    for name, m in (("英文", is_en.to_numpy()), ("中文", ~is_en.to_numpy())):
        if m.sum():
            out["language"][name] = {"n": int(m.sum()), "accuracy": round(float(correct[m].mean()), 4)}
    return out


def build_error_table(test, pred, conf) -> pd.DataFrame:
    df = test.copy()
    df["predicted"] = pred
    df["confidence"] = np.round(conf, 4) if conf is not None else ""
    df["字數"] = df[TEXT_COL].str.len()
    err = df[df[LABEL_COL] != df["predicted"]].rename(columns={LABEL_COL: "true"}).copy()
    err["原因分類"] = ""   # 人工填：標籤爭議／需看寄件人／句子太短／無關鍵詞／太長／反話 ...
    if conf is not None:
        err = err.sort_values("confidence", ascending=False)
    return err.reset_index(drop=True)


# ================================================================ 輸出
def setup_font():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "Noto Sans TC",
                 "Heiti TC", "Arial Unicode MS", "SimHei"]:
        if name in installed:
            matplotlib.rcParams["font.sans-serif"] = [name]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return True
    print("[提示] 找不到中文字型，圖表改用英文標籤。")
    return False


def save_plots(results: dict, primary: str, out_dir: Path):
    try:
        zh = setup_font()
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] 未安裝 matplotlib（pip install matplotlib），略過圖表。")
        return
    names = [LABEL_ZH[l] if zh else l for l in LABELS]

    cm = np.array(results["models"][primary]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(names)
    ax.set_yticks(range(3)); ax.set_yticklabels(names)
    ax.set_xlabel("預測" if zh else "Predicted"); ax.set_ylabel("真實" if zh else "True")
    ax.set_title(f"混淆矩陣（{MODEL_ZH[primary]}）" if zh else f"Confusion matrix ({primary})")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)

    keys = list(results["models"].keys())
    x = np.arange(len(keys)); w = 0.38
    acc = np.array([results["models"][k]["accuracy"] for k in keys])
    lo = np.array([results["models"][k]["accuracy_ci"][0] for k in keys])
    hi = np.array([results["models"][k]["accuracy_ci"][1] for k in keys])
    f1 = [results["models"][k]["macro_f1"] for k in keys]
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(keys)), 4.5))
    ax.bar(x - w / 2, acc, w, yerr=[acc - lo, hi - acc], capsize=3, label="accuracy (95% CI)")
    ax.bar(x + w / 2, f1, w, label="macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_ZH[k] if zh else k for k in keys], rotation=25, ha="right")
    ax.set_ylim(0, 1.05); ax.legend()
    ax.set_title("模型比較（同一份測試集）" if zh else "Model comparison (same test set)")
    fig.tight_layout(); fig.savefig(out_dir / "model_comparison.png", dpi=150); plt.close(fig)

    save_simple_plot(results, primary, out_dir, zh, plt)


def save_simple_plot(results: dict, primary: str, out_dir: Path, zh: bool, plt):
    """簡報用簡化版：只留 4 根柱子、只看 accuracy，我們的模型用深色標出。"""
    picks = [("majority", "隨便猜\n(永遠猜最多的類別)" if zh else "Always guess\nmajority class"),
             ("rules", "關鍵字規則" if zh else "Keyword rules"),
             ("tfidf_s", "TF-IDF + LR\n(另一種常見做法)" if zh else "TF-IDF + LR\n(alternative)"),
             (primary, "我們的模型" if zh else "Our model")]
    picks = [(k, name) for k, name in picks if k in results["models"]]
    n = results["data"]["n_test"]
    acc = np.array([results["models"][k]["accuracy"] for k, _ in picks])
    lo = np.array([results["models"][k]["accuracy_ci"][0] for k, _ in picks])
    hi = np.array([results["models"][k]["accuracy_ci"][1] for k, _ in picks])
    colors = ["#B8BEC9"] * (len(picks) - 1) + ["#1F3A5F"]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(picks))
    ax.bar(x, acc, 0.55, color=colors, yerr=[acc - lo, hi - acc], capsize=5,
           error_kw={"elinewidth": 1.5, "ecolor": "#333333"})
    for xi, a, h in zip(x, acc, hi):
        ax.text(xi, h + 0.02, f"{a:.0%}\n({int(round(a * n))}/{n})", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels([name for _, name in picks], fontsize=11)
    ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_ylabel("準確率" if zh else "Accuracy")
    ax.set_title("各種做法的準確率（同一份測試集）" if zh else "Accuracy by method (same test set)", fontsize=13)
    ax.text(0.01, 0.98, "黑線：95% 信賴區間（真實準確率可能落在的範圍）" if zh else "Black line: 95% CI",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color="#555555")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / "model_comparison_simple.png", dpi=200); plt.close(fig)


def write_summary_md(results: dict, primary: str, out_dir: Path):
    d = results["data"]
    lines = ["# 評估結果摘要", "",
             f"- 訓練集 {d['n_train']} 筆，測試集 {d['n_test']} 筆",
             f"- 訓練集分布：{d['train_distribution']}",
             f"- 測試集分布：{d['test_distribution']}", "",
             "| 模型 | accuracy | 95% 信賴區間 | macro-F1 | 訓練集 5 折 CV accuracy |",
             "|---|---|---|---|---|"]
    for k, m in results["models"].items():
        cv = results["cross_validation"].get(k)
        cv_s = f"{cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f}" if cv else "—"
        lines.append(f"| {MODEL_ZH[k]} | {m['accuracy']:.3f} | "
                     f"{m['accuracy_ci'][0]:.2f}–{m['accuracy_ci'][1]:.2f} | {m['macro_f1']:.3f} | {cv_s} |")
    lines += ["", f"主要分析模型：{MODEL_ZH[primary]}", "",
              "> 測試集筆數少，信賴區間很寬；模型之間的差距若落在區間內，不能斷定誰比較好。"]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def print_summary(results: dict, primary: str):
    print("\n=== 模型比較（同一份測試集）===")
    print(f"{'模型':<24}{'accuracy':>9}{'95%CI':>14}{'macro-F1':>10}")
    for k, m in results["models"].items():
        ci = f"{m['accuracy_ci'][0]:.2f}-{m['accuracy_ci'][1]:.2f}"
        print(f"{MODEL_ZH[k]:<22}{m['accuracy']:>9.3f}{ci:>14}{m['macro_f1']:>10.3f}")
    pm = results["models"][primary]
    print(f"\n=== 主要模型：{MODEL_ZH[primary]} ===")
    for l in LABELS:
        r = pm["report"][l]
        print(f"{LABEL_ZH[l]:<4}({l:<6}) P={r['precision']:.3f} R={r['recall']:.3f} "
              f"F1={r['f1-score']:.3f} n={int(r['support'])}")
    print("混淆矩陣（列=真實，欄=預測；low, normal, urgent）")
    for l, row in zip(LABELS, pm["confusion_matrix"]):
        print(f"  {l:<8}{row}")
    if results["confidence_analysis"]:
        print("\n=== 信心度門檻分析 ===")
        for r in results["confidence_analysis"]:
            print(f"門檻 {r['threshold']:.1f}  涵蓋率 {r['coverage']:.2f}  "
                  f"接受 {r['n_accepted']:>3} 筆  接受部分準確率 {r['accuracy_on_accepted']}")
    print("\n=== 依長度／語言拆分（主要模型）===")
    for d in results["breakdown"].values():
        for name, v in d.items():
            print(f"  {name:<12} n={v['n']:<3} accuracy={v['accuracy']:.2f}")


# ================================================================ 主流程
def main():
    ap = argparse.ArgumentParser(description="評估訊息分流模型")
    ap.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--model", type=Path, default=MODEL_PATH, help="已存的模型檔")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    train, test = load_labeled_csv(args.train), load_labeled_csv(args.test)
    print(f"訓練集 {len(train)} 筆，測試集 {len(test)} 筆")
    checks = data_checks(train, test)
    y_true = test[LABEL_COL].to_numpy()

    fitters = {"majority": fp_majority, "rules": fp_rules, "tfidf": fp_tfidf,
               "tfidf_s": fp_tfidf_sender, "sgd_msg": fp_sgd_msg, "sgd_full": fp_sgd_full}
    preds = {k: fp(train, test) for k, fp in fitters.items()}

    model_meta = None
    ours = predict_ours(test, args.model)
    if ours is not None:
        preds["ours"] = ours[:2]
        model_meta = ours[2]
    else:
        print(f"[提示] 找不到模型檔 {args.model}，先不評估 ours（請先 python train.py）。")

    primary = "ours" if "ours" in preds else "sgd_full"
    models = {k: {**compute_metrics(y_true, p), **bootstrap_ci(y_true, p)} for k, (p, _) in preds.items()}

    cv = {k: cross_validate_train(fp, train) for k, fp in fitters.items() if k not in ("majority", "rules")}
    cv = {k: v for k, v in cv.items() if v}

    p_pred, p_conf = preds[primary]
    results = {
        "primary_model": primary,
        "model_file_meta": model_meta,
        "data": checks,
        "models": models,
        "cross_validation": cv,
        "confidence_analysis": confidence_analysis(y_true, p_pred, p_conf) if p_conf is not None else [],
        "breakdown": breakdown_by_group(test, p_pred),
    }
    errors = build_error_table(test, p_pred, p_conf)
    results["n_errors"] = len(errors)

    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    errors.to_csv(args.out / "errors.csv", index=False, encoding="utf-8-sig")
    write_summary_md(results, primary, args.out)
    save_plots(results, primary, args.out)

    print_summary(results, primary)
    print(f"\n分錯 {len(errors)} 筆。已輸出到 {args.out}/ (results.json, summary.md, errors.csv, *.png)")


if __name__ == "__main__":
    main()
