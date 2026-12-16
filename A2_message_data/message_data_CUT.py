import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("a2_sender_message_label.csv")

for col in ["sender", "message", "label"]:
    df[col] = df[col].astype(str).str.strip().str.replace(r"[\r\n]+", " ", regex=True)

def detect_type(msg):
    ascii_ratio = sum(ord(c) < 128 for c in msg) / max(len(msg), 1)
    if ascii_ratio > 0.6:
        return "eng"
    return "long_zh" if len(msg) >= 60 else "short_zh"

strat_key = df["label"] + "_" + df["message"].apply(detect_type)

train_df, test_df = train_test_split(
    df[["sender", "message", "label"]],
    test_size=40,
    random_state=42,
    stratify=strat_key,
)

train_df.to_csv("train.csv", index=False, encoding="utf-8-sig")
test_df.to_csv("test_labeled.csv", index=False, encoding="utf-8-sig")
print(f"切分完成：train.csv ({len(train_df)} 筆) / test_labeled.csv ({len(test_df)} 筆)")