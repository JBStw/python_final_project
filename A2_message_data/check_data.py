import pandas as pd

REQUIRED_COLS = ["sender", "message", "label"]
VALID_LABELS = {"urgent", "normal", "low"}

def check_csv(path):
    print(f"=== 檢查 {path} ===")
    df = pd.read_csv(path)
    assert list(df.columns) == REQUIRED_COLS, f"欄位不符：{list(df.columns)}"
    for col in REQUIRED_COLS:
        empty = df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum()
        newlines = df[col].astype(str).str.contains(r"[\r\n]").sum()
        assert empty == 0, f"{col} 有 {empty} 筆空值"
        assert newlines == 0, f"{col} 有 {newlines} 筆含換行符號"
    invalid = set(df["label"].unique()) - VALID_LABELS
    assert not invalid, f"出現未定義標籤：{invalid}"
    dup = df.duplicated(subset=["sender", "message"]).sum()
    assert dup == 0, f"檔案內有 {dup} 筆重複資料"
    print(f"✅ 通過 | 總筆數：{len(df)} | 最長訊息：{df['message'].str.len().max()} 字")
    print(df["label"].value_counts().to_dict(), "\n")
    return df

if __name__ == "__main__":
    train_df = check_csv("train.csv")
    test_df = check_csv("test_labeled.csv")

    overlap = set(train_df["message"]) & set(test_df["message"])
    assert len(overlap) == 0, f"⚠️ 資料洩漏！發現 {len(overlap)} 筆同時出現在 train 與 test"
    print("✅ 資料洩漏檢查通過：train.csv 與 test_labeled.csv 零重疊！")