"""課堂展示專用 GUI。

只讀取既有測試集與模型，不登入 Gmail、不訓練模型，
也不呼叫或更改組員的 read_email.py / email_gui.py / predict.py。
"""
import hashlib
import os
import queue
import re
import threading
import tkinter as tk
import unicodedata
from pathlib import Path
from tkinter import font as tkfont, messagebox, scrolledtext, ttk

import joblib
import pandas as pd
import sklearn


BASE = Path(__file__).resolve().parent
MODEL = BASE / "model" / "label_model.joblib"
DATASETS = {
    "40": ("原始測試集", BASE / "A2_message_data" / "test_labeled.csv"),
    "60": ("示範測試集", BASE / "demo_data" / "demo_test_labeled.csv"),
}
OUTPUT = BASE.parent / "output_data" / "demo"
LABELS = {"urgent": "緊急", "normal": "一般", "low": "低優先"}
COLORS = {
    "urgent": ("#FDECEC", "#9B1C1C"),
    "normal": ("#FEF7E0", "#805800"),
    "low": ("#EEF6EE", "#286638"),
}


def normalize_text(value, lower=False):
    # 與組員 train.py / predict.py 使用的前處理一致。
    s = unicodedata.normalize("NFKC", str(value))
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower() if lower else s


def evaluate_demo(dataset):
    """只用 sender 與 message 預測，最後再與人工標籤比對。"""
    _, path = DATASETS[dataset]
    if not MODEL.is_file():
        raise FileNotFoundError(f"找不到已訓練模型：{MODEL}")
    if not path.is_file():
        raise FileNotFoundError(f"找不到測試集：{path}")
    data = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    required = ["sender", "message", "label"]
    if not set(required).issubset(data.columns):
        raise ValueError("測試集需要 sender、message、label 欄位。")
    data = data[required].copy()
    data["label"] = data["label"].map(lambda s: normalize_text(s, lower=True))
    if data.empty or not data["label"].isin(LABELS).all():
        raise ValueError("測試集為空或包含無效標籤。")
    if len(data) != int(dataset):
        raise ValueError(f"測試集實際為 {len(data)} 筆，與預期 {dataset} 筆不同。")
    features = pd.DataFrame({
        "sender": data["sender"].map(lambda s: normalize_text(s, lower=True)),
        "message": data["message"].map(normalize_text),
    })
    if (features["message"] == "").any():
        raise ValueError("測試集包含空白訊息。")

    bundle = joblib.load(MODEL)
    model = bundle["model"]
    X = bundle["vectorizer"].transform(features)
    data["predicted_label"] = model.predict(X)
    if not data["predicted_label"].isin(LABELS).all():
        raise ValueError("模型產生未定義的分類標籤。")
    data["confidence"] = model.predict_proba(X).max(axis=1).round(4)
    data["correct"] = data["label"] == data["predicted_label"]

    # 沿用 train.py 的資料指紋，提醒可能的訓練／測試資料重疊。
    registry = bundle.get("registry")
    overlap = None
    if registry is not None:
        overlap = sum(
            hashlib.sha1(f"{s}\x1f{m}".encode("utf-8")).hexdigest() in registry
            for s, m in zip(features["sender"], features["message"])
        )
    version = bundle.get("meta", {}).get("sklearn_version", "")
    return data, overlap, version


class DemoGUI:
    def __init__(self, root):
        self.root = root
        root.title("訊息優先度分類系統｜課堂展示")
        width = min(1240, root.winfo_screenwidth() - 40)
        height = min(780, root.winfo_screenheight() - 90)
        root.geometry(f"{width}x{height}")
        root.minsize(min(940, width), min(570, height))
        self.dataset = None
        self.data = None
        self.rows = {}
        self.busy = False
        self.events = queue.Queue()
        self.sort_col = None
        self.reverse = False
        self.search = tk.StringVar()
        self.label = tk.StringVar(value="全部")
        self.errors = tk.BooleanVar(value=False)
        self.dataset_text = tk.StringVar(value="選擇測試集")
        self.stats = tk.StringVar(value="")
        self.score = tk.StringVar(value="—")
        self.status = tk.StringVar(value="就緒")
        self.visible_count = tk.StringVar(value="顯示 0 / 0 筆")
        self.warning = tk.StringVar()
        self.columns = [
            ("sender", "寄件者", 130, "w"),
            ("message", "訊息內容", 430, "w"),
            ("predicted_label", "模型預測", 108, "center"),
            ("confidence", "信心分數", 104, "center"),
            ("label", "人工標註", 108, "center"),
            ("correct", "比對", 80, "center"),
        ]
        self.configure_style()
        self.build()
        for var in (self.search, self.label, self.errors):
            var.trace_add("write", lambda *_: self.refresh())
        root.after(80, self.poll)
        root.after(150, lambda: self.start("40"))

    def configure_style(self):
        family = "Microsoft JhengHei UI" if os.name == "nt" else "Noto Sans CJK TC"
        self.detail_font = (family, -16)
        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family=family, size=-15)
        self.root.configure(bg="#F4F6F9")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background="#F4F6F9", foreground="#26344C", font=(family, -15))
        style.configure("Header.TFrame", background="#24314A")
        style.configure("Title.TLabel", background="#24314A", foreground="white",
                        font=(family, -21, "bold"))
        style.configure("Header.TButton", background="#405474", foreground="white",
                        padding=(12, 8), borderwidth=0)
        style.map("Header.TButton", background=[("pressed", "#14756E"),
                  ("active", "#516C90"), ("disabled", "#55627A")])
        style.configure("Dataset.TLabel", font=(family, -18, "bold"))
        style.configure("Score.TLabel", foreground="#096A60", font=(family, -21, "bold"))
        style.configure("Warn.TLabel", foreground="#9B421C", font=(family, -13))
        style.configure("Treeview", rowheight=34, fieldbackground="white", background="white",
                        borderwidth=0, font=(family, -15))
        style.configure("Treeview.Heading", background="#E2E8F0",
                        font=(family, -15, "bold"), padding=6)
        style.map("Treeview", background=[("selected", "#304868")],
                  foreground=[("selected", "white")])

    def build(self):
        top = ttk.Frame(self.root, style="Header.TFrame", padding=(16, 12))
        top.pack(fill="x")
        ttk.Label(top, text="訊息優先度分類｜展示版", style="Title.TLabel").pack(side="left")
        self.buttons = {}
        for dataset, (name, _) in DATASETS.items():
            button = ttk.Button(top, text=f"{name} {dataset} 筆", style="Header.TButton",
                                command=lambda n=dataset: self.start(n))
            button.pack(side="left", padx=(10, 0))
            self.buttons[dataset] = button
        self.export_button = ttk.Button(top, text="匯出 Demo CSV", style="Header.TButton",
                                        command=self.export)
        self.export_button.pack(side="right")
        self.export_button.state(["disabled"])

        summary = ttk.Frame(self.root, padding=(18, 14, 18, 4))
        summary.pack(fill="x")
        ttk.Label(summary, textvariable=self.dataset_text, style="Dataset.TLabel").pack(side="left")
        ttk.Label(summary, textvariable=self.stats).pack(side="left", padx=15)
        ttk.Label(summary, textvariable=self.score, style="Score.TLabel").pack(side="right")
        ttk.Label(self.root, textvariable=self.warning, style="Warn.TLabel", padding=(18, 0)).pack(fill="x")

        filters = ttk.Frame(self.root, padding=(18, 8, 18, 8))
        filters.pack(fill="x")
        for value, name in [("全部", "全部"), *LABELS.items()]:
            ttk.Radiobutton(filters, text=name, variable=self.label,
                            value=value).pack(side="left", padx=(0, 7))
        ttk.Checkbutton(filters, text="只看誤判", variable=self.errors).pack(side="left", padx=(8, 0))
        ttk.Label(filters, textvariable=self.visible_count).pack(side="right")
        ttk.Button(filters, text="清除", command=lambda: self.search.set("")).pack(side="right", padx=5)
        ttk.Entry(filters, textvariable=self.search, width=18).pack(side="right")
        ttk.Label(filters, text="搜尋").pack(side="right", padx=5)

        panes = ttk.PanedWindow(self.root, orient="vertical")
        panes.pack(fill="both", expand=True, padx=14, pady=(0, 8))
        table = ttk.Frame(panes)
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(table, columns=[c[0] for c in self.columns],
                                 show="headings", selectmode="browse")
        for col, title, width, anchor in self.columns:
            self.tree.heading(col, text=title, command=lambda key=col: self.sort(key))
            self.tree.column(col, width=width, minwidth=70, anchor=anchor,
                             stretch=(col == "message"))
        for label, (bg, fg) in COLORS.items():
            self.tree.tag_configure(label, background=bg, foreground=fg)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
        self.tree.bind("<<TreeviewSelect>>", self.select_row)
        panes.add(table, weight=3)

        detail = ttk.LabelFrame(panes, text="訊息詳情", padding=6)
        self.detail = scrolledtext.ScrolledText(detail, wrap="word", height=6,
                                               font=self.detail_font, relief="flat", padx=12, pady=8)
        self.detail.pack(fill="both", expand=True)
        self.detail.configure(state="disabled")
        panes.add(detail, weight=1)
        ttk.Label(self.root, textvariable=self.status, padding=(18, 6)).pack(fill="x")

    def start(self, dataset):
        if self.busy:
            return
        self.busy = True
        self.status.set("正在載入模型並預測…")
        for button in [*self.buttons.values(), self.export_button]:
            button.state(["disabled"])

        def worker():
            try:
                self.events.put(("done", dataset, evaluate_demo(dataset)))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            event = self.events.get_nowait()
        except queue.Empty:
            self.root.after(80, self.poll)
            return
        self.busy = False
        for button in self.buttons.values():
            button.state(["!disabled"])
        if event[0] == "done":
            _, self.dataset, (self.data, overlap, version) = event
            total = len(self.data)
            correct = int(self.data["correct"].sum())
            self.dataset_text.set(f"{DATASETS[self.dataset][0]} · {total} 筆")
            self.stats.set("預測分布   " + "   ｜   ".join(
                f"{name} {int((self.data['predicted_label'] == key).sum())}"
                for key, name in LABELS.items()))
            self.score.set(f"答對 {correct} / {total} 　準確率 {correct / total:.1%}")
            notes = []
            if overlap:
                notes.append(f"警告：模型曾看過 {overlap} 筆測試資料，準確率可能偏高。")
            if version and version != sklearn.__version__:
                notes.append(f"模型 sklearn {version}；目前 {sklearn.__version__}，請留意版本相容性。")
            self.warning.set("  ".join(notes))
            self.label.set("全部")
            self.search.set("")
            self.errors.set(False)
            self.refresh()
            self.status.set("分類完成。此展示不讀取或寫入 Gmail 信件。")
        else:
            self.status.set("預測失敗")
            messagebox.showerror("預測失敗", event[1], parent=self.root)
        if self.data is not None:
            self.export_button.state(["!disabled"])
        self.root.after(80, self.poll)

    def sort(self, key):
        self.reverse = not self.reverse if self.sort_col == key else False
        self.sort_col = key
        for col, title, _, _ in self.columns:
            arrow = (" ▼" if self.reverse else " ▲") if col == key else ""
            self.tree.heading(col, text=title + arrow)
        self.refresh()

    def refresh(self):
        if self.data is None:
            return
        visible = self.data
        if self.errors.get():
            visible = visible[~visible["correct"]]
        if self.label.get() in LABELS:
            visible = visible[visible["predicted_label"] == self.label.get()]
        keyword = self.search.get().strip().casefold()
        if keyword and not visible.empty:
            visible = visible[visible.apply(
                lambda r: any(keyword in str(r[k]).casefold()
                              for k in ("sender", "message", "predicted_label", "label")),
                axis=1)]
        if self.sort_col:
            visible = visible.sort_values(self.sort_col, ascending=not self.reverse, kind="stable")
        self.tree.delete(*self.tree.get_children())
        self.rows.clear()
        for row in visible.to_dict("records"):
            label = row["predicted_label"]
            item = self.tree.insert("", "end", values=(
                row["sender"], " ".join(row["message"].split()),
                LABELS[label], f"{row['confidence']:.1%}",
                LABELS[row["label"]], "正確" if row["correct"] else "誤判",
            ), tags=(label,))
            self.rows[item] = row
        self.visible_count.set(f"顯示 {len(visible)} / {len(self.data)} 筆")
        if self.rows:
            first = next(iter(self.rows))
            self.tree.selection_set(first)
            self.show_detail(self.rows[first])
        else:
            self.show_detail(None)

    def select_row(self, _event):
        selected = self.tree.selection()
        if selected:
            self.show_detail(self.rows.get(selected[0]))

    def show_detail(self, row):
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        if row:
            self.detail.insert("1.0",
                f"寄件者：{row['sender']}    模型預測：{LABELS[row['predicted_label']]}    "
                f"信心分數：{row['confidence']:.1%}    人工標註：{LABELS[row['label']]}\n\n"
                f"{row['message']}")
        self.detail.configure(state="disabled")

    def export(self):
        if self.data is None or self.busy:
            return
        # 固定寫入獨立 demo 資料夾，不覆蓋 Gmail 或分類分流 CSV。
        try:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            path = OUTPUT / f"demo_predictions_{self.dataset}.csv"
            self.data.to_csv(path, index=False, encoding="utf-8-sig")
            self.status.set(f"已匯出：{path}")
        except Exception as exc:
            messagebox.showerror("匯出失敗", str(exc), parent=self.root)


if __name__ == "__main__":
    root = tk.Tk()
    DemoGUI(root)
    root.mainloop()
