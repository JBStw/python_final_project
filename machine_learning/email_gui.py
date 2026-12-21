import base64
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, scrolledtext, ttk

import pandas as pd
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# ===== 路徑與參數設定（與 read_email.py / predict.py 對齊） =====
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DATA_DIR = BASE_DIR.parent / "output_data"
EMAIL_DIR = OUTPUT_DATA_DIR / "email"
EMAIL_OUTPUT = EMAIL_DIR / "email.csv"
SEEN_IDS_FILE = EMAIL_DIR / "seen_ids.txt"
CREDENTIALS_FILE = BASE_DIR / "email_API" / "credentials.json"
TOKEN_FILE = BASE_DIR / "email_API" / "token.json"

PREDICT_SCRIPT = BASE_DIR / "predict.py"
PREDICTIONS_OUTPUT = OUTPUT_DATA_DIR / "total" / "predictions.csv"
URGENT_OUTPUT = OUTPUT_DATA_DIR / "urgent" / "urgent_message.csv"
NORMAL_OUTPUT = OUTPUT_DATA_DIR / "normal" / "normal_message.csv"
LOW_OUTPUT = OUTPUT_DATA_DIR / "low" / "low_message.csv"

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
DEFAULT_MAX_RESULTS = 30
DEFAULT_QUERY = "is:inbox"
MAX_BODY_CHARS = 250
MIN_PLAIN_LEN = 20

BASE_COLUMNS = [
    "id", "thread_id", "from", "sender", "to",
    "subject", "date", "labels", "snippet", "body", "message",
]
PRED_COLUMNS = ["predicted_label", "confidence"]
ALL_COLUMNS = BASE_COLUMNS + PRED_COLUMNS

QUERY_PRESETS = (
    "is:inbox",
    "is:inbox is:unread",
    "is:inbox newer_than:2d",
    "is:inbox newer_than:7d",
    "is:inbox newer_than:30d",
    "",
)

SOURCE_OPTIONS = [
    ("email.csv（含對應分類）", EMAIL_OUTPUT, True),
    ("predictions.csv（本次總表）", PREDICTIONS_OUTPUT, False),
    ("urgent_message.csv（累計緊急）", URGENT_OUTPUT, False),
    ("normal_message.csv（累計一般）", NORMAL_OUTPUT, False),
    ("low_message.csv（累計低優先）", LOW_OUTPUT, False),
]

# ===== 視覺配色與標籤（沿用 demo_gui.py 設計語言） =====
BG_APP = "#F4F6F9"
BG_CARD = "#FFFFFF"
BG_HEADER = "#24314A"
BG_FOOTER = "#E9EEF4"
BORDER_SUBTLE = "#DCE3EC"
FG_PRIMARY = "#26344C"
FG_MUTED = "#5A6B82"
ACCENT_TEAL = "#096A60"

LABELS = {"urgent": "緊急", "normal": "一般", "low": "低優先"}
LABEL_ORDER = {"urgent": 0, "normal": 1, "low": 2}
LABEL_FILTER_OPTIONS = [
    ("全部", "全部"),
    ("urgent", "緊急"),
    ("normal", "一般"),
    ("low", "低優先"),
    ("未分類", "未分類"),
]
COLORS = {
    "urgent": ("#FDECEC", "#9B1C1C"),
    "normal": ("#FEF7E0", "#805800"),
    "low": ("#EEF6EE", "#286638"),
    "unclassified": ("#FFFFFF", "#5A6577"),
    "other": ("#EEF2FF", "#3730A3"),
}


class _HTMLTextExtractor(HTMLParser):
    """移除 head/script/style 與 HTML 標籤，只保留純文字。"""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks = []

    def handle_starttag(self, tag, attrs):
        if tag in ("head", "script", "style"):
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in ("head", "script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self):
        return _clean_text(" ".join(self._chunks))


def _pick_font_family(root):
    available = set(tkfont.families(root))
    if os.name == "nt":
        candidates = ["Microsoft JhengHei UI", "Microsoft JhengHei", "Segoe UI"]
    elif sys.platform == "darwin":
        candidates = ["PingFang TC", "Heiti TC", "Hiragino Sans GB", "Helvetica Neue"]
    else:
        candidates = ["Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei", "DejaVu Sans"]
    for name in candidates:
        if name in available:
            return name
    return tkfont.nametofont("TkDefaultFont").cget("family")


def _decode_b64(data):
    return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")


def _clean_text(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", text or "")
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
    text = re.sub(r"[■□●○◆◇▸►▲△▼▽♪♫★☆─━—═│┃]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _truncate_head_tail(text, max_chars=MAX_BODY_CHARS):
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head
    return f"{text[:head]} ... {text[-tail:]}"


def _clean_sender(raw_from):
    if not raw_from:
        return "未知"
    name = raw_from.split("<")[0].strip().strip('"').strip("'")
    return name or raw_from.strip()


def _html_to_text(html_str):
    parser = _HTMLTextExtractor()
    parser.feed(html_str)
    parser.close()
    return parser.get_text()


def _load_seen_ids(skip_seen):
    if not skip_seen or not SEEN_IDS_FILE.exists():
        return set()
    return {
        line.strip()
        for line in SEEN_IDS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _save_seen_ids(seen_ids):
    EMAIL_DIR.mkdir(parents=True, exist_ok=True)
    SEEN_IDS_FILE.write_text("\n".join(sorted(seen_ids)), encoding="utf-8")


def _count_seen_ids():
    if not SEEN_IDS_FILE.exists():
        return 0
    return sum(
        1 for line in SEEN_IDS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _date_sort_key(date_str):
    if not date_str:
        return float("-inf")
    try:
        dt = parsedate_to_datetime(date_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (TypeError, ValueError, IndexError, OverflowError):
        return float("-inf")


def _label_sort_key(label):
    s = (label or "").strip()
    if s in LABEL_ORDER:
        return (LABEL_ORDER[s], s)
    if s:
        return (3, s.casefold())
    return (4, "")


def _confidence_sort_key(conf_str):
    try:
        return float(str(conf_str).strip())
    except (TypeError, ValueError):
        return -1.0


def _format_confidence_percent(conf_str):
    s = str(conf_str or "").strip()
    if not s:
        return ""
    try:
        return f"{float(s):.1%}"
    except ValueError:
        return s


def _format_confidence_detail(conf_str):
    s = str(conf_str or "").strip()
    if not s:
        return "—"
    try:
        val = float(s)
        return f"{val:.1%} ({val:.4f})"
    except ValueError:
        return s


def _row_label_tag(label):
    s = (label or "").strip()
    if s in LABELS:
        return s
    if not s:
        return "unclassified"
    return "other"


def _display_label_short(label):
    s = (label or "").strip()
    if not s:
        return "未分類"
    return LABELS.get(s, s)


def _ensure_all_columns(rows):
    return [{col: str(row.get(col, "") or "") for col in ALL_COLUMNS} for row in rows]


def _load_csv_rows(path, columns=ALL_COLUMNS):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    except pd.errors.EmptyDataError:
        return []
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    return df[columns].to_dict(orient="records")


def _attach_predictions(rows):
    """依 id 從 predictions.csv 補上 predicted_label 與 confidence。"""
    if not PREDICTIONS_OUTPUT.exists():
        return _ensure_all_columns(rows), 0

    pred_rows = _load_csv_rows(PREDICTIONS_OUTPUT)
    pred_map = {}
    for r in pred_rows:
        msg_id = r.get("id", "").strip()
        if msg_id:
            pred_map[msg_id] = (
                r.get("predicted_label", "").strip(),
                r.get("confidence", "").strip(),
            )

    merged = []
    matched = 0
    for row in rows:
        item = {col: str(row.get(col, "") or "") for col in BASE_COLUMNS}
        msg_id = item.get("id", "").strip()
        if msg_id in pred_map:
            item["predicted_label"], item["confidence"] = pred_map[msg_id]
            if item["predicted_label"]:
                matched += 1
        else:
            item["predicted_label"] = ""
            item["confidence"] = ""
        merged.append(item)
    return merged, matched


def _configure_treeview_colors(style):
    """確保部分 Tk 8.6.9+ 版本仍正常套用 Treeview 各列 tag 顏色。"""
    try:
        def fixed_map(option):
            return [
                elm for elm in style.map("Treeview", query_opt=option)
                if elm[:2] != ("!disabled", "!selected")
            ]

        style.map(
            "Treeview",
            foreground=fixed_map("foreground"),
            background=fixed_map("background"),
        )
    except tk.TclError:
        pass


def get_service(status_cb=None):
    """取得已授權的 Gmail service；首次執行或權杖失效時會開瀏覽器要求授權。"""
    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not creds or not creds.valid:
        refreshed = False
        if creds and creds.expired and creds.refresh_token:
            try:
                if status_cb:
                    status_cb("正在更新 OAuth token…")
                creds.refresh(Request())
                refreshed = True
            except RefreshError:
                if status_cb:
                    status_cb("token 已過期或失效，重新進行 OAuth 授權…")
                TOKEN_FILE.unlink(missing_ok=True)
                creds = None

        if not refreshed:
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(
                    f"找不到憑證檔：{CREDENTIALS_FILE}\n"
                    "請確認已下載桌面應用程式 OAuth 2.0 Client ID JSON "
                    "並命名為 credentials.json。"
                )
            if status_cb:
                status_cb("請在開啟的瀏覽器視窗完成 Google 帳號授權…")
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )
            creds = flow.run_local_server(port=0)

        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    return build("gmail", "v1", credentials=creds)


def _collect_bodies(payload, plain_list, html_list):
    """遞迴收集所有非附件的 text/plain 與 text/html 內文。"""
    if payload.get("filename"):
        return

    mime_type = payload.get("mimeType", "").lower()
    body_data = payload.get("body", {}).get("data")

    if body_data:
        if mime_type == "text/plain":
            plain_list.append(_decode_b64(body_data))
        elif mime_type == "text/html":
            html_list.append(_decode_b64(body_data))

    for part in payload.get("parts", []) or []:
        _collect_bodies(part, plain_list, html_list)


def extract_body(payload, min_plain_len=MIN_PLAIN_LEN):
    """優先取 text/plain；若過短且 text/html 較長，改用清理後的 text/html。"""
    plain_list, html_list = [], []
    _collect_bodies(payload, plain_list, html_list)

    plain = _clean_text(" ".join(plain_list))
    if plain and len(plain) >= min_plain_len:
        return plain

    html_text = _html_to_text(" ".join(html_list)) if html_list else ""
    if html_text and len(html_text) > len(plain):
        return html_text

    return plain


def _build_message(subject, content):
    if subject and content.startswith(subject):
        trimmed = content[len(subject):].lstrip(" ：:。-—|")
        if trimmed:
            content = trimmed
    if subject and content:
        return f"主旨：{subject}。{content}"
    if subject:
        return f"主旨：{subject}"
    return content


def fetch_messages(
    service,
    max_results=DEFAULT_MAX_RESULTS,
    query="",
    fetch_body=True,
    skip_seen=False,
    status_cb=None,
):
    """抓取信件並回傳 list[dict]。"""
    seen_ids = _load_seen_ids(skip_seen)
    rows = []
    msg_format = "full" if fetch_body else "metadata"

    request = service.users().messages().list(
        userId="me", maxResults=min(max_results, 500), q=query
    )

    while request is not None and len(rows) < max_results:
        resp = request.execute()

        for m in resp.get("messages", []):
            if len(rows) >= max_results:
                break
            if skip_seen and m["id"] in seen_ids:
                continue

            kwargs = {"userId": "me", "id": m["id"], "format": msg_format}
            if not fetch_body:
                kwargs["metadataHeaders"] = ["From", "To", "Subject", "Date"]
            msg = service.users().messages().get(**kwargs).execute()

            headers = {
                h["name"].lower(): h["value"]
                for h in msg.get("payload", {}).get("headers", [])
            }
            raw_from = headers.get("from", "")
            subject = _clean_text(headers.get("subject", ""))
            snippet = _clean_text(unescape(msg.get("snippet", "")))
            body = extract_body(msg.get("payload", {})) if fetch_body else ""
            content = _truncate_head_tail(body if body else snippet)
            message = _build_message(subject, content)

            rows.append({
                "id": msg["id"],
                "thread_id": msg.get("threadId", ""),
                "from": raw_from,
                "sender": _clean_sender(raw_from),
                "to": headers.get("to", ""),
                "subject": subject,
                "date": headers.get("date", ""),
                "labels": ",".join(msg.get("labelIds", [])),
                "snippet": snippet,
                "body": body,
                "message": message.strip(),
            })
            seen_ids.add(msg["id"])

            if status_cb:
                preview = subject[:28] if subject else "(無主旨)"
                status_cb(f"正在抓取 {len(rows)}/{max_results}：{preview}")

        request = service.users().messages().list_next(request, resp)

    if skip_seen and rows:
        _save_seen_ids(seen_ids)
    return rows


def save_rows_to_csv(rows, output_path, columns=BASE_COLUMNS):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    normalized = [{col: row.get(col, "") for col in columns} for row in rows]
    df = pd.DataFrame(normalized, columns=columns)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def run_predict_script():
    """以子程序執行 predict.py，確保與指令列行為完全一致。"""
    if not PREDICT_SCRIPT.exists():
        raise FileNotFoundError(f"找不到預測腳本：{PREDICT_SCRIPT}")

    python_exe = Path(sys.executable)
    if python_exe.name.lower() == "pythonw.exe":
        candidate = python_exe.with_name("python.exe")
        if candidate.exists():
            python_exe = candidate

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    kwargs = {
        "cwd": str(BASE_DIR),
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    result = subprocess.run([str(python_exe), str(PREDICT_SCRIPT)], **kwargs)
    stdout = (result.stdout or "").strip()
    stderr = (result.stderr or "").strip()
    if result.returncode != 0:
        detail = stderr or stdout or f"結束代碼 {result.returncode}"
        raise RuntimeError(f"predict.py 執行失敗：\n{detail}")
    return stdout


class EmailFetcherGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Gmail 信件抓取與分類系統")
        width = min(1260, root.winfo_screenwidth() - 40)
        height = min(820, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}")
        root.minsize(min(960, width), min(620, height))

        self.all_rows = []
        self.item_to_row = {}
        self.is_busy = False
        self.sort_col = None
        self.sort_reverse = False
        self.ui_queue = queue.Queue()
        self.current_source_path = EMAIL_OUTPUT
        self.current_source_label = EMAIL_OUTPUT.name

        self.query_var = tk.StringVar(value=DEFAULT_QUERY)
        self.max_results_var = tk.StringVar(value=str(DEFAULT_MAX_RESULTS))
        self.fetch_body_var = tk.BooleanVar(value=True)
        self.skip_seen_var = tk.BooleanVar(value=False)  # 預設不跳過，方便重新抓信
        self.auto_save_var = tk.BooleanVar(value=True)
        self.auto_classify_var = tk.BooleanVar(value=True)
        self.source_var = tk.StringVar(value=SOURCE_OPTIONS[0][0])
        self.label_filter_var = tk.StringVar(value="全部")
        self.filter_var = tk.StringVar()

        self.source_title_var = tk.StringVar(value="尚未載入資料")
        self.stats_var = tk.StringVar(value="")
        self.highlight_var = tk.StringVar(value="—")
        self.note_var = tk.StringVar(value="")
        self.count_var = tk.StringVar(value="顯示 0 / 共 0 封")
        self.status_var = tk.StringVar(value="就緒")

        self.col_specs = [
            ("predicted_label", "分類", 92, "center"),
            ("confidence", "信心分數", 92, "center"),
            ("sender", "寄件者", 160, "w"),
            ("subject", "主旨", 390, "w"),
            ("date", "日期", 210, "w"),
            ("labels", "Gmail 標籤", 145, "w"),
        ]

        self._configure_style()
        self._build_ui()
        self.filter_var.trace_add("write", lambda *_: self._refresh_tree())
        self.label_filter_var.trace_add("write", lambda *_: self._refresh_tree())
        self.load_selected_source(silent=True)
        self.root.after(80, self._poll_queue)

    def _configure_style(self):
        family = _pick_font_family(self.root)
        self.font_family = family
        self.detail_font = (family, -15)

        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family=family, size=-14)

        self.root.configure(bg=BG_APP)
        self.root.option_add("*TCombobox*Listbox.font", (family, -14))
        self.root.option_add("*TCombobox*Listbox.background", BG_CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", FG_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#304868")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "white")

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG_APP, foreground=FG_PRIMARY, font=(family, -14))

        # 頂部深藍 Header 與按鈕
        style.configure("Header.TFrame", background=BG_HEADER)
        style.configure(
            "Title.TLabel",
            background=BG_HEADER,
            foreground="white",
            font=(family, -20, "bold"),
        )
        style.configure(
            "Header.TButton",
            background="#405474",
            foreground="white",
            font=(family, -14),
            padding=(12, 7),
            borderwidth=0,
            focusthickness=0,
        )
        style.map(
            "Header.TButton",
            background=[
                ("pressed", "#14756E"),
                ("active", "#516C90"),
                ("disabled", "#55627A"),
            ],
            foreground=[("disabled", "#CBD5E1")],
        )
        style.configure(
            "Primary.TButton",
            background="#0F766E",
            foreground="white",
            font=(family, -14, "bold"),
            padding=(14, 7),
            borderwidth=0,
            focusthickness=0,
        )
        style.map(
            "Primary.TButton",
            background=[
                ("pressed", "#0D5A54"),
                ("active", "#14897F"),
                ("disabled", "#55627A"),
            ],
            foreground=[("disabled", "#CBD5E1")],
        )

        # 卡片與文字層級
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("Card.TLabel", background=BG_CARD, foreground=FG_PRIMARY, font=(family, -14))
        style.configure("Card.TCheckbutton", background=BG_CARD, foreground=FG_PRIMARY, font=(family, -14))
        style.map("Card.TCheckbutton", background=[("active", BG_CARD)])

        style.configure("SourceTitle.TLabel", background=BG_APP, foreground=FG_PRIMARY, font=(family, -18, "bold"))
        style.configure("Stats.TLabel", background=BG_APP, foreground=FG_MUTED, font=(family, -14))
        style.configure("Score.TLabel", background=BG_APP, foreground=ACCENT_TEAL, font=(family, -19, "bold"))
        style.configure("Muted.TLabel", background=BG_APP, foreground=FG_MUTED, font=(family, -13))
        style.configure("Warn.TLabel", background=BG_APP, foreground="#9B421C", font=(family, -13))

        # 篩選區與次要按鈕
        style.configure("TRadiobutton", background=BG_APP, foreground=FG_PRIMARY, font=(family, -14))
        style.map("TRadiobutton", background=[("active", BG_APP)])
        style.configure(
            "Soft.TButton",
            background="#E2E8F0",
            foreground=FG_PRIMARY,
            font=(family, -13),
            padding=(10, 4),
            borderwidth=0,
        )
        style.map(
            "Soft.TButton",
            background=[("pressed", "#CBD5E1"), ("active", "#D5DEE9"), ("disabled", "#EDF2F7")],
            foreground=[("disabled", "#94A3B8")],
        )

        # 輸入元件
        style.configure("TCombobox", fieldbackground=BG_CARD, background="#E2E8F0", padding=4)
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_CARD), ("disabled", "#EEF2F6")],
            selectbackground=[("readonly", BG_CARD)],
            selectforeground=[("readonly", FG_PRIMARY)],
        )
        style.configure("TSpinbox", fieldbackground=BG_CARD, padding=4)
        style.configure("TEntry", fieldbackground=BG_CARD, padding=4)

        # 表格
        style.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        style.configure(
            "Treeview",
            rowheight=34,
            fieldbackground=BG_CARD,
            background=BG_CARD,
            borderwidth=0,
            font=(family, -14),
        )
        style.configure(
            "Treeview.Heading",
            background="#E6ECF3",
            foreground=FG_PRIMARY,
            font=(family, -14, "bold"),
            padding=(8, 7),
            relief="flat",
            borderwidth=0,
        )
        style.map(
            "Treeview.Heading",
            background=[("active", "#D7E0EC")],
        )
        style.map(
            "Treeview",
            background=[("selected", "#304868")],
            foreground=[("selected", "white")],
        )
        _configure_treeview_colors(style)

        style.configure(
            "Raw.Treeview",
            rowheight=28,
            fieldbackground=BG_CARD,
            background=BG_CARD,
            borderwidth=0,
            font=(family, -14),
        )

        # 分頁與分割線
        style.configure("TPanedwindow", background=BG_APP)
        style.configure("Sash", sashthickness=7, background=BG_APP)
        style.configure("TNotebook", background=BG_APP, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#E2E8F0",
            foreground="#475569",
            font=(family, -14, "bold"),
            padding=(16, 6),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD), ("active", "#D5DEE9")],
            foreground=[("selected", BG_HEADER)],
        )

        # 底部狀態列與進度條
        style.configure("Footer.TFrame", background=BG_FOOTER)
        style.configure("Footer.TLabel", background=BG_FOOTER, foreground=FG_PRIMARY, font=(family, -13))
        style.configure(
            "Accent.Horizontal.TProgressbar",
            troughcolor="#D8E1EC",
            background="#0F766E",
            bordercolor="#D8E1EC",
            lightcolor="#0F766E",
            darkcolor="#0F766E",
            thickness=8,
        )

    def _build_ui(self):
        # 1. 頂部深藍標題與核心操作列
        top = ttk.Frame(self.root, style="Header.TFrame", padding=(18, 12))
        top.pack(fill="x")

        ttk.Label(top, text="Gmail 信件抓取與分類", style="Title.TLabel").pack(side="left")

        self.clear_seen_btn = ttk.Button(
            top, text="清除 seen_ids", style="Header.TButton", command=self.clear_seen_ids
        )
        self.clear_seen_btn.pack(side="right")

        self.save_btn = ttk.Button(
            top, text="另存 CSV…", style="Header.TButton", command=self.export_csv
        )
        self.save_btn.pack(side="right", padx=(0, 8))

        self.classify_btn = ttk.Button(
            top, text="執行分類", style="Header.TButton", command=self.start_classify
        )
        self.classify_btn.pack(side="right", padx=(0, 8))

        self.fetch_btn = ttk.Button(
            top, text="開始 / 重新抓取 Email", style="Primary.TButton", command=self.start_fetch
        )
        self.fetch_btn.pack(side="right", padx=(0, 8))

        # 2. 摘要資訊與提示列
        summary = ttk.Frame(self.root, padding=(18, 12, 18, 2))
        summary.pack(fill="x")

        ttk.Label(summary, textvariable=self.source_title_var, style="SourceTitle.TLabel").pack(side="left")
        ttk.Label(summary, textvariable=self.stats_var, style="Stats.TLabel").pack(side="left", padx=(16, 0))
        ttk.Label(summary, textvariable=self.highlight_var, style="Score.TLabel").pack(side="right")

        self.note_label = ttk.Label(self.root, textvariable=self.note_var, style="Muted.TLabel", padding=(18, 0, 18, 4))
        self.note_label.pack(fill="x")

        # 3. 白色設定卡片（抓取條件 + 檔案切換 + 選項）
        card_border = tk.Frame(self.root, bg=BORDER_SUBTLE, padx=1, pady=1)
        card_border.pack(fill="x", padx=16, pady=(2, 6))
        card = ttk.Frame(card_border, style="Card.TFrame", padding=(14, 9))
        card.pack(fill="x")

        row0 = ttk.Frame(card, style="Card.TFrame")
        row0.pack(fill="x", pady=(0, 6))

        ttk.Label(row0, text="查詢條件", style="Card.TLabel").pack(side="left", padx=(0, 6))
        ttk.Combobox(
            row0,
            textvariable=self.query_var,
            values=QUERY_PRESETS,
            width=24,
        ).pack(side="left", padx=(0, 14))

        ttk.Label(row0, text="上限", style="Card.TLabel").pack(side="left", padx=(0, 6))
        ttk.Spinbox(
            row0,
            from_=1,
            to=500,
            textvariable=self.max_results_var,
            width=5,
        ).pack(side="left")

        self.load_btn = ttk.Button(
            row0, text="載入", style="Soft.TButton", width=6, command=self.load_selected_source
        )
        self.load_btn.pack(side="right")

        self.source_combo = ttk.Combobox(
            row0,
            textvariable=self.source_var,
            values=[opt[0] for opt in SOURCE_OPTIONS],
            state="readonly",
            width=26,
        )
        self.source_combo.pack(side="right", padx=(0, 6))
        self.source_combo.bind("<<ComboboxSelected>>", lambda _e: self.load_selected_source())

        ttk.Label(row0, text="檢視檔案", style="Card.TLabel").pack(side="right", padx=(0, 6))

        row1 = ttk.Frame(card, style="Card.TFrame")
        row1.pack(fill="x")

        ttk.Checkbutton(
            row1, text="抓取完整內文", style="Card.TCheckbutton", variable=self.fetch_body_var
        ).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(
            row1, text="跳過已抓過的信 (seen_ids)", style="Card.TCheckbutton", variable=self.skip_seen_var
        ).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(
            row1, text="抓取後自動覆寫 email.csv", style="Card.TCheckbutton", variable=self.auto_save_var
        ).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(
            row1, text="抓取後自動分類 (predict.py)", style="Card.TCheckbutton", variable=self.auto_classify_var
        ).pack(side="left")

        # 4. 篩選與搜尋列
        filters = ttk.Frame(self.root, padding=(18, 4, 18, 6))
        filters.pack(fill="x")

        ttk.Label(filters, text="分類篩選", style="Stats.TLabel").pack(side="left", padx=(0, 8))
        for value, text in LABEL_FILTER_OPTIONS:
            ttk.Radiobutton(
                filters,
                text=text,
                value=value,
                variable=self.label_filter_var,
            ).pack(side="left", padx=(0, 8))

        ttk.Label(filters, textvariable=self.count_var, style="Stats.TLabel").pack(side="right", padx=(10, 0))
        ttk.Button(
            filters, text="清除", style="Soft.TButton", width=5, command=lambda: self.filter_var.set("")
        ).pack(side="right", padx=(6, 0))
        ttk.Entry(filters, textvariable=self.filter_var, width=20).pack(side="right")
        ttk.Label(filters, text="搜尋", style="Stats.TLabel").pack(side="right", padx=(0, 6))

        # 5. 主分割區：上方信件清單、下方分頁詳情
        paned = ttk.PanedWindow(self.root, orient="vertical")
        paned.pack(fill="both", expand=True, padx=16, pady=(0, 8))

        table_border = tk.Frame(paned, bg=BORDER_SUBTLE, padx=1, pady=1)
        table = ttk.Frame(table_border, style="Card.TFrame")
        table.pack(fill="both", expand=True)
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)

        col_ids = [c[0] for c in self.col_specs]
        self.tree = ttk.Treeview(
            table, columns=col_ids, show="headings", selectmode="browse"
        )
        for col_id, title, width, anchor in self.col_specs:
            self.tree.heading(
                col_id,
                text=title,
                command=lambda c=col_id: self._sort_by(c),
            )
            self.tree.column(
                col_id,
                width=width,
                minwidth=70,
                anchor=anchor,
                stretch=(col_id == "subject"),
            )

        for tag, (bg, fg) in COLORS.items():
            self.tree.tag_configure(tag, background=bg, foreground=fg)

        y_scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        x_scroll = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self._on_select_row)

        paned.add(table_border, weight=3)

        # 下半部：信件詳情 / 全部欄位 / 分類執行紀錄
        self.detail_nb = ttk.Notebook(paned)

        preview_border = tk.Frame(self.detail_nb, bg=BORDER_SUBTLE, padx=1, pady=1)
        preview_frame = ttk.Frame(preview_border, style="Card.TFrame")
        preview_frame.pack(fill="both", expand=True)

        self.detail_text = scrolledtext.ScrolledText(
            preview_frame,
            wrap="word",
            state="disabled",
            height=9,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=self.detail_font,
            relief="flat",
            borderwidth=0,
            padx=14,
            pady=10,
            spacing1=2,
            spacing3=2,
        )
        self.detail_text.pack(fill="both", expand=True)
        self.detail_text.tag_configure(
            "meta_key", foreground=FG_MUTED, font=(self.font_family, -14, "bold")
        )
        self.detail_text.tag_configure(
            "section", foreground=BG_HEADER, font=(self.font_family, -14, "bold")
        )
        for tag, (bg, fg) in COLORS.items():
            badge_bg = "#F1F5F9" if tag == "unclassified" else bg
            self.detail_text.tag_configure(
                f"badge_{tag}",
                background=badge_bg,
                foreground=fg,
                font=(self.font_family, -14, "bold"),
            )
        self.detail_nb.add(preview_border, text="信件詳情")

        raw_border = tk.Frame(self.detail_nb, bg=BORDER_SUBTLE, padx=1, pady=1)
        raw_frame = ttk.Frame(raw_border, style="Card.TFrame")
        raw_frame.pack(fill="both", expand=True)
        raw_frame.rowconfigure(0, weight=1)
        raw_frame.columnconfigure(0, weight=1)

        self.raw_tree = ttk.Treeview(
            raw_frame,
            columns=("field", "value"),
            show="headings",
            selectmode="browse",
            style="Raw.Treeview",
        )
        self.raw_tree.heading("field", text="欄位")
        self.raw_tree.heading("value", text="內容")
        self.raw_tree.column("field", width=150, anchor="w", stretch=False)
        self.raw_tree.column("value", width=900, anchor="w", stretch=True)
        self.raw_tree.tag_configure("even", background=BG_CARD)
        self.raw_tree.tag_configure("odd", background="#F8FAFC")

        raw_y = ttk.Scrollbar(raw_frame, orient="vertical", command=self.raw_tree.yview)
        self.raw_tree.configure(yscrollcommand=raw_y.set)
        self.raw_tree.grid(row=0, column=0, sticky="nsew")
        raw_y.grid(row=0, column=1, sticky="ns")
        self.detail_nb.add(raw_border, text="全部欄位 (CSV)")

        self.log_frame = tk.Frame(self.detail_nb, bg=BORDER_SUBTLE, padx=1, pady=1)
        log_inner = ttk.Frame(self.log_frame, style="Card.TFrame")
        log_inner.pack(fill="both", expand=True)
        self.log_text = scrolledtext.ScrolledText(
            log_inner,
            wrap="word",
            state="disabled",
            height=9,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=(self.font_family, -14),
            relief="flat",
            borderwidth=0,
            padx=14,
            pady=10,
        )
        self.log_text.pack(fill="both", expand=True)
        self.detail_nb.add(self.log_frame, text="分類執行紀錄")

        paned.add(self.detail_nb, weight=2)

        # 6. 底部狀態列
        footer = ttk.Frame(self.root, style="Footer.TFrame", padding=(18, 7))
        footer.pack(fill="x")

        ttk.Label(footer, textvariable=self.status_var, style="Footer.TLabel", anchor="w").pack(
            side="left", fill="x", expand=True
        )
        self.progress = ttk.Progressbar(
            footer,
            mode="indeterminate",
            length=190,
            style="Accent.Horizontal.TProgressbar",
        )
        self.progress.pack(side="right", padx=(12, 0))

    def _set_note(self, text, is_warn=False):
        self.note_var.set(text)
        self.note_label.configure(style="Warn.TLabel" if is_warn else "Muted.TLabel")

    def _set_busy(self, busy):
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        for btn in (
            self.fetch_btn,
            self.classify_btn,
            self.load_btn,
            self.save_btn,
            self.clear_seen_btn,
        ):
            btn.configure(state=state)
        self.source_combo.configure(state="disabled" if busy else "readonly")
        if busy:
            self.progress.start(10)
        else:
            self.progress.stop()

    def _append_log(self, title, text):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        body = (text or "").strip() or "（無輸出內容）"
        block = f"[{ts}] {title}\n{body}\n" + "─" * 52 + "\n"
        self.log_text.configure(state="normal")
        self.log_text.insert("1.0", block)
        self.log_text.configure(state="disabled")

    def start_fetch(self):
        if self.is_busy:
            return

        try:
            max_results = int(self.max_results_var.get().strip())
            if not (1 <= max_results <= 500):
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "輸入錯誤", "抓取上限請輸入 1 到 500 之間的整數。", parent=self.root
            )
            return

        query = self.query_var.get().strip()
        fetch_body = self.fetch_body_var.get()
        skip_seen = self.skip_seen_var.get()
        auto_save = self.auto_save_var.get()
        auto_classify = self.auto_classify_var.get()

        self._set_busy(True)
        self.status_var.set("正在連線 Gmail API…")

        worker = threading.Thread(
            target=self._fetch_worker,
            args=(max_results, query, fetch_body, skip_seen, auto_save, auto_classify),
            daemon=True,
        )
        worker.start()

    def _fetch_worker(
        self, max_results, query, fetch_body, skip_seen, auto_save, auto_classify
    ):
        try:
            status_cb = lambda msg: self.ui_queue.put(("status", msg))
            service = get_service(status_cb=status_cb)
            status_cb("開始搜尋信件…")
            rows = fetch_messages(
                service,
                max_results=max_results,
                query=query,
                fetch_body=fetch_body,
                skip_seen=skip_seen,
                status_cb=status_cb,
            )

            seen_cnt = _count_seen_ids()
            if not rows:
                note = (
                    f"沒有抓到符合條件的信件，未覆蓋 email.csv"
                    f"（seen_ids 目前共 {seen_cnt} 筆）。"
                )
                self.ui_queue.put(("fetch_done", None, note, "", "", None, None, None))
                return

            if auto_save:
                save_rows_to_csv(rows, EMAIL_OUTPUT, columns=BASE_COLUMNS)
                if auto_classify:
                    status_cb("正在執行 predict.py 進行分類…")
                    try:
                        pred_log = run_predict_script()
                        pred_rows = (
                            _load_csv_rows(PREDICTIONS_OUTPUT)
                            if PREDICTIONS_OUTPUT.exists()
                            else _ensure_all_columns(rows)
                        )
                        note = (
                            f"已抓取 {len(rows)} 封並完成分類"
                            f"（總表：{PREDICTIONS_OUTPUT}；seen_ids 共 {seen_cnt} 筆）。"
                        )
                        self.ui_queue.put((
                            "fetch_done",
                            pred_rows,
                            note,
                            pred_log,
                            "",
                            SOURCE_OPTIONS[1][0],
                            PREDICTIONS_OUTPUT,
                            PREDICTIONS_OUTPUT.name,
                        ))
                    except Exception as pred_exc:
                        err = str(pred_exc)
                        note = (
                            f"已抓取 {len(rows)} 封並寫入 email.csv，"
                            "但自動分類失敗（請查看「分類執行紀錄」分頁）。"
                        )
                        self.ui_queue.put((
                            "fetch_done",
                            _ensure_all_columns(rows),
                            note,
                            err,
                            err,
                            SOURCE_OPTIONS[0][0],
                            EMAIL_OUTPUT,
                            EMAIL_OUTPUT.name,
                        ))
                else:
                    note = (
                        f"已抓取 {len(rows)} 封並寫入 {EMAIL_OUTPUT}"
                        f"（尚未執行分類；seen_ids 共 {seen_cnt} 筆）。"
                    )
                    self.ui_queue.put((
                        "fetch_done",
                        _ensure_all_columns(rows),
                        note,
                        "",
                        "",
                        SOURCE_OPTIONS[0][0],
                        EMAIL_OUTPUT,
                        EMAIL_OUTPUT.name,
                    ))
            else:
                extra = (
                    "（未勾選覆寫 email.csv，已略過自動分類）"
                    if auto_classify
                    else "（尚未寫入 CSV）"
                )
                note = f"已抓取 {len(rows)} 封{extra}；seen_ids 目前共 {seen_cnt} 筆。"
                self.ui_queue.put((
                    "fetch_done",
                    _ensure_all_columns(rows),
                    note,
                    "",
                    "",
                    None,
                    None,
                    "本次抓取（未存檔）",
                ))
        except Exception as exc:
            self.ui_queue.put(("error", "抓取失敗", str(exc), ""))

    def start_classify(self):
        if self.is_busy:
            return

        if not PREDICT_SCRIPT.exists():
            messagebox.showerror(
                "找不到檔案", f"找不到預測腳本：{PREDICT_SCRIPT}", parent=self.root
            )
            return

        if not EMAIL_OUTPUT.exists():
            messagebox.showinfo(
                "尚未抓取信件",
                f"找不到 {EMAIL_OUTPUT}。\n請先點擊「開始 / 重新抓取 Email」。",
                parent=self.root,
            )
            return

        if not _load_csv_rows(EMAIL_OUTPUT, columns=BASE_COLUMNS):
            messagebox.showinfo(
                "沒有待分類信件",
                f"{EMAIL_OUTPUT} 目前沒有任何信件資料，略過分類。",
                parent=self.root,
            )
            return

        self._set_busy(True)
        self.status_var.set("正在執行 predict.py 進行分類…")

        worker = threading.Thread(target=self._classify_worker, daemon=True)
        worker.start()

    def _classify_worker(self):
        try:
            pred_log = run_predict_script()
            pred_rows = (
                _load_csv_rows(PREDICTIONS_OUTPUT)
                if PREDICTIONS_OUTPUT.exists()
                else []
            )
            note = f"分類完成，共 {len(pred_rows)} 封（已載入 {PREDICTIONS_OUTPUT}）。"
            self.ui_queue.put((
                "classify_done",
                pred_rows,
                note,
                pred_log,
                SOURCE_OPTIONS[1][0],
                PREDICTIONS_OUTPUT,
                PREDICTIONS_OUTPUT.name,
            ))
        except Exception as exc:
            self.ui_queue.put(("error", "分類失敗", str(exc), str(exc)))

    def _poll_queue(self):
        try:
            while True:
                event = self.ui_queue.get_nowait()
                kind = event[0]
                if kind == "status":
                    self.status_var.set(event[1])
                elif kind == "fetch_done":
                    _, rows, note, log_text, warn_msg, src_label, src_path, src_name = event
                    self._set_busy(False)
                    if rows is not None:
                        self.all_rows = rows
                        if src_label:
                            self.source_var.set(src_label)
                        self.current_source_path = src_path
                        if src_name:
                            self.current_source_label = src_name
                        self._refresh_tree()
                    if log_text:
                        title = "自動分類失敗" if warn_msg else "抓取後自動分類 (predict.py)"
                        self._append_log(title, log_text)
                    self.status_var.set(note)
                    if warn_msg:
                        self.detail_nb.select(self.log_frame)
                        messagebox.showwarning("自動分類失敗", warn_msg, parent=self.root)
                elif kind == "classify_done":
                    _, rows, note, log_text, src_label, src_path, src_name = event
                    self._set_busy(False)
                    self.all_rows = rows
                    if src_label:
                        self.source_var.set(src_label)
                    self.current_source_path = src_path
                    self.current_source_label = src_name
                    self._refresh_tree()
                    self._append_log("手動執行分類 (predict.py)", log_text)
                    self.status_var.set(note)
                elif kind == "error":
                    _, title, err_msg, log_text = event
                    self._set_busy(False)
                    if log_text:
                        self._append_log(title, log_text)
                        self.detail_nb.select(self.log_frame)
                    self.status_var.set(f"{title}：{err_msg.splitlines()[0]}")
                    messagebox.showerror(title, err_msg, parent=self.root)
        except queue.Empty:
            pass
        finally:
            self.root.after(80, self._poll_queue)

    def load_selected_source(self, silent=False):
        selected_name = self.source_var.get()
        target = next(
            (opt for opt in SOURCE_OPTIONS if opt[0] == selected_name),
            SOURCE_OPTIONS[0],
        )
        _, path, merge_preds = target
        seen_cnt = _count_seen_ids()

        if not path.exists():
            if merge_preds:
                self.status_var.set(
                    f"尚未找到 {path}，可直接點擊「開始 / 重新抓取 Email」"
                    f"（seen_ids 共 {seen_cnt} 筆）。"
                )
            else:
                self.status_var.set(f"尚未找到 {path}（請先執行分類產生此檔案）。")
            self._update_summary()
            if not silent:
                messagebox.showinfo("找不到檔案", f"找不到 {path}", parent=self.root)
            return

        try:
            self.current_source_path = path
            self.current_source_label = path.name
            if merge_preds:
                base_rows = _load_csv_rows(path, columns=BASE_COLUMNS)
                self.all_rows, matched = _attach_predictions(base_rows)
                self._refresh_tree()
                self.status_var.set(
                    f"已載入 {len(self.all_rows)} 封自 {path}"
                    f"（已對應 {matched} 筆分類結果；seen_ids 共 {seen_cnt} 筆）。"
                )
            else:
                self.all_rows = _load_csv_rows(path, columns=ALL_COLUMNS)
                self._refresh_tree()
                self.status_var.set(f"已載入 {len(self.all_rows)} 封自 {path}。")
        except Exception as exc:
            self.status_var.set(f"讀取 CSV 失敗：{exc}")
            if not silent:
                messagebox.showerror("讀取失敗", str(exc), parent=self.root)

    def export_csv(self):
        if not self.all_rows:
            messagebox.showinfo("沒有資料", "目前沒有可匯出的信件。", parent=self.root)
            return

        has_pred = any(
            r.get("predicted_label", "").strip() or r.get("confidence", "").strip()
            for r in self.all_rows
        )
        cols = ALL_COLUMNS if has_pred else BASE_COLUMNS
        default_name = "predictions.csv" if has_pred else "email.csv"

        init_dir = str(OUTPUT_DATA_DIR if OUTPUT_DATA_DIR.exists() else BASE_DIR)
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="另存信件 CSV",
            defaultextension=".csv",
            filetypes=[("CSV 檔案", "*.csv"), ("所有檔案", "*.*")],
            initialdir=init_dir,
            initialfile=default_name,
        )
        if not path:
            return

        try:
            save_rows_to_csv(self.all_rows, path, columns=cols)
            self.status_var.set(f"已匯出 {len(self.all_rows)} 封到 {path}")
        except Exception as exc:
            messagebox.showerror("匯出失敗", str(exc), parent=self.root)

    def clear_seen_ids(self):
        if not SEEN_IDS_FILE.exists():
            messagebox.showinfo("無紀錄檔", "目前沒有 seen_ids.txt。", parent=self.root)
            return

        confirmed = messagebox.askyesno(
            "確認清除",
            f"確定要刪除 {SEEN_IDS_FILE} 嗎？\n清除後下次即使勾選跳過已抓信件，也會重新抓取。",
            parent=self.root,
        )
        if not confirmed:
            return

        SEEN_IDS_FILE.unlink(missing_ok=True)
        self._update_summary()
        self.status_var.set("已清除 seen_ids.txt（目前紀錄 0 筆）。")

    def _update_summary(self):
        seen_cnt = _count_seen_ids()
        total = len(self.all_rows)
        if not total:
            self.source_title_var.set(f"{self.current_source_label} · 0 封")
            self.stats_var.set("尚無信件資料")
            self.highlight_var.set("—")
            self._set_note(f"seen_ids.txt 目前紀錄 {seen_cnt} 筆（取消勾選「跳過已抓過的信」可重新抓信而不改動紀錄）。", is_warn=False)
            return

        counts = {"urgent": 0, "normal": 0, "low": 0, "unclassified": 0, "other": 0}
        for r in self.all_rows:
            counts[_row_label_tag(r.get("predicted_label", ""))] += 1

        self.source_title_var.set(f"{self.current_source_label} · {total} 封")
        parts = [f"{LABELS[k]} {counts[k]}" for k in ("urgent", "normal", "low")]
        if counts["unclassified"] > 0:
            parts.append(f"未分類 {counts['unclassified']}")
        if counts["other"] > 0:
            parts.append(f"其他 {counts['other']}")
        self.stats_var.set("預測分布   " + "   ｜   ".join(parts))

        if self.current_source_path in (URGENT_OUTPUT, NORMAL_OUTPUT, LOW_OUTPUT):
            self.highlight_var.set(f"累計 {total} 封")
        elif counts["unclassified"] == total:
            self.highlight_var.set(f"共 {total} 封（未分類）")
        else:
            self.highlight_var.set(f"緊急 {counts['urgent']} / 共 {total} 封")

        if counts["unclassified"] > 0:
            self._set_note(
                f"提示：目前有 {counts['unclassified']} 封尚未分類，可點擊上方「執行分類」呼叫 predict.py。"
                f"（seen_ids.txt 紀錄 {seen_cnt} 筆）",
                is_warn=True,
            )
        else:
            self._set_note(
                f"seen_ids.txt 目前紀錄 {seen_cnt} 筆 · email.csv 維持原始 11 欄不寫入分類結果。",
                is_warn=False,
            )

    def _sort_by(self, col):
        if self.sort_col == col:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_col = col
            self.sort_reverse = False

        for col_id, title, _, _ in self.col_specs:
            if col_id == self.sort_col:
                arrow = " ▼" if self.sort_reverse else " ▲"
                self.tree.heading(col_id, text=f"{title}{arrow}")
            else:
                self.tree.heading(col_id, text=title)

        self._refresh_tree()

    def _refresh_tree(self):
        label_filter = self.label_filter_var.get()
        keyword = self.filter_var.get().strip().casefold()

        visible = []
        for r in self.all_rows:
            raw_label = r.get("predicted_label", "").strip()
            if label_filter == "未分類" and raw_label != "":
                continue
            if label_filter in LABELS and raw_label != label_filter:
                continue

            if keyword:
                zh_label = LABELS.get(raw_label, "")
                haystack_fields = [
                    r.get(k, "")
                    for k in (
                        "sender", "from", "subject", "body",
                        "snippet", "labels", "predicted_label",
                    )
                ] + [zh_label]
                if not any(keyword in str(val).casefold() for val in haystack_fields):
                    continue
            visible.append(r)

        if self.sort_col:
            if self.sort_col == "date":
                visible.sort(
                    key=lambda r: _date_sort_key(r.get("date", "")),
                    reverse=self.sort_reverse,
                )
            elif self.sort_col == "predicted_label":
                visible.sort(
                    key=lambda r: _label_sort_key(r.get("predicted_label", "")),
                    reverse=self.sort_reverse,
                )
            elif self.sort_col == "confidence":
                visible.sort(
                    key=lambda r: _confidence_sort_key(r.get("confidence", "")),
                    reverse=self.sort_reverse,
                )
            else:
                visible.sort(
                    key=lambda r: str(r.get(self.sort_col, "")).casefold(),
                    reverse=self.sort_reverse,
                )

        self.tree.delete(*self.tree.get_children())
        self.item_to_row.clear()

        for row in visible:
            raw_label = row.get("predicted_label", "").strip()
            display_label = _display_label_short(raw_label)
            display_conf = _format_confidence_percent(row.get("confidence", ""))
            tag = _row_label_tag(raw_label)

            iid = self.tree.insert(
                "",
                "end",
                values=(
                    display_label,
                    display_conf,
                    row.get("sender", ""),
                    row.get("subject", ""),
                    row.get("date", ""),
                    row.get("labels", ""),
                ),
                tags=(tag,),
            )
            self.item_to_row[iid] = row

        self._update_summary()
        self.count_var.set(f"顯示 {len(visible)} / 共 {len(self.all_rows)} 封")
        if visible:
            first_id = self.tree.get_children()[0]
            self.tree.selection_set(first_id)
            self.tree.focus(first_id)
            self._show_row_detail(self.item_to_row[first_id])
        else:
            self._clear_detail()

    def _on_select_row(self, _event):
        selected = self.tree.selection()
        if not selected:
            return
        row = self.item_to_row.get(selected[0])
        if row:
            self._show_row_detail(row)

    def _clear_detail(self):
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.configure(state="disabled")
        self.raw_tree.delete(*self.raw_tree.get_children())

    def _insert_kv(self, key, value, val_tag=None):
        self.detail_text.insert("end", f"{key}：", "meta_key")
        if val_tag:
            self.detail_text.insert("end", value, val_tag)
        else:
            self.detail_text.insert("end", value)

    def _show_row_detail(self, row):
        raw_label = row.get("predicted_label", "").strip()
        tag = _row_label_tag(raw_label)
        label_text = (
            f" {LABELS[raw_label]} ({raw_label}) "
            if raw_label in LABELS
            else (f" {raw_label} " if raw_label else " 未分類 ")
        )
        conf_text = _format_confidence_detail(row.get("confidence", ""))

        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")

        self._insert_kv("分類結果", label_text, f"badge_{tag}")
        self.detail_text.insert("end", "    ")
        self._insert_kv("信心分數", f"{conf_text}\n")

        self._insert_kv("寄件者", f"{row.get('sender', '')}\n")
        self._insert_kv("原始 From", f"{row.get('from', '')}\n")
        self._insert_kv("收件者", f"{row.get('to', '')}\n")
        self._insert_kv("主旨", f"{row.get('subject', '')}\n")
        self._insert_kv("日期", f"{row.get('date', '')}\n")
        self._insert_kv("Gmail 標籤", f"{row.get('labels', '')}\n")
        self._insert_kv("ID", f"{row.get('id', '')}    ")
        self._insert_kv("Thread ID", f"{row.get('thread_id', '')}\n\n")

        self.detail_text.insert("end", "message（清理與截取後，供模型輸入）\n", "section")
        self.detail_text.insert("end", f"{row.get('message', '')}\n\n")

        self.detail_text.insert("end", "snippet（Gmail 摘要）\n", "section")
        self.detail_text.insert("end", f"{row.get('snippet', '')}\n\n")

        self.detail_text.insert("end", "body（完整清理後內文）\n", "section")
        self.detail_text.insert("end", row.get("body", "") or "（未抓取內文或無內文內容）")

        self.detail_text.yview_moveto(0)
        self.detail_text.configure(state="disabled")

        self.raw_tree.delete(*self.raw_tree.get_children())
        for idx, col in enumerate(ALL_COLUMNS):
            stripe = "even" if idx % 2 == 0 else "odd"
            self.raw_tree.insert("", "end", values=(col, row.get(col, "")), tags=(stripe,))


def main():
    root = tk.Tk()
    EmailFetcherGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()