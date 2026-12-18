import base64
import re
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# ===== 路徑設定 =====
BASE_DIR = Path(__file__).resolve().parent
EMAIL_DIR = BASE_DIR.parent / "output_data" / "email"
EMAIL_OUTPUT = EMAIL_DIR / "email.csv"
SEEN_IDS_FILE = EMAIL_DIR / "seen_ids.txt"
CREDENTIALS_FILE = BASE_DIR / "email_API" / "credentials.json"
TOKEN_FILE = BASE_DIR / "email_API" / "token.json"

# ===== 參數設定 =====
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
MAX_RESULTS = 10         # 最多抓幾封新信
QUERY = "is:inbox"       # 想限制範圍可改 "is:inbox is:unread" 或 "is:inbox newer_than:2d"
FETCH_BODY = True        # True = 抓完整內文；False = 只用摘要
SKIP_SEEN = True         # True = 跳過以前抓過的信（注意：若收件匣還有舊信會繼續往後翻頁）
MAX_BODY_CHARS = 250     # 超過此字數改用頭尾截取，避免稀釋 HashingVectorizer 特徵
MIN_PLAIN_LEN = 20       # text/plain 低於此長度時（如 "EDM HTML"），改比較 text/html

COLUMNS = [
    "id", "thread_id", "from", "sender", "to",
    "subject", "date", "labels", "snippet", "body", "message",
]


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


def _decode_b64(data):
    return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")


def _clean_text(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", text or "")
    # 移除零寬字元、雙向控制字元與 BOM 等不可見字元
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
    # 移除電子報常見裝飾線條與符號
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


def _load_seen_ids():
    if not SKIP_SEEN or not SEEN_IDS_FILE.exists():
        return set()
    return {
        line.strip()
        for line in SEEN_IDS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _save_seen_ids(seen_ids):
    EMAIL_DIR.mkdir(parents=True, exist_ok=True)
    SEEN_IDS_FILE.write_text("\n".join(sorted(seen_ids)), encoding="utf-8")


def get_service():
    """取得已授權的 Gmail service；首次執行或權杖失效時會開瀏覽器要求授權。"""
    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not creds or not creds.valid:
        refreshed = False
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                refreshed = True
            except RefreshError:
                print("token 已過期或失效，重新進行 OAuth 授權...")
                TOKEN_FILE.unlink(missing_ok=True)
                creds = None

        if not refreshed:
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(
                    f"找不到憑證檔：{CREDENTIALS_FILE}\n"
                    "請確認已下載桌面應用程式 OAuth 2.0 Client ID JSON 並命名為 credentials.json。"
                )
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
    """優先取 text/plain；若過短（如佔位字）且 text/html 較長，改用清理後的 text/html。"""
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


def fetch_messages(service, max_results=10, query="", fetch_body=True):
    """抓取信件並回傳 list[dict]。"""
    seen_ids = _load_seen_ids()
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
            if SKIP_SEEN and m["id"] in seen_ids:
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

        request = service.users().messages().list_next(request, resp)

    if SKIP_SEEN and rows:
        _save_seen_ids(seen_ids)
    return rows


def main():
    service = get_service()
    data = fetch_messages(
        service,
        max_results=MAX_RESULTS,
        query=QUERY,
        fetch_body=FETCH_BODY,
    )

    EMAIL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(data, columns=COLUMNS)
    df.to_csv(EMAIL_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"已輸出 {len(df)} 封新信到 {EMAIL_OUTPUT}")


if __name__ == "__main__":
    main()