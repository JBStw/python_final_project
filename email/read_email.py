import base64
from pathlib import Path

import pandas as pd
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# ===== 路徑設定 =====
BASE_DIR = Path(__file__).resolve().parent
EMAIL_OUTPUT = BASE_DIR.parent / "output_data" / "email" / "email.csv"
CREDENTIALS_FILE = BASE_DIR / "email_API" / "credentials.json"
TOKEN_FILE = BASE_DIR / "email.API" / "token.json"

# ===== 參數設定 =====
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
MAX_RESULTS = 10        # 最多抓幾封信
QUERY = "is:inbox"       # Gmail 搜尋語法，例如 "from:xxx@gmail.com after:2026/01/01"
FETCH_BODY = False       # True = 抓完整內文（較慢）；False = 只抓標頭與摘要


def get_service():
    """取得已授權的 Gmail service，第一次執行會開瀏覽器要求授權。"""
    creds = None
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )
            creds = flow.run_local_server(port=0)
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    return build("gmail", "v1", credentials=creds)


def extract_body(payload):
    """遞迴解析 MIME 結構，優先取 text/plain 內文。"""
    mime_type = payload.get("mimeType", "")
    body_data = payload.get("body", {}).get("data")

    if mime_type == "text/plain" and body_data:
        return base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")

    for part in payload.get("parts", []) or []:
        text = extract_body(part)
        if text:
            return text

    # 沒有 text/plain 時，退而求其次用其他內容
    if body_data:
        return base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")
    return ""


def fetch_messages(service, max_results=100, query="", fetch_body=False):
    """抓取信件並回傳 list[dict]。"""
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

            kwargs = {"userId": "me", "id": m["id"], "format": msg_format}
            if not fetch_body:
                kwargs["metadataHeaders"] = ["From", "To", "Subject", "Date"]
            msg = service.users().messages().get(**kwargs).execute()

            headers = {
                h["name"]: h["value"] for h in msg["payload"].get("headers", [])
            }
            row = {
                "id": msg["id"],
                "thread_id": msg.get("threadId", ""),
                "from": headers.get("From", ""),
                "to": headers.get("To", ""),
                "subject": headers.get("Subject", ""),
                "date": headers.get("Date", ""),
                "labels": ",".join(msg.get("labelIds", [])),
                "snippet": msg.get("snippet", ""),
            }
            if fetch_body:
                row["body"] = extract_body(msg["payload"])
            rows.append(row)

            if len(rows) % 20 == 0:
                print(f"已抓取 {len(rows)} 封...")

        request = service.users().messages().list_next(request, resp)

    return rows


def main():
    service = get_service()
    data = fetch_messages(
        service,
        max_results=MAX_RESULTS,
        query=QUERY,
        fetch_body=FETCH_BODY,
    )

    # 確保輸出資料夾存在
    EMAIL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(data)
    df.to_csv(EMAIL_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"已輸出 {len(df)} 封信到 {EMAIL_OUTPUT}")


if __name__ == "__main__":
    main()