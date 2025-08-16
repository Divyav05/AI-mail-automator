import os
import base64
import re
from email.utils import parsedate_to_datetime
from typing import List, Tuple, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# Separate token for Gmail so it doesn't clash with your calendar token.json
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
GMAIL_TOKEN = "token_gmail.json"
GMAIL_CREDS = "credentials.json"   # reuse same credentials file

def get_gmail_service():
    creds = None
    if os.path.exists(GMAIL_TOKEN):
        creds = Credentials.from_authorized_user_file(GMAIL_TOKEN, GMAIL_SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(GMAIL_CREDS, GMAIL_SCOPES)
            creds = flow.run_local_server(port=0)
        with open(GMAIL_TOKEN, "w") as token:
            token.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)

def _strip_html(html: str) -> str:
    if not html:
        return ""
    # remove style/script
    html = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    # remove tags
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    # unescape common entities
    text = (text
            .replace("&nbsp;", " ")
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">"))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def _decode_body(payload) -> str:
    # prefer text/plain
    def decode_data(d: str) -> str:
        try:
            return base64.urlsafe_b64decode(d).decode("utf-8", errors="ignore")
        except Exception:
            return ""
    # Walk parts recursively
    parts_stack = [payload]
    best_plain = ""
    best_html = ""
    while parts_stack:
        node = parts_stack.pop()
        mime = node.get("mimeType", "")
        body = node.get("body", {})
        data = body.get("data")
        if data:
            decoded = decode_data(data)
            if mime == "text/plain" and not best_plain:
                best_plain = decoded
            elif mime == "text/html" and not best_html:
                best_html = decoded
        for p in node.get("parts", []) or []:
            parts_stack.append(p)

    if best_plain:
        return best_plain
    if best_html:
        return _strip_html(best_html)
    return ""

def get_recent_emails(max_results=10) -> List[Tuple[str, str, Optional[object], str]]:
    """
    Returns list of tuples: (subject, sender, date_dt, body_text)
    """
    service = get_gmail_service()
    results = service.users().messages().list(userId="me", maxResults=max_results).execute()
    messages = results.get("messages", [])
    emails = []

    for msg in messages:
        full = service.users().messages().get(userId="me", id=msg["id"], format="full").execute()
        headers = full.get("payload", {}).get("headers", [])

        def h(name, default=""):
            return next((h["value"] for h in headers if h["name"].lower() == name.lower()), default)

        subject = h("Subject", "No subject")
        sender = h("From", "Unknown")
        date_header = h("Date", "")
        date_val = None
        try:
            if date_header:
                date_val = parsedate_to_datetime(date_header)
        except Exception:
            date_val = None

        body = _decode_body(full.get("payload", {}))
        if not body:
            # fallback to snippet
            body = full.get("snippet", "") or ""

        emails.append((subject, sender, date_val, body))
    return emails
