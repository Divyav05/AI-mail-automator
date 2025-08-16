import os
import base64
import re
from email import message_from_bytes
from datetime import datetime
from googleapiclient.discovery import build
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request

from brain import classify_email, summarize_email, extract_meeting_start_local
from calendar_utils import add_event_to_calendar

# ---------------- Gmail Setup ----------------
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar"
]

def get_gmail_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)

# ---------------- Helpers ----------------
def parse_email(msg):
    headers = {h["name"]: h["value"] for h in msg["payload"]["headers"]}
    subject = headers.get("Subject", "No Subject")
    sender = headers.get("From", "Unknown")
    date_raw = headers.get("Date", None)
    try:
        date_obj = datetime.strptime(date_raw[:25], "%a, %d %b %Y %H:%M:%S")
    except Exception:
        date_obj = None

    body = ""
    if "parts" in msg["payload"]:
        for part in msg["payload"]["parts"]:
            if part["mimeType"] == "text/plain":
                body = base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="ignore")
                break
    else:
        body = base64.urlsafe_b64decode(msg["payload"]["body"]["data"]).decode("utf-8", errors="ignore")

    return subject, sender, date_obj, body

# ---------------- Main ----------------
def main():
    print("📥 Fetching recent emails...\n")
    gmail_service = get_gmail_service()
    results = gmail_service.users().messages().list(userId="me", maxResults=10).execute()
    messages = results.get("messages", [])

    print("=== Latest Emails with AI Classification & Summarization ===\n")
    for m in messages:
        msg = gmail_service.users().messages().get(userId="me", id=m["id"]).execute()
        subject, sender, date_obj, body = parse_email(msg)

        # AI classification & summary
        classification = classify_email(subject, body, sender)
        summary = summarize_email(subject, body)

        print(f"📧 Subject: {subject}")
        print(f"👤 From: {sender}")
        print(f"📅 Date: {date_obj} UTC" if date_obj else "📅 Date: Unknown")
        print(f"🏷️ Category: {classification['label']} (confidence: {classification['score']:.2f})")
        print(f"📜 Summary: {summary}\n")

        # Calendar integration
        if classification["label"] == "meeting":
            start_time = extract_meeting_start_local(body, date_obj)
            if start_time:
                try:
                    link = add_event_to_calendar(subject, summary, start_time)
                    print(f"✅ Meeting added to Calendar: {link}\n")
                except Exception as e:
                    if "insufficientPermissions" in str(e):
                        print("⚠️ Calendar permission issue. Clearing token.json, please re-run to re-authenticate.")
                        if os.path.exists("token.json"):
                            os.remove("token.json")
                    else:
                        print(f"⚠️ Calendar add failed: {e}\n")

if __name__ == "__main__":
    main()
