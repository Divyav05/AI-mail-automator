from typing import Dict, Optional, Tuple
import re
from zoneinfo import ZoneInfo

import dateparser
from dateparser.search import search_dates
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# --------- Models (light & robust) ---------
# Zero-shot classifier
_classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    truncation=True,
)

# Summarizer with explicit tokenizer/model to allow hard truncation
_sum_model_name = "facebook/bart-large-cnn"
_sum_tokenizer = AutoTokenizer.from_pretrained(_sum_model_name)
_sum_model = AutoModelForSeq2SeqLM.from_pretrained(_sum_model_name)
_summarizer = pipeline("summarization", model=_sum_model, tokenizer=_sum_tokenizer)

# Categories you asked for
CANDIDATE_LABELS = ["meeting", "urgent", "to respond", "FYI", "spam"]

# ---- helpers ----
def _truncate_to_tokens(tokenizer, text: str, max_tokens: int) -> str:
    if not text:
        return ""
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_tokens,
        return_tensors="pt",
        add_special_tokens=True,
    )
    return tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True)

def _clean_text(s: str) -> str:
    s = (s or "").strip()
    # collapse whitespace
    s = re.sub(r"\s+", " ", s)
    return s

# ---- classification (rules + model) ----
def classify_email(subject: str, body: str, sender: str) -> Dict[str, object]:
    """
    Returns {'label': one of CANDIDATE_LABELS, 'score': float}.
    Uses simple rules first (to fix common mislabels), then falls back to MNLI.
    """
    subj = (_clean_text(subject)).lower()
    text = _clean_text(body)
    sender_l = (sender or "").lower()

    # --- RULES that take precedence ---
    # Common FYI newsletters / alerts / signups
    fyi_markers = [
        "security alert",
        "welcome to",
        "confirm your email",
        "confirm your signup",
        "newsletter",
        "unsubscribe",
        "no-reply@",
        "noreply@",
        "receipt",
        "invoice",
        "verification code",
        "otp",
        "password reset",
        "thanks for signing up",
    ]
    if any(m in subj for m in fyi_markers) or "accounts.google.com" in sender_l or "no-reply@" in sender_l:
        return {"label": "FYI", "score": 0.95}

    # Meetings (keywords + likely time phrases)
    meeting_kw = ["meet", "meeting", "call", "appointment", "schedule", "calendar", "invite", "zoom", "google meet"]
    time_hint = re.search(r"\b(\d{1,2}(:\d{2})?\s?(am|pm))\b", body.lower()) or re.search(
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today|next)\b", body.lower()
    )
    if any(k in subj for k in meeting_kw) or any(k in body.lower() for k in meeting_kw):
        if time_hint:
            return {"label": "meeting", "score": 0.9}

    # Urgent
    if re.search(r"\burgent\b|\basap\b|\bimmediately\b|\bpriority\b", subj + " " + body.lower()):
        return {"label": "urgent", "score": 0.85}

    # To respond (action words)
    if re.search(r"\bplease\b|\bcan you\b|\bkindly\b|\baction required\b|\bdue\b|\bdeadline\b|\bupdate\b", body.lower()):
        return {"label": "to respond", "score": 0.8}

    # --- Model fallback (truncate to be safe) ---
    safe_text = _truncate_to_tokens(_classifier.tokenizer, text, 900)
    if not safe_text:
        return {"label": "FYI", "score": 0.0}
    out = _classifier(
        safe_text,
        candidate_labels=CANDIDATE_LABELS,
        multi_label=False,
        hypothesis_template="This email is {}.",
        truncation=True,
    )
    return {"label": out["labels"][0], "score": float(out["scores"][0])}

# ---- summarization (safe) ----
def summarize_email(subject: str, body: str) -> str:
    text = (subject or "").strip() + "\n\n" + (body or "").strip()
    if not text.strip():
        return "No content."

    safe_text = _truncate_to_tokens(_sum_tokenizer, text, 900)
    token_count = len(_sum_tokenizer.encode(safe_text))
    target = max(25, min(120, int(token_count * 0.18)))  # ~18% of input length
    try:
        result = _summarizer(
            safe_text,
            max_length=target,
            min_length=min(max(20, target // 2), target - 5),
            do_sample=False,
        )
        return result[0]["summary_text"].strip()
    except Exception:
        # very long/HTML-heavy emails—fallback: trimmed preview
        return _clean_text(text)[:400] + ("..." if len(text) > 400 else "")

# ---- meeting time extraction (Asia/Kolkata) ----
def extract_meeting_start_local(body: str, email_dt) -> Optional[str]:
    """
    Try to find a meeting start datetime in the email body.
    Returns an ISO string **without timezone** in Asia/Kolkata local time
    (so it matches calendar_utils' 'Asia/Kolkata' timezone field).
    """
    if not body and not email_dt:
        return None

    settings = {
        "PREFER_DATES_FROM": "future",
        "TIMEZONE": "Asia/Kolkata",
        "RETURN_AS_TIMEZONE_AWARE": True,
    }

    # 1) search in text for any date-times
    found: Optional[Tuple[str, object]] = None
    try:
        hits = search_dates(body or "", settings=settings) or []
        # prefer the first future-ish hit
        for _, dt in hits:
            found = ("", dt)
            break
    except Exception:
        found = None

    if found:
        dt = found[1]
    else:
        # 2) if no explicit time found, fallback: same-day at 15:00 if body implies a meeting
        if email_dt is None:
            return None
        dt = email_dt

    # normalize to Asia/Kolkata, then drop tzinfo for calendar_utils
    try:
        dt_local = dt.astimezone(ZoneInfo("Asia/Kolkata"))
    except Exception:
        dt_local = dt  # if it's already naive, assume it's local

    # If the text had no time, set a default 30-min from now-ish on same day afternoon
    if dt_local.tzinfo is None:
        # keep naive as-is
        iso_local = dt_local.replace(microsecond=0).isoformat()
    else:
        iso_local = dt_local.replace(tzinfo=None, microsecond=0).isoformat()

    return iso_local
