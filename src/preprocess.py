import re
import unicodedata
from html import unescape

HTML = re.compile(r"</?[a-zA-Z][^<>]*>")
URL = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w{2,}\b")
MENTION = re.compile(r"(?<!\w)@[\w.]+")
PHONE = re.compile(r"(?<!\w)(?:(?:\+90|0090|0)[ .-]*)?\(?[2-5]\d{2}\)?[ .-]*\d{3}[ .-]*\d{2}[ .-]*\d{2}(?!\w)")
STARS = re.compile(r"\b(?:[0-5](?:[.,]\d+)?\s*(?:yıldız|puan)|[0-5]\s*/\s*5|5\s+üzerinden\s+[0-5](?:[.,]\d+)?)\b", flags=re.IGNORECASE)
REPEAT = re.compile(r"([^\W\d_])\1{2,}")


def tr_lower(text):
    normalized = unicodedata.normalize("NFC", text)
    return normalized.translate(str.maketrans({"I": "ı", "İ": "i"})).lower().replace("i\u0307", "i")


def scrub(text):
    # Replace tags with spaces so adjoining words never merge.
    text = HTML.sub(" ", unescape(unicodedata.normalize("NFC", text)))
    for pattern in (URL, EMAIL, MENTION, PHONE):
        text = pattern.sub(" ", text)
    return " ".join(text.split())


def for_transformer(text):
    text = scrub(text)
    return " ".join(STARS.sub(" ", text).split())


def for_baseline(text):
    return REPEAT.sub(r"\1", tr_lower(for_transformer(text)))


def duplicate_key(text):
    # Ignore punctuation, emoji and capitalization when grouping copies.
    return "".join(char for char in for_baseline(text) if char.isalnum())
