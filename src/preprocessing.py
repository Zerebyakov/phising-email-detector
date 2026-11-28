
import re
import pandas as pd

URL_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)\S+"
)

EMAIL_RE = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
)

IP_RE = re.compile(
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
)

HTML_RE = re.compile(
    r"<[^>]+>"
)

LONG_NUMBER_RE = re.compile(
    r"\b\d{5,}\b"
)

SPACE_RE = re.compile(
    r"\s+"
)


def preprocess_email(text):

    text = "" if pd.isna(text) else str(text)

    text = text.lower()

    text = HTML_RE.sub(" ", text)

    text = URL_RE.sub(" urltoken ", text)

    text = EMAIL_RE.sub(" emailtoken ", text)

    text = IP_RE.sub(" iptoken ", text)

    text = LONG_NUMBER_RE.sub(
        " numbertoken ",
        text
    )

    text = re.sub(
        r"[^a-z0-9_\s]",
        " ",
        text
    )

    text = SPACE_RE.sub(
        " ",
        text
    ).strip()

    return text
