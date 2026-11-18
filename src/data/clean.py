"""Text cleaning and normalization pipeline for ML educational texts."""

import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize unicode, strip unwanted non-printable characters, and format whitespace."""
    if not text:
        return ""
    # Normalize unicode (NFKC)
    text = unicodedata.normalize("NFKC", text)
    # Replace non-standard horizontal whitespace with standard spaces
    text = re.sub(r"[\t\r\f\v]+", " ", text)
    # Strip line-by-line whitespace
    lines = [re.sub(r" +", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Compress excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
