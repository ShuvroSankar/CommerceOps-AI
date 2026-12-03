import re


def clean_text(text: str) -> str:
    """
    Normalize extracted text without removing meaningful
    punctuation, numbers, or paragraph boundaries.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize horizontal whitespace.
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive blank lines.
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)

    return text.strip()
