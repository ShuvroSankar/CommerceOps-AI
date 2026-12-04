import re

from app.ingestion.chunker import chunk_text


# A new retrievable unit starts at a numbered heading ("3. Delivery Charges"),
# an FAQ question ("Q: ..."), or a catalog record ("PRODUCT: ...").
SECTION_START = re.compile(
    r"^(?:\d+\.\s+\S.*|Q:\s+\S.*|PRODUCT:\s+\S.*)$",
    re.MULTILINE,
)

METADATA_LINE = re.compile(r"^(?:Version|Last Updated):", re.IGNORECASE)


def extract_title(header: str) -> str:
    """Build a short document title from the lines before the first section."""
    lines = [
        line.strip()
        for line in header.splitlines()
        if line.strip() and not METADATA_LINE.match(line.strip())
    ]
    return " - ".join(lines)


def chunk_document(
    text: str,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[dict]:
    """
    Split a document into one chunk per logical section.

    Every chunk is prefixed with the document title so that a section
    such as "Delivery Charges" still carries its context (which policy
    it belongs to) once it is embedded on its own.

    Documents without recognizable sections (for example PDFs) fall
    back to paragraph-based chunking.

    Returns dicts with "section" (heading or None) and "content".
    """
    matches = list(SECTION_START.finditer(text))

    if not matches:
        return [
            {"section": None, "content": content}
            for content in chunk_text(text, max_chars, overlap_chars)
        ]

    title = extract_title(text[: matches[0].start()])
    prefix = f"{title}\n" if title else ""

    # A very long title would leave no room for the section itself.
    if len(prefix) >= max_chars // 2:
        prefix = ""

    budget = max_chars - len(prefix)
    chunks = []

    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.start():end].strip()
        heading = match.group(0).strip()

        if len(body) <= budget:
            pieces = [body]
        else:
            pieces = chunk_text(
                body,
                max_chars=budget,
                overlap_chars=min(overlap_chars, budget // 4),
            )

        for piece in pieces:
            chunks.append({"section": heading, "content": prefix + piece})

    return chunks
