import re


def split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split a long paragraph at sentence or word boundaries."""
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = re.split(r"(?<=[.!?])\s+", paragraph)

    pieces = []
    current = ""

    for sentence in sentences:
        # A single sentence can itself exceed the limit.
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""

            words = sentence.split()
            word_chunk = ""

            for word in words:
                candidate = f"{word_chunk} {word}".strip()

                if len(candidate) > max_chars and word_chunk:
                    pieces.append(word_chunk)
                    word_chunk = word
                else:
                    word_chunk = candidate

            if word_chunk:
                current = word_chunk

            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        pieces.append(current)

    return pieces


def chunk_text(
    text: str,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[str]:
    """
    Group paragraphs into chunks.

    Overlap copies a small amount of preceding context into
    the next chunk to reduce boundary-related information loss.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be between 0 and max_chars")

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    units = []

    for paragraph in paragraphs:
        units.extend(split_oversized_paragraph(paragraph, max_chars))

    chunks = []
    current = ""

    for unit in units:
        candidate = f"{current}\n\n{unit}".strip()

        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)

        if overlap_chars:
            overlap = current[-overlap_chars:].strip()
        else:
            overlap = ""

        current = f"{overlap}\n\n{unit}".strip() if overlap else unit

        # A unit may be larger than the remaining space after overlap.
        if len(current) > max_chars:
            current = unit

    if current:
        chunks.append(current)

    return chunks
