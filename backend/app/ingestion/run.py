import hashlib
import json
import os
from pathlib import Path

from app.ingestion.loaders import discover_documents, load_document
from app.ingestion.cleaner import clean_text
from app.ingestion.sections import chunk_document


RAW_DIR = Path(os.getenv("DATA_RAW_DIR", "/data/raw"))
PROCESSED_DIR = Path(os.getenv("DATA_PROCESSED_DIR", "/data/processed"))


def run_ingestion() -> list[dict]:
    documents = discover_documents(RAW_DIR)

    if not documents:
        print(f"No supported documents found in {RAW_DIR}")
        return []

    all_chunks = []

    for document_path in documents:
        raw_text = load_document(document_path)
        cleaned_text = clean_text(raw_text)

        chunks = chunk_document(
            cleaned_text,
            max_chars=900,
            overlap_chars=120,
        )

        sha256 = hashlib.sha256(document_path.read_bytes()).hexdigest()

        for index, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "source": str(document_path.relative_to(RAW_DIR)),
                    "document_sha256": sha256,
                    "chunk_index": index,
                    "section": chunk["section"],
                    "content": chunk["content"],
                    "character_count": len(chunk["content"]),
                }
            )

        print(
            f"{document_path.name}: "
            f"{len(chunks)} chunks, "
            f"{len(cleaned_text)} characters"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "chunks.json"
    output_path.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nTotal documents: {len(documents)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Output: {output_path}")

    return all_chunks


if __name__ == "__main__":
    run_ingestion()
