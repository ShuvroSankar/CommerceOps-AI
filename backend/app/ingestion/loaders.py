from pathlib import Path
import fitz  # PyMuPDF


SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


def load_txt(path: Path) -> str:
    """Read a UTF-8 text document."""
    return path.read_text(encoding="utf-8")


def load_pdf(path: Path) -> str:
    """Extract text from all pages of a PDF."""
    pages = []

    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append(text)

    return "\n\n".join(pages)


def load_document(path: Path) -> str:
    """Load a supported document based on its extension."""
    extension = path.suffix.lower()

    if extension == ".txt":
        return load_txt(path)

    if extension == ".pdf":
        return load_pdf(path)

    raise ValueError(f"Unsupported file type: {extension}")


def discover_documents(directory: Path) -> list[Path]:
    """Find supported documents recursively."""
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
