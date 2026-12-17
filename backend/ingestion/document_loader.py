import pdfplumber
from pathlib import Path
from typing import Any


class NoExtractableTextError(ValueError):
    """The PDF has no text layer that the ingestion pipeline can read."""


def load_pdf(file_path: str) -> list[dict[str, Any]]:
    """Return list of {text, page, source} dicts."""
    path = Path(file_path)
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"text": text, "page": i, "source": path.name})
    return pages
