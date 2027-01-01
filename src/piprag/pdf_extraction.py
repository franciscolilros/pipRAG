from pathlib import Path

from pypdf import PdfReader


def pdf_extraction_reader(pdf: str | Path) -> list[tuple[int, str]]:
    reader = PdfReader(pdf)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, text))

    return pages