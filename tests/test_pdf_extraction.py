# .\.venv\Scripts\python.exe -m pytest -q

from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError

from piprag.pdf_extraction import pdf_extraction_reader

PDFS_DIR = Path(__file__).parent / "tests_pdfs"


def test_blank_pdf_returns_no_pages():
    pages = pdf_extraction_reader(PDFS_DIR / "blank.pdf")

    assert pages == []


def test_extracts_text_with_original_page_number():
    pages = pdf_extraction_reader(PDFS_DIR / "TestPDF.pdf")

    assert pages == [(1, "Test PDF File ")]


def test_skips_blank_pages_without_renumbering(tmp_path):
    source_reader = PdfReader(PDFS_DIR / "TestPDF.pdf")
    writer = PdfWriter()
    writer.add_page(source_reader.pages[0])
    writer.add_blank_page(width=100, height=100)
    writer.add_page(source_reader.pages[0])
    pdf_path = tmp_path / "text_and_blank_pages.pdf"

    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    pages = pdf_extraction_reader(pdf_path)

    assert pages == [(1, "Test PDF File "), (3, "Test PDF File ")]


def test_invalid_pdf_raises_pdf_read_error(tmp_path):
    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_bytes(b"not a PDF")

    with pytest.raises(PdfReadError):
        pdf_extraction_reader(pdf_path)
