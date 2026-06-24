"""Document loading: extracts plain text from TXT, PDF, and DOCX files."""

import io
from pypdf import PdfReader
from docx import Document as DocxDocument


def load_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")


def load_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n\n".join(pages)


def load_docx(file_bytes: bytes) -> str:
    doc = DocxDocument(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def load_document(filename: str, file_bytes: bytes) -> str:
    """Dispatch to the correct loader based on file extension."""
    lower = filename.lower()
    if lower.endswith(".txt"):
        return load_txt(file_bytes)
    elif lower.endswith(".pdf"):
        return load_pdf(file_bytes)
    elif lower.endswith(".docx"):
        return load_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {filename}")