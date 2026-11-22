import io
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)


def extract_text_from_file(file_path: Union[str, Path]) -> str:
    """
    Extracts plain text from .pdf, .docx, .txt, or .md documents.
    Preserves clean paragraph structure for vector chunking.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_from_pdf(path)
    elif suffix == ".docx":
        return _extract_from_docx(path)
    elif suffix in [".txt", ".md"]:
        return _extract_from_text(path)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Supported: .pdf, .docx, .txt, .md")


def _extract_from_pdf(path: Path) -> str:
    """Extracts text page-by-page using pypdf."""
    import pypdf

    text_parts: list[str] = []
    with open(path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                text_parts.append(page_text.strip())

    extracted = "\n\n".join(text_parts).strip()
    if not extracted:
        logger.warning("PDF '%s' yielded 0 characters of text.", path.name)
    return extracted


def _extract_from_docx(path: Path) -> str:
    """Extracts text from paragraphs and tables using python-docx."""
    import docx

    doc = docx.Document(str(path))
    text_parts: list[str] = []

    # 1. Paragraphs
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            text_parts.append(para.text.strip())

    # 2. Tables
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                text_parts.append(" | ".join(row_text))

    return "\n\n".join(text_parts).strip()


def _extract_from_text(path: Path) -> str:
    """Reads raw text or markdown file with UTF-8 and fallback encoding."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1").strip()

