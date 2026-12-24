"""
SupplyScope Document Loader
---------------------------
Loads text from .txt, .docx, .pdf, and .xlsx files for the document-QA
pipeline. This module only extracts text; it does not call any AI API.

Expected project layout:
SupplyScope/
    Documents/
        uploaded/
    Dataset/
        Document_Intelligence/
            document_loader.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import logging

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".docx", ".pdf", ".xlsx"}


class SupplyScopeDocumentLoader:
    """Extract readable text from supported supply-chain documents."""

    def __init__(self, documents_dir: str | Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.documents_dir = (
            Path(documents_dir).expanduser().resolve()
            if documents_dir is not None
            else project_root / "Documents" / "uploaded"
        )

    def load_file(self, file_path: str | Path) -> dict[str, Any]:
        """Load one supported file and return its source, type, and extracted text."""
        path = Path(file_path).expanduser().resolve()

        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if not path.is_file():
            raise ValueError(f"Expected a file, not a directory: {path}")

        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported file type '{extension}'. Supported types: {supported}"
            )

        if extension == ".txt":
            extracted_text = self._read_txt(path)
        elif extension == ".docx":
            extracted_text = self._read_docx(path)
        elif extension == ".pdf":
            extracted_text = self._read_pdf(path)
        else:  # .xlsx
            extracted_text = self._read_xlsx(path)

        extracted_text = extracted_text.strip()
        return {
            "source": path.name,
            "path": str(path),
            "file_type": extension[1:],
            "text": extracted_text,
            "character_count": len(extracted_text),
            "empty": not bool(extracted_text),
        }

    def load_all(self, directory: str | Path | None = None) -> list[dict[str, Any]]:
        """Load all supported files in a directory, including nested folders."""
        folder = (
            Path(directory).expanduser().resolve()
            if directory is not None
            else self.documents_dir
        )
        if not folder.exists():
            raise FileNotFoundError(
                f"Documents folder not found: {folder}\n"
                "Create Documents/uploaded and place your files there."
            )
        if not folder.is_dir():
            raise ValueError(f"Expected a directory: {folder}")

        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        documents: list[dict[str, Any]] = []
        errors: list[str] = []

        for path in files:
            try:
                document = self.load_file(path)
                if document["empty"]:
                    logger.warning("No text extracted from %s", path.name)
                documents.append(document)
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
                logger.exception("Could not load document %s", path)

        if errors and not documents:
            raise RuntimeError(
                "No documents could be loaded. Errors:\n" + "\n".join(errors)
            )
        return documents

    @staticmethod
    def _read_txt(path: Path) -> str:
        return path.read_text(encoding="utf-8-sig", errors="replace")

    @staticmethod
    def _read_docx(path: Path) -> str:
        try:
            from docx import Document
        except ImportError as exc:
            raise ImportError(
                "Reading .docx files requires python-docx. Install it with: "
                "python -m pip install python-docx"
            ) from exc

        doc = Document(str(path))
        sections: list[str] = []

        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                sections.append(text)

        for table_index, table in enumerate(doc.tables, start=1):
            sections.append(f"[Table {table_index}]")
            for row in table.rows:
                cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
                if any(cells):
                    sections.append(" | ".join(cells))

        return "\n".join(sections)

    @staticmethod
    def _read_pdf(path: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "Reading .pdf files requires pypdf. Install it with: "
                "python -m pip install pypdf"
            ) from exc

        reader = PdfReader(str(path))
        page_text: list[str] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                page_text.append(f"[Page {page_number}]\n{text}")
        return "\n\n".join(page_text)

    @staticmethod
    def _read_xlsx(path: Path) -> str:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ImportError(
                "Reading .xlsx files requires openpyxl. Install it with: "
                "python -m pip install openpyxl"
            ) from exc

        workbook = load_workbook(
            filename=str(path),
            read_only=True,
            data_only=True,
        )
        sections: list[str] = []
        try:
            for worksheet in workbook.worksheets:
                sections.append(f"[Sheet: {worksheet.title}]")
                for row in worksheet.iter_rows(values_only=True):
                    values = [
                        str(value).strip()
                        for value in row
                        if value is not None and str(value).strip()
                    ]
                    if values:
                        sections.append(" | ".join(values))
        finally:
            workbook.close()

        return "\n".join(sections)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    loader = SupplyScopeDocumentLoader()
    try:
        docs = loader.load_all()
        print(f"Loaded {len(docs)} document(s).")
        for doc in docs:
            print(
                f"- {doc['source']}: {doc['character_count']} characters"
                + (" [EMPTY TEXT]" if doc["empty"] else "")
            )
    except Exception as exc:
        print(f"Document loader check failed: {exc}")
