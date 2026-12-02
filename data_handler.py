from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import CHUNK_SIZE, CHUNK_OVERLAP


def ingest_pdf(source, filename=None):
    """Read a path or an uploaded file one page at a time."""
    name = filename or Path(source).name
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as file:
            return ingest_pdf(file, name)

    if Path(name).suffix.lower() != ".pdf":
        raise ValueError(f"{name}: only PDF files are supported.")
    try:
        source.seek(0)
        reader = PdfReader(source)
        if reader.is_encrypted:
            raise ValueError("password-protected PDFs are unsupported")

        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                documents.append(Document(
                    page_content=content,
                    metadata={"source": name, "page": page_number},
                ))
    except Exception as exc:
        raise ValueError(f"{name}: could not read PDF ({exc}).") from exc

    if not documents:
        raise ValueError(f"{name}: no readable text was found. Scanned PDFs need OCR.")
    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)
