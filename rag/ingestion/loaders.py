"""Document loaders for PDF and TXT files."""

from __future__ import annotations

import base64
import hashlib
import io
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from core.errors import RetrievalError
from rag.ingestion.normalizer import is_effectively_empty, normalize_whitespace

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt"})

_SAFE_SLUG = re.compile(r"[^a-zA-Z0-9_-]+")
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_BT_ET_RE = re.compile(rb"BT\b(.*?)\bET", re.DOTALL)
_COMBINED_TEXT_OP_RE = re.compile(
    rb"\[(.*?)\]\s*TJ|(\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]+>)\s*(?:Tj|'|\"(?=\s|$))",
    re.DOTALL,
)


@dataclass(frozen=True)
class DocumentPage:
    """Represents extracted text from one logical page (or whole TXT file)."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """Represents a validated, loaded document ready for chunking."""

    doc_id: str
    doc_name: str
    source_path: str
    file_type: str
    pages: list[DocumentPage] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Return all normalized page texts joined together."""
        return "\n\n".join(page.text for page in self.pages if page.text)


def generate_doc_id(doc_name: str, content: bytes | None = None) -> str:
    """Create a deterministic, filesystem-safe document identifier."""
    stem = Path(doc_name).stem or "document"
    slug = _SAFE_SLUG.sub("_", stem).strip("_").lower() or "document"
    digest_source = content if content is not None else doc_name.encode("utf-8")
    short_hash = hashlib.sha256(digest_source).hexdigest()[:10]
    return f"{slug[:40]}-{short_hash}"


def load_document(path: str | Path, doc_id: str | None = None) -> LoadedDocument:
    """Load and validate a PDF or TXT document from disk."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise RetrievalError(f"Document file not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise RetrievalError(
            f"Unsupported file type '{ext or '(none)'}' for '{file_path.name}'. "
            f"Supported types: {supported}."
        )

    raw_bytes = file_path.read_bytes()
    return load_bytes(
        raw_bytes,
        filename=file_path.name,
        source_path=str(file_path),
        doc_id=doc_id,
    )


def load_bytes(
    data: bytes,
    filename: str,
    *,
    source_path: str | None = None,
    doc_id: str | None = None,
) -> LoadedDocument:
    """Load and validate a PDF or TXT document from raw bytes."""
    if not data:
        raise RetrievalError(f"Document '{filename}' is empty (0 bytes).")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise RetrievalError(
            f"Unsupported file type '{ext or '(none)'}' for '{filename}'. "
            f"Supported types: {supported}."
        )

    resolved_id = doc_id or generate_doc_id(filename, data)
    resolved_path = source_path or filename

    if ext == ".txt":
        pages = _extract_txt_pages(data, filename)
        file_type = "txt"
    else:
        pages = _extract_pdf_pages(data, filename)
        file_type = "pdf"

    if not pages:
        raise RetrievalError(f"Document '{filename}' contains no extractable text.")

    return LoadedDocument(
        doc_id=resolved_id,
        doc_name=filename,
        source_path=resolved_path,
        file_type=file_type,
        pages=pages,
    )


def _extract_txt_pages(data: bytes, filename: str) -> list[DocumentPage]:
    """Decode TXT bytes and normalize text. Rejects binary/corrupt payloads."""
    if b"\x00" in data:
        raise RetrievalError(f"TXT file '{filename}' appears to be binary or corrupted.")

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise RetrievalError(f"Could not decode TXT file '{filename}' as text.")

    normalized = normalize_whitespace(text)
    if is_effectively_empty(normalized):
        return []
    return [DocumentPage(page_number=None, text=normalized)]


def _extract_pdf_pages(data: bytes, filename: str) -> list[DocumentPage]:
    """Extract per-page text from PDF bytes using available parsers."""
    if not data.lstrip().startswith(b"%PDF-"):
        raise RetrievalError(f"File '{filename}' is not a valid PDF document.")

    raw_pages: list[tuple[int, str]] | None = None
    last_error: Exception | None = None

    for extractor in (
        _extract_with_pypdf,
        _extract_with_pymupdf,
        _extract_with_pdfplumber,
    ):
        try:
            raw_pages = extractor(data)
            if raw_pages is not None:
                break
        except ImportError:
            continue
        except Exception as exc:  # noqa: BLE001 - try fallback or surface error
            last_error = exc

    if raw_pages is None:
        try:
            raw_pages = _extract_with_builtin_pdf_parser(data)
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(
                f"Failed to parse PDF '{filename}': {last_error or exc}"
            ) from exc

    if not raw_pages and last_error is not None:
        raise RetrievalError(f"Failed to parse PDF '{filename}': {last_error}") from last_error

    pages: list[DocumentPage] = []
    for page_num, page_text in raw_pages:
        normalized = normalize_whitespace(page_text)
        if not is_effectively_empty(normalized):
            pages.append(DocumentPage(page_number=page_num, text=normalized))
    return pages


def _extract_with_pypdf(data: bytes) -> list[tuple[int, str]]:
    from pypdf import PdfReader  # type: ignore[import-not-found]

    reader = PdfReader(io.BytesIO(data))
    return [
        (idx, page.extract_text() or "")
        for idx, page in enumerate(reader.pages, start=1)
    ]


def _extract_with_pymupdf(data: bytes) -> list[tuple[int, str]]:
    import fitz  # type: ignore[import-not-found]

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return [
            (idx, page.get_text("text") or "")
            for idx, page in enumerate(doc, start=1)
        ]
    finally:
        doc.close()


def _extract_with_pdfplumber(data: bytes) -> list[tuple[int, str]]:
    import pdfplumber  # type: ignore[import-not-found]

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return [
            (idx, page.extract_text() or "")
            for idx, page in enumerate(pdf.pages, start=1)
        ]


def _extract_with_builtin_pdf_parser(data: bytes) -> list[tuple[int, str]]:
    """Lightweight pure-Python PDF text extractor for standard/FlateDecode streams.

    Used only when no third-party PDF library (pypdf, PyMuPDF, pdfplumber) is installed.
    """
    if b"%%EOF" not in data and b"/Type" not in data:
        raise ValueError("Invalid PDF structure")

    page_texts: list[tuple[int, str]] = []
    page_num = 0
    for match in _STREAM_RE.finditer(data):
        stream_bytes = match.group(1)
        decoded_stream = _maybe_decompress_stream(stream_bytes)
        if b"BT" not in decoded_stream or b"ET" not in decoded_stream:
            continue
        extracted = _extract_text_operators(decoded_stream)
        if extracted.strip():
            page_num += 1
            page_texts.append((page_num, extracted))

    return page_texts


def _maybe_decompress_stream(stream_bytes: bytes) -> bytes:
    """Decompress ASCII85/FlateDecode PDF streams when encoded; else return raw bytes."""
    stripped = stream_bytes.strip(b"\r\n")
    candidates = [stream_bytes, stripped]

    if stripped.endswith(b"~>"):
        try:
            a85_decoded = base64.a85decode(stripped, adobe=True)
            candidates.insert(0, a85_decoded)
        except Exception:  # noqa: BLE001
            pass

    for candidate in candidates:
        try:
            return zlib.decompress(candidate)
        except zlib.error:
            continue
    return candidates[0]


def _extract_text_operators(content: bytes) -> str:
    """Extract literal and hex strings from PDF BT..ET text blocks."""
    chunks: list[str] = []
    for block in _BT_ET_RE.findall(content):
        block_parts: list[str] = []
        # Handle TJ arrays and Tj/'/" operators in order of appearance.
        for m in _COMBINED_TEXT_OP_RE.finditer(block):
            if m.group(1) is not None:
                array_body = m.group(1)
                parts = []
                for token in re.finditer(rb"\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]+>", array_body):
                    parts.append(_decode_pdf_token(token.group(0)))
                if parts:
                    block_parts.append("".join(parts))
            elif m.group(2) is not None:
                block_parts.append(_decode_pdf_token(m.group(2)))
        if block_parts:
            chunks.append(" ".join(block_parts))
    return "\n".join(chunks)


def _decode_pdf_token(token: bytes) -> str:
    """Decode a PDF literal string (...) or hex string <...>."""
    if token.startswith(b"(") and token.endswith(b")"):
        inner = token[1:-1]
        inner = (
            inner.replace(rb"\n", b"\n")
            .replace(rb"\r", b"\r")
            .replace(rb"\t", b"\t")
            .replace(rb"\(", b"(")
            .replace(rb"\)", b")")
            .replace(rb"\\", b"\\")
        )
        return inner.decode("utf-8", errors="replace")

    if token.startswith(b"<") and token.endswith(b">"):
        hex_str = re.sub(rb"\s+", b"", token[1:-1])
        if len(hex_str) % 2 == 1:
            hex_str += b"0"
        raw = bytes.fromhex(hex_str.decode("ascii"))
        if raw.startswith(b"\xfe\xff"):
            return raw[2:].decode("utf-16-be", errors="replace")
        return raw.decode("latin-1", errors="replace")

    return ""
