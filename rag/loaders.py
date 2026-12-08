"""Strict local document-manifest loader for text, Markdown, HTML and PDF."""

from __future__ import annotations

import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .schemas import SourceDocument


class DocumentLoadError(ValueError):
    pass


class _HTMLExtractor(HTMLParser):
    _BLOCKS = {"p", "div", "section", "article", "li", "br", "tr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._ignored = 0
        self._title = False
        self._heading_level: int | None = None
        self._heading_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript"}:
            self._ignored += 1
        elif self._ignored:
            return
        elif tag == "title":
            self._title = True
        elif tag in {"h1", "h2", "h3"}:
            self._heading_level = int(tag[1])
            self._heading_parts = []
        elif tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript"} and self._ignored:
            self._ignored -= 1
            return
        if self._ignored:
            return
        if tag == "title":
            self._title = False
        elif tag in {"h1", "h2", "h3"} and self._heading_level is not None:
            heading = " ".join(self._heading_parts).strip()
            if heading:
                self.parts.append(f"\n{'#' * self._heading_level} {heading}\n")
            self._heading_level = None
            self._heading_parts = []
        elif tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignored:
            return
        clean = re.sub(r"\s+", " ", data).strip()
        if not clean:
            return
        if self._title:
            self.title_parts.append(clean)
        elif self._heading_level is not None:
            self._heading_parts.append(clean)
        else:
            self.parts.append(clean + " ")

    def result(self) -> tuple[str, str]:
        text = "".join(self.parts)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return " ".join(self.title_parts).strip(), text


def _load_html(path: Path) -> tuple[str, dict[str, Any], str]:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError("HTML document is not valid UTF-8") from exc
    parser = _HTMLExtractor()
    parser.feed(raw)
    parser.close()
    title, text = parser.result()
    return text, {"extracted_title": title, "document_format": "html"}, title


def _page_lines(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]


def _load_pdf(path: Path) -> tuple[str, dict[str, Any], str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf is required for PDF text extraction; OCR is not supported") from exc
    try:
        reader = PdfReader(str(path))
        pages = [_page_lines(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:
        raise DocumentLoadError("PDF text extraction failed") from exc
    non_empty = [lines for lines in pages if lines]
    if not non_empty:
        raise DocumentLoadError("scanned PDF or PDF without extractable text; OCR is not supported")

    first_counts = Counter(lines[0] for lines in non_empty if lines)
    last_counts = Counter(lines[-1] for lines in non_empty if lines)
    repeated_headers = {value for value, count in first_counts.items() if count >= 2}
    repeated_footers = {value for value, count in last_counts.items() if count >= 2}
    blocks: list[str] = []
    page_numbers: list[int] = []
    for number, lines in enumerate(pages, 1):
        clean = list(lines)
        if clean and clean[0] in repeated_headers:
            clean.pop(0)
        if clean and clean[-1] in repeated_footers:
            clean.pop()
        if clean:
            page_numbers.append(number)
            blocks.append(f"# 第{number}页\n" + "\n".join(clean))
    text = "\n\n".join(blocks).strip()
    # Replace lone surrogate code points emitted by some PDF extractors.
    text = text.encode("utf-8", "replace").decode("utf-8")
    if not text:
        raise DocumentLoadError("PDF contains only repeated headers or footers")
    metadata = {
        "document_format": "pdf",
        "page_count": len(pages),
        "extractable_pages": page_numbers,
        "ocr_used": False,
        "repeated_header_footer_removed": bool(repeated_headers or repeated_footers),
    }
    return text, metadata, ""


def _load_text(path: Path) -> tuple[str, dict[str, Any], str]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError("document is not valid UTF-8") from exc
    return text, {"document_format": path.suffix.lower().lstrip(".")}, ""


def load_documents(manifest_path: str | Path) -> list[SourceDocument]:
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"document manifest not found: {manifest.name}")
    root = manifest.parent.resolve()
    documents: list[SourceDocument] = []
    seen: set[str] = set()
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise DocumentLoadError(f"invalid JSON at line {line_number}") from exc
            if not isinstance(item, dict):
                raise DocumentLoadError(f"manifest line {line_number} must be an object")
            for required in ("doc_id", "file_path"):
                if not isinstance(item.get(required), str) or not item[required].strip():
                    raise DocumentLoadError(f"invalid {required} at line {line_number}")
            doc_id = item["doc_id"]
            if doc_id in seen:
                raise DocumentLoadError(f"duplicate doc_id at line {line_number}: {doc_id}")
            seen.add(doc_id)
            file_path = Path(item["file_path"])
            if file_path.is_absolute():
                raise DocumentLoadError(f"absolute file_path is not allowed at line {line_number}")
            resolved = (root / file_path).resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                raise DocumentLoadError(f"file_path escapes manifest directory at line {line_number}") from None
            suffix = resolved.suffix.lower()
            if suffix not in {".md", ".txt", ".html", ".pdf"}:
                raise DocumentLoadError(f"unsupported document extension at line {line_number}")
            if not resolved.is_file():
                qualifier = "unsupported or " if suffix == ".pdf" else ""
                raise DocumentLoadError(f"{qualifier}missing document file at line {line_number}")
            if suffix == ".html":
                text, adapter_metadata, extracted_title = _load_html(resolved)
            elif suffix == ".pdf":
                text, adapter_metadata, extracted_title = _load_pdf(resolved)
            else:
                text, adapter_metadata, extracted_title = _load_text(resolved)
            if not text.strip():
                raise DocumentLoadError(f"empty document at line {line_number}")
            title = item.get("title") or extracted_title
            if not isinstance(title, str) or not title.strip():
                raise DocumentLoadError(f"invalid title at line {line_number}")
            raw_metadata = item.get("metadata", {})
            if not isinstance(raw_metadata, dict):
                raise DocumentLoadError(f"metadata must be an object at line {line_number}")
            metadata: dict[str, Any] = {**raw_metadata, **adapter_metadata}
            metadata["manifest_file_path"] = file_path.as_posix()
            documents.append(SourceDocument(
                doc_id=doc_id,
                title=title.strip(),
                text=text,
                source_type=_optional_string(item, "source_type", line_number),
                publisher=_optional_string(item, "publisher", line_number),
                source_url=_optional_string(item, "source_url", line_number),
                publish_date=_optional_string(item, "publish_date", line_number),
                version=_optional_string(item, "version", line_number),
                license_note=_optional_string(item, "license_note", line_number),
                metadata=metadata,
            ))
    if not documents:
        raise DocumentLoadError("document manifest contains no documents")
    return documents


def _optional_string(item: dict[str, Any], name: str, line_number: int) -> str:
    value = item.get(name, "")
    if not isinstance(value, str):
        raise DocumentLoadError(f"{name} must be a string at line {line_number}")
    return value
