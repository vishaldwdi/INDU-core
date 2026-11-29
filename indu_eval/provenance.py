"""
Archival provenance data model and layout-preserving Markdown parser.

Extracts structured chunks with explicit PDF page, print page, and footnote tracking
from sanitized historical and scholarly documents formatted with [[PDF_PAGE: X | PRINT_PAGE: Y]].
"""

from __future__ import annotations

import hashlib
import re
from typing import List, Optional

from pydantic import BaseModel, Field


PAGE_MARKER_REGEX = re.compile(
    r"\[\[PDF_PAGE:\s*(?P<pdf_page>\d+)(?:\s*\|\s*PRINT_PAGE:\s*(?P<print_page>[^\]]+))?\]\]",
    re.IGNORECASE,
)

FOOTNOTE_DEF_REGEX = re.compile(
    r"^\[\^(?P<fn_id>[^\]]+)\]:\s*(?P<fn_text>.+)$",
    re.MULTILINE,
)


class ArchivalChunk(BaseModel):
    """Structured chunk preserving historiographical provenance and layout metadata."""

    source_id: str = Field(description="Unique identifier of primary document or corpus item")
    pdf_page: int = Field(ge=1, description="1-based physical page index in source document")
    print_page: Optional[str] = Field(default=None, description="Original archival/print folio or page number")
    content: str = Field(description="Verbatim or sanitized textual content of the chunk")
    ocr_condition: str = Field(
        default="raw_ocr",
        description="OCR quality state: 'raw_ocr' or 'corrected_context'",
    )
    footnotes: List[str] = Field(default_factory=list, description="Footnotes or marginalia on this page")
    trace_id: Optional[str] = Field(default=None, description="Linked OpenTelemetry trace ID")
    chunk_hash: str = Field(default="", description="Deterministic SHA-256 fingerprint of the chunk")

    def model_post_init(self, __context) -> None:
        if not self.chunk_hash:
            payload = f"{self.source_id}:{self.pdf_page}:{self.print_page}:{self.content.strip()}"
            self.chunk_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def parse_paginated_markdown(
    text: str,
    source_id: str,
    ocr_condition: str = "raw_ocr",
    trace_id: Optional[str] = None,
) -> List[ArchivalChunk]:
    """Parse Markdown with [[PDF_PAGE: X | PRINT_PAGE: Y]] markers into ArchivalChunks."""
    matches = list(PAGE_MARKER_REGEX.finditer(text))
    if not matches:
        # Fallback if no page marker exists: entire text is treated as page 1
        return [
            ArchivalChunk(
                source_id=source_id,
                pdf_page=1,
                print_page=None,
                content=text.strip(),
                ocr_condition=ocr_condition,
                trace_id=trace_id,
            )
        ]

    chunks: List[ArchivalChunk] = []

    for i, match in enumerate(matches):
        pdf_page = int(match.group("pdf_page"))
        raw_print = match.group("print_page")
        print_page = raw_print.strip() if raw_print else None

        start_idx = match.end()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        page_segment = text[start_idx:end_idx].strip()

        # Extract footnotes local to this page segment
        footnotes = [
            fn_match.group("fn_text").strip()
            for fn_match in FOOTNOTE_DEF_REGEX.finditer(page_segment)
        ]

        # Clean footnote definitions from main content block
        cleaned_content = FOOTNOTE_DEF_REGEX.sub("", page_segment).strip()

        chunks.append(
            ArchivalChunk(
                source_id=source_id,
                pdf_page=pdf_page,
                print_page=print_page,
                content=cleaned_content,
                ocr_condition=ocr_condition,
                footnotes=footnotes,
                trace_id=trace_id,
            )
        )

    return chunks
