"""Resume text extraction and section-aware chunking."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO, Union

import tiktoken

FileInput = Union[str, Path, bytes, BinaryIO]

SECTION_HEADERS = [
    "education",
    "skills",
    "technical skills",
    "projects",
    "experience",
    "work experience",
    "certifications",
    "summary",
]

MULTI_ENTRY_SECTIONS = {"projects", "experience", "work experience"}
CHUNK_TOKENS = 300
OVERLAP_TOKENS = 50

_enc = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _split_token_windows(text: str, max_tokens: int, overlap: int) -> list[str]:
    tokens = _enc.encode(text)
    if len(tokens) <= max_tokens:
        return [text.strip()] if text.strip() else []
    windows: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        windows.append(_enc.decode(tokens[start:end]).strip())
        if end >= len(tokens):
            break
        start = max(0, end - overlap)
    return [w for w in windows if w]


def _normalize_header(line: str) -> str | None:
    cleaned = re.sub(r"[^a-zA-Z\s/&-]", "", line).strip().lower()
    for header in SECTION_HEADERS:
        if cleaned == header or cleaned.startswith(header + " "):
            return "skills" if header == "technical skills" else header.replace("work experience", "experience")
    return None


def _section_key(header: str) -> str:
    if header in ("technical skills", "skills"):
        return "skills"
    if header in ("work experience", "experience"):
        return "experience"
    return header


def extract_text(file_path_or_bytes: FileInput, filename: str) -> str:
    """Extract raw text from PDF (pdfplumber) or TXT."""
    if isinstance(file_path_or_bytes, (str, Path)):
        path = Path(file_path_or_bytes)
        suffix = path.suffix.lower()
        raw_bytes = path.read_bytes()
        name = path.name
    else:
        if isinstance(file_path_or_bytes, bytes):
            raw_bytes = file_path_or_bytes
        else:
            raw_bytes = file_path_or_bytes.read()
        suffix = Path(filename).suffix.lower()
        name = filename

    if suffix == ".pdf":
        import pdfplumber

        parts: list[str] = []
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    parts.append(page_text)
        text = "\n".join(parts).strip()
        if not text:
            raise ValueError(f"No text extracted from PDF: {name}")
        return text

    if suffix in (".txt", ".text", ""):
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return raw_bytes.decode(encoding).strip()
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode text file: {name}")

    raise ValueError(f"Unsupported file type: {suffix or name}")


def _split_multi_entry(body: str) -> list[tuple[str, str]]:
    """Split projects/experience blocks on blank-line-separated entries."""
    entries = re.split(r"\n\s*\n", body.strip())
    results: list[tuple[str, str]] = []
    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue
        lines = [ln.strip() for ln in entry.splitlines() if ln.strip()]
        title = lines[0] if lines else "Untitled"
        results.append((title, entry))
    return results or [("Untitled", body.strip())]


def chunk_resume(raw_text: str) -> list[dict]:
    """Split resume text into section-aware chunks with metadata."""
    lines = raw_text.replace("\r\n", "\n").split("\n")
    sections: list[tuple[str, str, str]] = []
    current_header = "summary"
    current_title = "Summary"
    buffer: list[str] = []

    def flush(header: str, title: str, body: str) -> None:
        body = body.strip()
        if body:
            sections.append((header, title, body))

    for line in lines:
        header = _normalize_header(line)
        if header:
            if buffer:
                flush(current_header, current_title, "\n".join(buffer))
                buffer = []
            current_header = _section_key(header)
            current_title = line.strip().title()
            continue
        buffer.append(line)

    if buffer:
        flush(current_header, current_title, "\n".join(buffer))

    if not sections:
        sections.append(("summary", "Resume", raw_text.strip()))

    chunks: list[dict] = []
    for section, title, body in sections:
        sec = _section_key(section)
        if sec in MULTI_ENTRY_SECTIONS:
            for entry_title, entry_body in _split_multi_entry(body):
                for piece in _split_token_windows(entry_body, CHUNK_TOKENS, OVERLAP_TOKENS):
                    chunks.append(
                        {
                            "text": piece,
                            "metadata": {
                                "source_type": "resume",
                                "section": sec,
                                "title": entry_title,
                            },
                        }
                    )
        else:
            for piece in _split_token_windows(body, CHUNK_TOKENS, OVERLAP_TOKENS):
                chunks.append(
                    {
                        "text": piece,
                        "metadata": {
                            "source_type": "resume",
                            "section": sec,
                            "title": title,
                        },
                    }
                )

    return chunks


def process_resume(file_path_or_bytes: FileInput, filename: str) -> list[dict]:
    """extract_text -> chunk_resume."""
    return chunk_resume(extract_text(file_path_or_bytes, filename))


if __name__ == "__main__":
    raw = Path("data/resume_sample.txt").read_text(encoding="utf-8")
    result = chunk_resume(raw)
    assert 8 <= len(result) <= 16, f"got {len(result)} chunks"
    assert "skills" in {c["metadata"]["section"] for c in result}
    print("OK", len(result), "chunks")
