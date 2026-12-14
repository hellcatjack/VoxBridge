"""Presentation-only placement of stable subtitle units."""

from typing import Any, Iterable, Mapping, Optional


def format_reading_text(text: str, boundary_ends: Iterable[int]) -> str:
    """Insert visual breaks at boundaries supplied by the existing backend parser."""
    source = str(text or "").strip()
    parts = []
    start = 0
    for end in boundary_ends:
        if start < end <= len(source):
            part = source[start:end].strip()
            if part:
                parts.append(part)
            start = end
    remainder = source[start:].strip()
    if remainder:
        parts.append(remainder)
    return "\n".join(parts)


def reading_placement(
    *,
    sentence_id: str,
    previous: Optional[Mapping[str, Any]],
    sentence_end: bool,
    source_separator: str,
    translation_separator: str,
) -> dict:
    """A clause shares its predecessor's paragraph until a complete sentence ends."""
    previous = previous or {}
    paragraph_id = (
        str(previous.get("paragraph_id", ""))
        if previous and not previous.get("sentence_end", True)
        else str(sentence_id)
    )
    return {
        "paragraph_id": paragraph_id or str(sentence_id),
        "sentence_end": bool(sentence_end),
        "source_separator": source_separator,
        "translation_separator": translation_separator,
    }
