import re

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


def _split_oversized_segment(segment: str, max_chars: int) -> list[str]:
    words = segment.split()
    if not words:
        return []
    parts: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        if len(word) > max_chars:
            if current:
                parts.append(" ".join(current))
                current = []
                current_len = 0
            for start in range(0, len(word), max_chars):
                parts.append(word[start : start + max_chars])
            continue
        sep = 1 if current else 0
        if current_len + sep + len(word) > max_chars:
            parts.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += sep + len(word)
    if current:
        parts.append(" ".join(current))
    return parts


def _split_into_sentences(text: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for paragraph in re.split(r"\n{2,}", text.strip()):
        para = " ".join(line.strip() for line in paragraph.splitlines() if line.strip())
        if not para:
            continue
        for sentence in _SENTENCE_BOUNDARY_RE.split(para):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(_split_oversized_segment(sentence, max_chars))
    return units


def chunk_text(
    text: str,
    *,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[str]:
    """Split text into sentence-aligned chunks with bounded overlap."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be >= 0")

    units = _split_into_sentences(text, max_chars)
    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        sep = 1 if current_units else 0
        if current_units and current_len + sep + len(unit) > max_chars:
            chunks.append(" ".join(current_units))
            # Retain trailing units that fit within overlap_chars and leave room for the new unit
            overlap_units: list[str] = []
            overlap_len = 0
            for prev in reversed(current_units):
                added = len(prev) + (1 if overlap_units else 0)
                if overlap_len + added > overlap_chars:
                    break
                if overlap_len + added + 1 + len(unit) > max_chars:
                    break
                overlap_units.insert(0, prev)
                overlap_len += added
            current_units = overlap_units
            current_len = overlap_len
            sep = 1 if current_units else 0

        current_units.append(unit)
        current_len += sep + len(unit)

    if current_units:
        chunks.append(" ".join(current_units))
    return chunks
