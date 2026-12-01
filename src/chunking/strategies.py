import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal, Mapping, TypedDict

from .metadata import structure_fields


ChunkingStrategy = Literal[
    "fixed_word",
    "sentence",
    "paragraph",
    "recursive",
    "semantic",
    "parent_child",
    "sliding_window",
]
# Structured-model elements kept whole when they fit in two chunks.
WHOLE_ELEMENT_TYPES = {"figure", "table"}
SUPPORTED_CHUNKING_STRATEGIES = {
    "fixed_word",
    "sentence",
    "paragraph",
    "recursive",
    "semantic",
    "parent_child",
    "sliding_window",
}


class ChunkImageRef(TypedDict, total=False):
    """Small image reference carried by a text chunk."""

    document_id: str
    page_number: int
    image_index: int
    image_path: str | None
    ocr_text: str | None
    caption: str | None


class TextChunk(TypedDict, total=False):
    """Text chunk with traceable source and chunking metadata."""

    chunk_id: str
    text: str
    page: int
    source: str
    page_chunk_index: int
    document_chunk_index: int
    chunk_index: int
    document_id: str
    start_word: int
    end_word: int
    word_count: int
    token_count: int
    char_count: int
    section_title: str
    chunking_strategy: str
    parent_id: str
    parent_text: str
    image_refs: list[ChunkImageRef]
    # Structured document model only (see chunking/metadata.py).
    element_type: str
    heading_path: list[str]
    box_id: str
    box_title: str
    figure_no: str
    table_no: str
    data_source: str
    figure_refs: list[str]
    time_periods: list[str]
    value_types: list[str]
    context_header: str


@dataclass(frozen=True)
class _ChunkPiece:
    """Chunk text produced by a strategy, plus its parent when there is one."""

    text: str
    parent_text: str = ""
    parent_index: int | None = None


def split_documents(
    documents: list[Mapping[str, Any]],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    chunking_strategy: str = "recursive",
    min_chunk_size: int = 50,
) -> list[TextChunk]:
    """Split normalized page-level documents into chunks.

    Each input item is expected to represent one normalized page record, such
    as ``DocumentPage.to_chunk_input()``. Chunks are created inside each page
    only, so text from different pages is never mixed together.
    """
    _validate_chunking_args(chunk_size, chunk_overlap, min_chunk_size)
    strategy = _normalize_strategy(chunking_strategy)

    chunks: list[TextChunk] = []
    document_chunk_indexes: dict[str, int] = {}
    for page_document in documents:
        document_key = _document_counter_key(page_document)
        page_chunk_index = 0
        for unit in _chunk_units(page_document):
            text = str(unit["text"]).strip()
            if not text:
                continue

            segment = unit.get("segment")
            if (
                segment is not None
                and segment.get("element_type") in WHOLE_ELEMENT_TYPES
                and len(text.split()) <= chunk_size * 2
            ):
                # A figure or table is one unit of meaning: caption, values and source stay together.
                pieces = [_ChunkPiece(text=text)]
            else:
                pieces = _split_pieces(text, strategy, chunk_size, chunk_overlap, min_chunk_size)

            unit_words = text.split()
            search_start_word = 0
            for piece in pieces:
                child_text = piece.text
                chunk_words = child_text.split()
                document_chunk_index = document_chunk_indexes.get(document_key, 0)
                start_word = _find_word_offset(unit_words, chunk_words, search_start_word)
                end_word = start_word + len(chunk_words)
                search_start_word = max(start_word + 1, end_word - chunk_overlap)
                chunk = _build_chunk(
                    document=unit,
                    text=child_text,
                    page_chunk_index=page_chunk_index,
                    document_chunk_index=document_chunk_index,
                    chunking_strategy=strategy,
                    start_word=start_word,
                    end_word=end_word,
                    parent_text=piece.parent_text,
                    parent_index=piece.parent_index,
                )
                if segment is not None:
                    chunk.update(structure_fields(segment, child_text))
                chunks.append(chunk)
                document_chunk_indexes[document_key] = document_chunk_index + 1
                page_chunk_index += 1

    return chunks


def _chunk_units(page_document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the page itself, or one unit per segment in the structured model.

    Segment units keep the page fields (page, source, document id) and only
    the images of that segment, so a chunk links to its own chart.
    """
    segments = page_document.get("segments")
    if segments is None:
        return [page_document]

    images = page_document.get("images", [])
    metadata = page_document.get("metadata", {})
    units: list[Mapping[str, Any]] = []
    for segment in segments:
        image_indexes = set(segment.get("image_indexes", []))
        heading_path = [heading for heading in segment.get("heading_path", []) if heading]
        units.append(
            {
                **page_document,
                "text": segment.get("text", ""),
                "segment": segment,
                "images": [
                    image
                    for image in images
                    if isinstance(image, Mapping) and image.get("image_index") in image_indexes
                ],
                "metadata": {
                    **(metadata if isinstance(metadata, Mapping) else {}),
                    # The section (second level) matches what the page model called section_title.
                    "section_title": heading_path[1] if len(heading_path) > 1 else "".join(heading_path[:1]),
                },
            }
        )
    return units


def _split_pieces(
    text: str,
    strategy: ChunkingStrategy,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
) -> list[_ChunkPiece]:
    if strategy == "parent_child":
        return _split_parent_child(text=text, child_size=chunk_size, child_overlap=chunk_overlap)
    if strategy in {"fixed_word", "sliding_window"}:
        text_chunks = _split_words(text.split(), chunk_size, chunk_overlap)
    else:
        units = _split_text_by_strategy(text, strategy, chunk_size)
        if strategy == "semantic":
            text_chunks = _split_semantic_units(
                units=units,
                chunk_size=chunk_size,
                min_chunk_size=min_chunk_size,
            )
        else:
            text_chunks = _pack_units(units, chunk_size, chunk_overlap, min_chunk_size)
    return [_ChunkPiece(text=chunk_text) for chunk_text in text_chunks]


def _validate_chunking_args(
    chunk_size: int, chunk_overlap: int, min_chunk_size: int
) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if min_chunk_size <= 0:
        raise ValueError("min_chunk_size must be greater than 0")
    if min_chunk_size > chunk_size:
        raise ValueError("min_chunk_size must be smaller than or equal to chunk_size")


def _normalize_strategy(chunking_strategy: str) -> ChunkingStrategy:
    strategy = chunking_strategy.strip().lower()
    if strategy not in SUPPORTED_CHUNKING_STRATEGIES:
        supported = ", ".join(sorted(SUPPORTED_CHUNKING_STRATEGIES))
        raise ValueError(f"Unsupported chunking strategy: {strategy}. Use one of: {supported}")
    return strategy  # type: ignore[return-value]


def _split_text_by_strategy(
    text: str, strategy: ChunkingStrategy, chunk_size: int
) -> list[str]:
    if strategy == "paragraph":
        return _split_paragraphs(text)
    if strategy == "sentence":
        return _split_sentences(text)
    if strategy == "semantic":
        return _split_sentences(text)
    if strategy == "recursive":
        return _split_recursive_units(text, chunk_size)
    return text.split()


def _split_words(
    words: list[str], chunk_size: int, chunk_overlap: int
) -> list[str]:
    chunks: list[str] = []
    step = chunk_size - chunk_overlap

    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break

    return chunks


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n+", text)
        if paragraph.strip()
    ]
    if len(paragraphs) > 1:
        return paragraphs
    return _split_sentences(text)


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized)
        if sentence.strip()
    ]
    return sentences or [normalized]


def _split_recursive_units(text: str, chunk_size: int) -> list[str]:
    units: list[str] = []
    for paragraph in _split_paragraphs(text):
        paragraph_words = paragraph.split()
        if len(paragraph_words) <= chunk_size:
            units.append(paragraph)
            continue
        units.extend(_split_sentences(paragraph))
    return units


def _pack_units(
    units: list[str],
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
) -> list[str]:
    chunks: list[str] = []
    current_units: list[str] = []
    current_word_count = 0

    for unit in units:
        unit_words = unit.split()
        if not unit_words:
            continue

        if len(unit_words) > chunk_size:
            if current_units:
                chunks.append(_join_units(current_units))
                current_units = []
                current_word_count = 0
            chunks.extend(_split_words(unit_words, chunk_size, chunk_overlap))
            continue

        would_exceed = current_word_count + len(unit_words) > chunk_size
        has_enough_context = current_word_count >= min_chunk_size
        if current_units and would_exceed and has_enough_context:
            chunks.append(_join_units(current_units))
            current_units = _overlap_tail(current_units, chunk_overlap)
            current_word_count = len(_join_units(current_units).split())

        current_units.append(unit)
        current_word_count += len(unit_words)

    if current_units:
        chunks.append(_join_units(current_units))

    return [chunk for chunk in chunks if chunk]


def _join_units(units: list[str]) -> str:
    """Join packed units on separate lines so titles and paragraphs stay apart."""
    return "\n".join(units).strip()


def _split_semantic_units(
    units: list[str],
    chunk_size: int,
    min_chunk_size: int,
    break_threshold: float = 0.12,
) -> list[str]:
    chunks: list[str] = []
    current_units: list[str] = []
    current_word_count = 0

    for unit in units:
        unit_words = unit.split()
        if not unit_words:
            continue

        if len(unit_words) > chunk_size:
            if current_units:
                chunks.append(" ".join(current_units).strip())
                current_units = []
                current_word_count = 0
            chunks.extend(_split_words(unit_words, chunk_size, 0))
            continue

        similarity = (
            _lexical_similarity(" ".join(current_units), unit)
            if current_units
            else 1.0
        )
        would_exceed = current_word_count + len(unit_words) > chunk_size
        semantic_break = similarity < break_threshold and current_word_count >= min_chunk_size

        if current_units and (would_exceed or semantic_break):
            chunks.append(" ".join(current_units).strip())
            current_units = []
            current_word_count = 0

        current_units.append(unit)
        current_word_count += len(unit_words)

    if current_units:
        chunks.append(" ".join(current_units).strip())

    return [chunk for chunk in chunks if chunk]


def _split_parent_child(
    text: str,
    child_size: int,
    child_overlap: int,
    parent_size_multiplier: int = 2,
) -> list[_ChunkPiece]:
    parent_size = child_size * parent_size_multiplier
    parent_chunks = _split_words(text.split(), parent_size, child_overlap)
    pieces: list[_ChunkPiece] = []

    for parent_index, parent_text in enumerate(parent_chunks):
        child_chunks = _split_words(parent_text.split(), child_size, child_overlap)
        for child_text in child_chunks:
            pieces.append(
                _ChunkPiece(
                    text=child_text,
                    parent_text=parent_text,
                    parent_index=parent_index,
                )
            )

    return pieces


def _lexical_similarity(left: str, right: str) -> float:
    left_terms = _content_terms(left)
    right_terms = _content_terms(right)
    if not left_terms or not right_terms:
        return 0.0

    overlap = len(left_terms & right_terms)
    union = len(left_terms | right_terms)
    return overlap / union if union else 0.0


def _content_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"\w+", text.lower())
        if len(term) > 2
    }


def _overlap_tail(units: list[str], chunk_overlap: int) -> list[str]:
    if chunk_overlap <= 0:
        return []

    tail: list[str] = []
    word_count = 0
    for unit in reversed(units):
        unit_word_count = len(unit.split())
        if word_count + unit_word_count > chunk_overlap and tail:
            break
        tail.insert(0, unit)
        word_count += unit_word_count
        if word_count >= chunk_overlap:
            break
    return tail


def _build_chunk(
    document: Mapping[str, Any],
    text: str,
    page_chunk_index: int,
    document_chunk_index: int,
    chunking_strategy: ChunkingStrategy,
    start_word: int,
    end_word: int,
    parent_text: str = "",
    parent_index: int | None = None,
) -> TextChunk:
    words = text.split()
    document_id = str(document.get("document_id", ""))
    source = str(document["source"])
    page = int(document["page"])
    chunk_id = _build_chunk_id(document_id, source, page, page_chunk_index, text)
    parent_id = _build_parent_id(document_id, source, page, parent_index, parent_text)
    image_refs = _build_image_refs(document)
    section_title = _extract_section_title(document, text)

    return {
        "chunk_id": chunk_id,
        "text": text,
        "page": page,
        "source": source,
        "page_chunk_index": page_chunk_index,
        "document_chunk_index": document_chunk_index,
        "chunk_index": page_chunk_index,
        "document_id": document_id,
        "start_word": start_word,
        "end_word": end_word,
        "word_count": len(words),
        # Word count until RagService.rebuild_index replaces it with embedding-model tokens.
        "token_count": len(words),
        "char_count": len(text),
        "section_title": section_title,
        "chunking_strategy": chunking_strategy,
        "parent_id": parent_id,
        "parent_text": parent_text,
        "image_refs": image_refs,
    }


def _document_counter_key(document: Mapping[str, Any]) -> str:
    document_id = str(document.get("document_id", "")).strip()
    if document_id:
        return f"document_id:{document_id}"
    return f"source:{document.get('source', '')}"


def _build_image_refs(document: Mapping[str, Any]) -> list[ChunkImageRef]:
    image_refs: list[ChunkImageRef] = []
    raw_images = document.get("images", [])
    if not isinstance(raw_images, list):
        return image_refs

    for image in raw_images:
        if not isinstance(image, Mapping):
            continue
        image_refs.append(
            {
                "document_id": str(image.get("document_id", "")),
                "page_number": _int_value(image.get("page_number", 0)),
                "image_index": _int_value(image.get("image_index", 0)),
                "image_path": (
                    str(image["image_path"])
                    if image.get("image_path") is not None
                    else None
                ),
                "ocr_text": (
                    str(image["ocr_text"])
                    if image.get("ocr_text") is not None
                    else None
                ),
                "caption": (
                    str(image["caption"])
                    if image.get("caption") is not None
                    else None
                ),
            }
        )

    return image_refs


def _extract_section_title(document: Mapping[str, Any], text: str) -> str:
    metadata = document.get("metadata", {})
    if isinstance(metadata, Mapping):
        section_title = str(metadata.get("section_title", "")).strip()
        if section_title:
            return section_title
    return _guess_section_title(text)


def _int_value(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _find_word_offset(
    page_words: list[str], chunk_words: list[str], start_at: int
) -> int:
    if not chunk_words:
        return start_at

    max_start = len(page_words) - len(chunk_words)
    for index in range(max(start_at, 0), max_start + 1):
        if page_words[index : index + len(chunk_words)] == chunk_words:
            return index

    for index in range(0, max_start + 1):
        if page_words[index : index + len(chunk_words)] == chunk_words:
            return index

    return max(start_at, 0)


def _build_chunk_id(
    document_id: str, source: str, page: int, chunk_index: int, text: str
) -> str:
    raw_id = f"{document_id}|{source}|{page}|{chunk_index}|{text[:120]}"
    return sha256(raw_id.encode("utf-8")).hexdigest()[:16]


def _build_parent_id(
    document_id: str,
    source: str,
    page: int,
    parent_index: int | None,
    parent_text: str,
) -> str:
    """Build an ID shared by every child chunk of the same parent."""
    if not parent_text or parent_index is None:
        return ""
    raw_id = f"{document_id}|{source}|{page}|parent|{parent_index}|{parent_text[:120]}"
    return sha256(raw_id.encode("utf-8")).hexdigest()[:16]


def _guess_section_title(text: str) -> str:
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        if len(candidate.split()) <= 12 and len(candidate) <= 120:
            return candidate
        break
    return ""
