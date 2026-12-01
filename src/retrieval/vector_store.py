import json
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence, TypedDict

import faiss
import numpy as np

from ..chunking.metadata import STRUCTURE_FIELDS
from .bm25 import BM25Index


class SearchImageRef(TypedDict, total=False):
    """Image reference attached to a retrieved chunk."""

    document_id: str
    page_number: int
    image_index: int
    image_path: str | None
    ocr_text: str | None
    caption: str | None


class SearchResult(TypedDict, total=False):
    """A chunk returned from vector search with its similarity score."""

    chunk_id: str
    text: str
    source: str
    page: int
    page_chunk_index: int
    document_chunk_index: int
    chunk_index: int
    similarity_score: float
    position: int
    keyword_rank: int
    hybrid_score: float
    metadata_score: float
    rerank_score: float
    document_id: str
    word_count: int
    token_count: int
    char_count: int
    start_word: int
    end_word: int
    section_title: str
    chunking_strategy: str
    parent_id: str
    parent_text: str
    image_refs: list[SearchImageRef]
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


class VectorStore:
    """Store normalized embeddings in FAISS and chunk metadata in JSON."""

    SUPPORTED_INDEX_TYPES = {"flat", "hnsw", "ivf"}

    def __init__(
        self,
        storage_dir: str | Path,
        index_type: str = "flat",
        hnsw_m: int = 32,
        ivf_nlist: int = 64,
        ivf_nprobe: int = 8,
        pipeline_config: Mapping[str, Any] | None = None,
        keyword_context_header: bool = False,
    ):
        """Create a vector store rooted at a local directory.

        Args:
            pipeline_config: Settings used to produce the vectors, such as the
                embedding model and chunking parameters. They are saved next to
                the index so a later run can detect a stale index.
            keyword_context_header: Also index each chunk's ``context_header``
                (heading path, box, figure) for BM25 keyword search.
        """
        self.storage_dir = Path(storage_dir)
        self.pipeline_config = dict(pipeline_config) if pipeline_config else {}
        self.keyword_context_header = keyword_context_header
        self.index_path = self.storage_dir / "index.faiss"
        self.metadata_path = self.storage_dir / "metadata.json"
        self.config_path = self.storage_dir / "index_config.json"
        self.index_type = self._normalize_index_type(index_type)
        self.hnsw_m = hnsw_m
        self.ivf_nlist = ivf_nlist
        self.ivf_nprobe = ivf_nprobe
        self._validate_index_args()
        self.index: faiss.Index | None = None
        self.metadata: list[dict[str, Any]] = []
        self._keyword_index: BM25Index | None = None

    def build(self, embeddings: np.ndarray, chunks: Sequence[Mapping[str, Any]]) -> None:
        """Build a FAISS index from embeddings and keep chunk metadata.

        Args:
            embeddings: Normalized vectors with shape
                ``(number_of_chunks, embedding_dimension)``.
            chunks: Chunk metadata in the same order as the embeddings.

        Raises:
            ValueError: If embeddings are empty, not 2D, or the number of
                embeddings does not match the number of chunks.
        """
        vectors = np.asarray(embeddings, dtype="float32")
        if vectors.ndim != 2:
            raise ValueError("embeddings must be a 2D numpy array")
        if vectors.shape[0] == 0:
            raise ValueError("embeddings must contain at least one vector")
        if vectors.shape[0] != len(chunks):
            raise ValueError("embeddings and chunks must have the same length")

        self.index = self._build_index(vectors)
        self._keyword_index = None
        self.metadata = [
            {
                "chunk_id": str(chunk.get("chunk_id", "")),
                "text": str(chunk["text"]),
                "source": str(chunk["source"]),
                "page": int(chunk["page"]),
                "chunk_index": int(chunk["chunk_index"]),
                "page_chunk_index": int(chunk.get("page_chunk_index", chunk["chunk_index"])),
                "document_chunk_index": int(
                    chunk.get("document_chunk_index", chunk["chunk_index"])
                ),
                "document_id": str(chunk.get("document_id", "")),
                "word_count": int(chunk.get("word_count", 0)),
                "token_count": int(chunk.get("token_count", 0)),
                "char_count": int(chunk.get("char_count", 0)),
                "start_word": int(chunk.get("start_word", 0)),
                "end_word": int(chunk.get("end_word", 0)),
                "section_title": str(chunk.get("section_title", "")),
                "chunking_strategy": str(chunk.get("chunking_strategy", "")),
                "parent_id": str(chunk.get("parent_id", "")),
                "parent_text": str(chunk.get("parent_text", "")),
                "image_refs": self._coerce_image_refs(chunk.get("image_refs", [])),
                **{key: chunk[key] for key in STRUCTURE_FIELDS if key in chunk},
            }
            for chunk in chunks
        ]

    def save(self) -> None:
        """Save the FAISS index and metadata JSON to disk."""
        if self.index is None:
            raise RuntimeError("Build the index before saving it")

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.config_path.write_text(
            json.dumps(self._index_config(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self) -> None:
        """Load the FAISS index and metadata JSON from disk."""
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError("Vector index not found. Run with --rebuild first.")

        self.index = faiss.read_index(str(self.index_path))
        self._warn_on_config_mismatch()
        self._apply_search_parameters(self.index)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self._keyword_index = None
        if self.index.ntotal != len(self.metadata):
            raise ValueError("FAISS index and metadata do not have the same length")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Search the most similar chunks for a normalized query vector.

        ``IndexFlatIP`` returns inner product scores. Because document vectors
        and query vectors are normalized by the embedding service, inner product
        is equivalent to cosine similarity.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        query_vector = self._query_vector(query_embedding)
        scores, positions = self.index.search(query_vector, top_k)
        return [
            self._result(int(position), float(score))
            for score, position in zip(scores[0], positions[0])
            if position >= 0
        ]

    def search_positions(
        self, query_embedding: np.ndarray, positions: Sequence[int], top_k: int = 5
    ) -> list[SearchResult]:
        """Rank only the chunks at ``positions`` by exact similarity to the query.

        Approximate indexes (IVF, HNSW) visit part of the index per search, so a
        search over the whole index can miss chunks a metadata filter needs.
        Scoring the stored vectors of the filtered chunks directly cannot.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not positions:
            return []

        query_vector = self._query_vector(query_embedding)
        vectors = np.vstack([self.index.reconstruct(int(position)) for position in positions])
        scores = vectors @ query_vector[0]
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [self._result(int(positions[i]), float(scores[i])) for i in order]

    def _query_vector(self, query_embedding: np.ndarray) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("Load or build the vector index first")

        query_vector = np.asarray(query_embedding, dtype="float32")
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError("query_embedding must have shape (dimension,) or (1, dimension)")
        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                f"query_embedding dimension {query_vector.shape[1]} does not match "
                f"FAISS index dimension {self.index.d}"
            )
        return query_vector

    def _result(self, position: int, score: float) -> SearchResult:
        metadata = self.metadata[position]
        return {
            "chunk_id": str(metadata.get("chunk_id", "")),
            "text": str(metadata["text"]),
            "source": str(metadata["source"]),
            "page": int(metadata["page"]),
            "chunk_index": int(metadata["chunk_index"]),
            "page_chunk_index": int(metadata.get("page_chunk_index", metadata["chunk_index"])),
            "document_chunk_index": int(
                metadata.get("document_chunk_index", metadata["chunk_index"])
            ),
            "similarity_score": score,
            "position": position,
            "document_id": str(metadata.get("document_id", "")),
            "word_count": int(metadata.get("word_count", 0)),
            "token_count": int(metadata.get("token_count", 0)),
            "char_count": int(metadata.get("char_count", 0)),
            "start_word": int(metadata.get("start_word", 0)),
            "end_word": int(metadata.get("end_word", 0)),
            "section_title": str(metadata.get("section_title", "")),
            "chunking_strategy": str(metadata.get("chunking_strategy", "")),
            "parent_id": str(metadata.get("parent_id", "")),
            "parent_text": str(metadata.get("parent_text", "")),
            "image_refs": self._coerce_image_refs(metadata.get("image_refs", [])),
            **{key: metadata[key] for key in STRUCTURE_FIELDS if key in metadata},
        }

    def keyword_ranks(self, query: str) -> np.ndarray:
        """Return the 1-based BM25 rank of every stored chunk for ``query``.

        The keyword index is built from the chunk texts on first use.
        """
        if self._keyword_index is None or len(self._keyword_index) != len(self.metadata):
            self._keyword_index = BM25Index([self._keyword_text(item) for item in self.metadata])
        return self._keyword_index.ranks(query)

    def keyword_candidates(self, query: str, top_k: int) -> list[int]:
        """Return the positions of the ``top_k`` best BM25 chunks that share a term with ``query``."""
        self.keyword_ranks(query)  # builds the keyword index when needed
        scores = self._keyword_index.scores(query)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [int(position) for position in order if scores[position] > 0]

    def _keyword_text(self, item: Mapping[str, Any]) -> str:
        header = str(item.get("context_header", "")) if self.keyword_context_header else ""
        return f"{header}\n{item['text']}" if header else str(item["text"])

    @staticmethod
    def _coerce_image_refs(value: Any) -> list[SearchImageRef]:
        if not isinstance(value, list):
            return []

        image_refs: list[SearchImageRef] = []
        for image in value:
            if not isinstance(image, Mapping):
                continue
            image_refs.append(
                {
                    "document_id": str(image.get("document_id", "")),
                    "page_number": VectorStore._int_value(image.get("page_number", 0)),
                    "image_index": VectorStore._int_value(image.get("image_index", 0)),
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

    @staticmethod
    def _int_value(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _normalize_index_type(self, index_type: str) -> str:
        normalized = index_type.strip().lower()
        if normalized not in self.SUPPORTED_INDEX_TYPES:
            supported = ", ".join(sorted(self.SUPPORTED_INDEX_TYPES))
            raise ValueError(f"Unsupported vector index type: {index_type}. Use one of: {supported}")
        return normalized

    def _validate_index_args(self) -> None:
        if self.hnsw_m <= 0:
            raise ValueError("hnsw_m must be greater than 0")
        if self.ivf_nlist <= 0:
            raise ValueError("ivf_nlist must be greater than 0")
        if self.ivf_nprobe <= 0:
            raise ValueError("ivf_nprobe must be greater than 0")

    def _build_index(self, vectors: np.ndarray) -> faiss.Index:
        dimension = vectors.shape[1]

        if self.index_type == "flat":
            index = faiss.IndexFlatIP(dimension)
            index.add(vectors)
            return index

        if self.index_type == "hnsw":
            try:
                index = faiss.IndexHNSWFlat(dimension, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            except TypeError:
                index = faiss.IndexHNSWFlat(dimension, self.hnsw_m)
                index.metric_type = faiss.METRIC_INNER_PRODUCT
            index.add(vectors)
            return index

        nlist = max(1, min(self.ivf_nlist, vectors.shape[0]))
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.nprobe = max(1, min(self.ivf_nprobe, nlist))
        index.add(vectors)
        # IVF needs a direct map to reconstruct stored vectors (search_positions).
        index.make_direct_map()
        return index

    def _apply_search_parameters(self, index: faiss.Index) -> None:
        if hasattr(index, "nprobe"):
            index.nprobe = max(1, min(self.ivf_nprobe, getattr(index, "nlist", self.ivf_nprobe)))
        if hasattr(index, "make_direct_map"):
            index.make_direct_map()

    def exists(self) -> bool:
        """Return True when both the FAISS index and metadata are on disk."""
        return self.index_path.exists() and self.metadata_path.exists()

    def config_mismatches(self) -> dict[str, tuple[Any, Any]]:
        """Compare the saved build settings with the current ones.

        Returns a mapping ``setting -> (saved, current)`` for every setting that
        differs. An index saved without a config file, or by an older version
        that did not record pipeline settings, reports those settings as
        missing so the caller can rebuild it.
        """
        saved_config: dict[str, Any] = {}
        if self.config_path.exists():
            try:
                saved_config = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                saved_config = {}

        current_config = self._flat_config(self._index_config())
        saved_flat = self._flat_config(saved_config)
        return {
            key: (saved_flat.get(key), current_value)
            for key, current_value in current_config.items()
            if saved_flat.get(key) != current_value
        }

    @staticmethod
    def _flat_config(config: Mapping[str, Any]) -> dict[str, Any]:
        flat = {key: value for key, value in config.items() if key != "pipeline"}
        pipeline = config.get("pipeline", {})
        if isinstance(pipeline, Mapping):
            flat.update({f"pipeline.{key}": value for key, value in pipeline.items()})
        return flat

    def _warn_on_config_mismatch(self) -> None:
        if not self.config_path.exists():
            return

        mismatches = self.config_mismatches()
        if mismatches:
            details = ", ".join(
                f"{key}: saved={saved!r}, current={current!r}"
                for key, (saved, current) in mismatches.items()
            )
            warnings.warn(
                f"Loaded FAISS index was built with different settings ({details}). "
                "Run with --rebuild if this was not intentional.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _index_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {
            "index_type": self.index_type,
            "hnsw_m": self.hnsw_m,
            "ivf_nlist": self.ivf_nlist,
            "ivf_nprobe": self.ivf_nprobe,
        }
        if self.pipeline_config:
            config["pipeline"] = self.pipeline_config
        return config
