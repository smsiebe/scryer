"""contracts.py - Domain-neutral DTOs for Scryer's unified 3-tier index and CAS."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class RelevanceTier(str, Enum):
    """Confidence bucket assigned to hybrid search hits."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class CASConfig(BaseModel):
    """Configuration for Scryer's 3-tier Content-Addressable Storage.

    - ``obfuscate_filenames=True`` and ``shard_depth=2`` are enabled by default
      so storage layouts are partition-ready (``<tier>/<aa>/<bb>/<digest>.dat``).
    - ``encrypt_at_rest=False`` by default; enable with a ``KeyProviderProtocol``
      for AES-256-GCM envelope encryption.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    root_dir: Path
    encrypt_at_rest: bool = False
    obfuscate_filenames: bool = True
    shard_depth: int = 2
    hmac_key: Optional[bytes] = None
    tiers: List[str] = Field(default_factory=lambda: ["texts", "blobs", "raw"])


class IndexConfig(BaseModel):
    """Configuration for ScryerIndex storage, chunking, embeddings, and RRF."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index_dir: Path
    namespace: str = "default"
    embedder_model_name: str = "nomic-ai/nomic-embed-text-v1.5"
    embedding_dim: int = 768
    max_chunk_tokens: int = 496
    chunk_overlap: int = 64
    rrf_k: float = 60.0
    enable_vector_index: bool = True
    encrypt_at_rest: bool = False
    obfuscate_filenames: bool = True
    shard_depth: int = 2
    models_cache_dir: Optional[Path] = None


class IndexableDocument(BaseModel):
    """Domain-neutral document envelope accepted by ScryerIndex."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    doc_id: str
    source_type: str = "document"
    source_uri: str = ""
    namespace: str = "default"
    title: Optional[str] = None
    raw_text: str = ""
    structured_data: Dict[str, Any] = Field(default_factory=dict)
    entities: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    annotations: List[str] = Field(default_factory=list)
    parent_id: Optional[str] = None
    thread_id: Optional[str] = None
    timestamp_utc: Optional[datetime] = None
    content_hash: str = ""
    byte_size: int = 0
    raw_bytes: Optional[bytes] = None
    text_cas_ref: Optional[str] = None
    raw_cas_ref: Optional[str] = None


class DocumentChunk(BaseModel):
    """Indexed token-budgeted text segment derived from an IndexableDocument."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    token_count: int = 0
    namespace: str = "default"
    source_type: str = "document"
    thread_id: Optional[str] = None
    timestamp_utc: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IngestReceipt(BaseModel):
    """Result metadata returned after ingesting a document into ScryerIndex."""

    doc_id: str
    namespace: str
    content_hash: str
    chunk_count: int
    entity_count: int
    text_cas_ref: Optional[str] = None
    raw_cas_ref: Optional[str] = None
    vector_indexed: bool = False
    ingested_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SearchQuery(BaseModel):
    """Structured query envelope across lexical, vector, and entity tiers."""

    query_text: str
    top_k: int = 10
    namespace: Optional[str] = None
    source_types: Optional[List[str]] = None
    filters: Dict[str, Any] = Field(default_factory=dict)
    entity_filters: Dict[str, str] = Field(default_factory=dict)
    mode: Literal["hybrid", "lexical", "vector"] = "hybrid"


class SearchResult(BaseModel):
    """Ranked search hit returned from ScryerIndex."""

    chunk_id: str
    doc_id: str
    score: float
    relevance_tier: RelevanceTier = RelevanceTier.MEDIUM
    snippet: str = ""
    content: str = ""
    source_type: str = "document"
    namespace: str = "default"
    title: Optional[str] = None
    source_uri: Optional[str] = None
    timestamp_utc: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    matched_entities: List[str] = Field(default_factory=list)
    lexical_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    vector_similarity: Optional[float] = None
