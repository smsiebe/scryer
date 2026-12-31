"""scryer.index - Unified 3-Tier Indexing, Hybrid RRF Search & Optional Encrypted CAS."""

from scryer.index.cas import (
    DPAPIKeyProvider,
    EnvKeyProvider,
    PassphraseKeyProvider,
    ShardedCAS,
)
from scryer.index.catalog import MetadataCatalog, flatten_entity_pairs
from scryer.index.chunker import TokenChunker, format_structured_context_text
from scryer.index.contracts import (
    CASConfig,
    DocumentChunk,
    IndexConfig,
    IndexableDocument,
    IngestReceipt,
    RelevanceTier,
    SearchQuery,
    SearchResult,
)
from scryer.index.embeddings import FastEmbedProvider, matryoshka_reduce
from scryer.index.engine import ScryerIndex
from scryer.index.folder_index import FolderLock, FolderLockTimeoutError, HeadOfFolderIndex
from scryer.index.lexical import (
    LexicalFTSIndex,
    derive_fts_rowid,
    escape_fts5_query,
    extract_trigram_query,
    is_identifier_like,
)
from scryer.index.vector import LanceVectorIndex, get_lancedb_pyarrow_schema

__all__ = [
    "CASConfig",
    "DPAPIKeyProvider",
    "DocumentChunk",
    "EnvKeyProvider",
    "FastEmbedProvider",
    "FolderLock",
    "FolderLockTimeoutError",
    "HeadOfFolderIndex",
    "IndexConfig",
    "IndexableDocument",
    "IngestReceipt",
    "LanceVectorIndex",
    "LexicalFTSIndex",
    "MetadataCatalog",
    "PassphraseKeyProvider",
    "RelevanceTier",
    "ScryerIndex",
    "SearchQuery",
    "SearchResult",
    "ShardedCAS",
    "TokenChunker",
    "derive_fts_rowid",
    "escape_fts5_query",
    "extract_trigram_query",
    "flatten_entity_pairs",
    "format_structured_context_text",
    "get_lancedb_pyarrow_schema",
    "is_identifier_like",
    "matryoshka_reduce",
]
