"""protocols.py - Static Protocol Interfaces for Scryer components.

Defines pluggable contracts for deterministic parsers, multimodal enrichers
(including AuraRouter), embeddings, normalizers, key providers, chunkers,
content-addressable storage, and the unified 3-tier index.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

from scryer.contracts import (
    EnrichmentResponse,
    Phase1Output,
    ScryerExtractionOptions,
    ScryerResult,
)


@runtime_checkable
class DeterministicParserProtocol(Protocol):
    """Protocol implemented by deterministic Phase 1 document and image parsers."""

    def can_parse(self, filename_or_mime: str) -> bool:
        """Return True if the parser can handle the provided filename extension or MIME type."""
        ...

    def parse(self, data: bytes, filename: str, options: Optional[ScryerExtractionOptions] = None) -> Phase1Output:
        """Parse raw file bytes deterministically into Phase1Output."""
        ...


@runtime_checkable
class RouterBridgeProtocol(Protocol):
    """Protocol for dispatching multimodal inference requests to AuraRouter (Python or IPC)."""

    def execute_multimodal(
        self,
        task: str,
        images: Sequence[Any],
        response_schema: Optional[Dict[str, Any]] = None,
        intent: Optional[str] = None,
        context: Optional[str] = None,
        execution_mode: Optional[str] = None,
        route_override: Optional[str] = None,
    ) -> Any:
        """Execute multimodal task with images and schema, returning output text, telemetry, and structured data."""
        ...

    def is_available(self) -> bool:
        """Return True if the router backend is reachable and configured."""
        ...


@runtime_checkable
class MultimodalEnricherProtocol(Protocol):
    """Provider-agnostic protocol for Phase 2 multimodal/LLM enrichment.

    Implemented by Scryer's built-in AuraRouterEnricher and can be implemented
    directly by host applications or test doubles without AuraRouter.
    """

    def is_available(self) -> bool:
        """Return True if the enricher backend is reachable and configured."""
        ...

    def enrich(
        self,
        task: str,
        images: Sequence[Any],
        response_schema: Optional[Dict[str, Any]] = None,
        context: Optional[str] = None,
        hints: Optional[Dict[str, Any]] = None,
    ) -> EnrichmentResponse:
        """Execute multimodal enrichment and return a normalized EnrichmentResponse."""
        ...


@runtime_checkable
class NormalizerProtocol(Protocol):
    """Protocol for pluggable deterministic post-extraction normalizers."""

    def normalize(
        self,
        data: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Normalize structured extraction fields deterministically."""
        ...


@runtime_checkable
class EmbeddingProviderProtocol(Protocol):
    """Protocol for pluggable text embedding providers used by Tier 2 vector indexing."""

    @property
    def dimension(self) -> int:
        """Output embedding vector dimensionality."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of document chunk texts."""
        ...

    def embed_query(self, text: str) -> List[float]:
        """Embed a single search query string."""
        ...


@runtime_checkable
class KeyProviderProtocol(Protocol):
    """Protocol for supplying a 256-bit master key for optional CAS encryption at rest."""

    def get_master_key(self) -> bytes:
        """Return a 32-byte AES-256 master key."""
        ...


@runtime_checkable
class ContentStoreProtocol(Protocol):
    """Protocol for sharded content-addressable storage (optionally encrypted at rest)."""

    def put_bytes(self, tier: str, data: bytes, *, digest: Optional[str] = None) -> str:
        """Store raw bytes under a tier and return its content hash/reference."""
        ...

    def get_bytes(self, tier: str, ref: str) -> bytes:
        """Retrieve raw bytes by tier and reference."""
        ...

    def exists(self, tier: str, ref: str) -> bool:
        """Return True if the object exists in storage."""
        ...

    def delete(self, tier: str, ref: str) -> bool:
        """Delete an object if present, returning True when deleted."""
        ...


@runtime_checkable
class TemplateEngineProtocol(Protocol):
    """Protocol for compiling programmatic or declarative templates into JSON Schemas and prompt hints."""

    def compile(self, template: Any) -> Tuple[Dict[str, Any], List[str]]:
        """Compile a template specification into (response_schema_dict, prompt_guidelines)."""
        ...


@runtime_checkable
class ExtractionCacheProtocol(Protocol):
    """Protocol for content-addressed caching of ScryerResult payloads."""

    def get(self, cache_key: str) -> Optional[ScryerResult]:
        """Retrieve a cached extraction result by composite key, or None on miss."""
        ...

    def put(self, cache_key: str, result: ScryerResult) -> None:
        """Persist an extraction result under a composite key."""
        ...


@runtime_checkable
class ChunkerProtocol(Protocol):
    """Protocol for splitting IndexableDocument content into token-budgeted DocumentChunks."""

    def chunk(self, doc: Any) -> List[Any]:
        """Split a document into ordered chunks."""
        ...


@runtime_checkable
class DocumentIndexProtocol(Protocol):
    """Protocol for Scryer's unified 3-tier document indexing and hybrid search facade."""

    def ingest_document(self, doc: Any) -> Any:
        """Index an IndexableDocument across lexical, vector, and catalog/entity tiers."""
        ...

    def delete_document(self, doc_id: str) -> None:
        """Remove a document and all derived chunks/entities from all index tiers."""
        ...

    def search(self, query: Any) -> List[Any]:
        """Execute lexical, vector, or hybrid RRF search."""
        ...


@runtime_checkable
class ScryerExtractorProtocol(Protocol):
    """Core public extractor interface."""

    def extract(
        self,
        source: Union[str, Path, bytes],
        options: Optional[ScryerExtractionOptions] = None,
        filename: Optional[str] = None,
    ) -> ScryerResult:
        """Extract lossless metadata, raw text, structured schema payload, and visual elements."""
        ...
