"""engine.py - ScryerIndex: Unified Extraction + Sharded CAS + 3-Tier Indexing & Hybrid RRF Search."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Union

from scryer.contracts import ScryerExtractionOptions, ScryerResult
from scryer.extractor import ScryerExtractor
from scryer.index.cas import ShardedCAS
from scryer.index.catalog import MetadataCatalog
from scryer.index.chunker import TokenChunker
from scryer.index.contracts import (
    CASConfig,
    IndexConfig,
    IndexableDocument,
    IngestReceipt,
    RelevanceTier,
    SearchQuery,
    SearchResult,
)
from scryer.index.embeddings import FastEmbedProvider
from scryer.index.lexical import LexicalFTSIndex, is_identifier_like
from scryer.index.vector import LanceVectorIndex
from scryer.protocols import (
    ChunkerProtocol,
    ContentStoreProtocol,
    DocumentIndexProtocol,
    EmbeddingProviderProtocol,
    KeyProviderProtocol,
)

logger = logging.getLogger("Scryer.Index")


def _parse_iso_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except Exception:
        return None


def _relevance_tier(score: float, exact_match: bool) -> RelevanceTier:
    if exact_match or score >= 0.72:
        return RelevanceTier.HIGH
    if score >= 0.42:
        return RelevanceTier.MEDIUM
    return RelevanceTier.LOW


class ScryerIndex(DocumentIndexProtocol):
    """Unified facade combining Scryer extraction, sharded CAS, and 3-tier hybrid indexing.

    Tiers:
    1. Lexical: Dual SQLite FTS5 (Porter stemming + trigram exact substring) with Inner RRF.
    2. Vector: LanceDB semantic index with cosine similarity & pluggable EmbeddingProviderProtocol.
    3. Catalog/Entities: SQLite documents, flattened entities, blob refcounts, and outbox journal.
    """

    def __init__(
        self,
        config: IndexConfig,
        *,
        extractor: Optional[ScryerExtractor] = None,
        chunker: Optional[ChunkerProtocol] = None,
        embedder: Optional[EmbeddingProviderProtocol] = None,
        cas: Optional[ContentStoreProtocol] = None,
        key_provider: Optional[KeyProviderProtocol] = None,
        vector_index: Optional[LanceVectorIndex] = None,
    ) -> None:
        self.config = config
        self.index_dir = Path(config.index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.extractor = extractor or ScryerExtractor()
        self.chunker = chunker or TokenChunker(
            max_chunk_tokens=config.max_chunk_tokens,
            chunk_overlap=config.chunk_overlap,
        )
        self.embedder: Optional[EmbeddingProviderProtocol] = embedder
        if self.embedder is None and config.enable_vector_index:
            self.embedder = FastEmbedProvider(
                model_name=config.embedder_model_name,
                target_dim=config.embedding_dim,
                cache_dir=config.models_cache_dir,
            )

        self.cas: ContentStoreProtocol = cas or ShardedCAS(
            CASConfig(
                root_dir=self.index_dir / "cas",
                encrypt_at_rest=config.encrypt_at_rest,
                obfuscate_filenames=config.obfuscate_filenames,
                shard_depth=config.shard_depth,
            ),
            key_provider=key_provider,
        )
        self.lexical = LexicalFTSIndex(self.index_dir / "lexical_fts.db")
        self.catalog = MetadataCatalog(self.index_dir / "catalog.db")
        if vector_index is not None:
            self.vector: Optional[LanceVectorIndex] = vector_index
        elif config.enable_vector_index:
            self.vector = LanceVectorIndex(self.index_dir / "lancedb", dim=config.embedding_dim)
        else:
            self.vector = None

    def _result_to_document(
        self,
        result: ScryerResult,
        *,
        namespace: Optional[str] = None,
        source_type: str = "document",
        metadata: Optional[Dict[str, Any]] = None,
        raw_bytes: Optional[bytes] = None,
    ) -> IndexableDocument:
        merged_meta = result.metadata.model_dump(mode="json")
        if metadata:
            merged_meta.update(metadata)
        return IndexableDocument(
            doc_id=result.doc_id,
            source_type=source_type,
            source_uri=result.source_path or result.doc_id,
            namespace=namespace or self.config.namespace,
            title=result.metadata.title or Path(result.doc_id).name,
            raw_text=result.raw_text,
            structured_data=result.structured_data,
            entities=result.structured_data,
            metadata=merged_meta,
            annotations=list(result.unstructured_annotations),
            content_hash=result.sha256,
            byte_size=len(raw_bytes) if raw_bytes is not None else result.metadata.file_size,
            raw_bytes=raw_bytes,
        )

    def ingest_file(
        self,
        path: Union[str, Path],
        *,
        doc_id: Optional[str] = None,
        namespace: Optional[str] = None,
        source_type: str = "document",
        metadata: Optional[Dict[str, Any]] = None,
        extraction_options: Optional[ScryerExtractionOptions] = None,
        store_raw_bytes: bool = False,
    ) -> IngestReceipt:
        """Extract a file with Scryer and ingest it across CAS and all 3 index tiers."""
        file_path = Path(path)
        raw_bytes = file_path.read_bytes()
        effective_doc_id = doc_id or str(file_path.resolve())
        result = self.extractor.extract(
            raw_bytes,
            options=extraction_options,
            filename=file_path.name,
            doc_id=effective_doc_id,
        )
        doc = self._result_to_document(
            result,
            namespace=namespace,
            source_type=source_type,
            metadata=metadata,
            raw_bytes=raw_bytes if store_raw_bytes else None,
        )
        return self.ingest_document(doc, source_filename=file_path.name)

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        doc_id: Optional[str] = None,
        namespace: Optional[str] = None,
        source_type: str = "document",
        metadata: Optional[Dict[str, Any]] = None,
        extraction_options: Optional[ScryerExtractionOptions] = None,
        store_raw_bytes: bool = False,
    ) -> IngestReceipt:
        """Extract raw bytes with Scryer and ingest across CAS and all 3 index tiers."""
        effective_doc_id = doc_id or filename
        result = self.extractor.extract(
            data,
            options=extraction_options,
            filename=filename,
            doc_id=effective_doc_id,
        )
        doc = self._result_to_document(
            result,
            namespace=namespace,
            source_type=source_type,
            metadata=metadata,
            raw_bytes=data if store_raw_bytes else None,
        )
        return self.ingest_document(doc, source_filename=filename)

    def ingest_document(
        self,
        doc: IndexableDocument,
        *,
        source_filename: str = "",
        embeddings: Optional[Sequence[Sequence[float]]] = None,
    ) -> IngestReceipt:
        """Atomically persist a document into CAS, catalog/entities, FTS5, and LanceDB."""
        content_hash = doc.content_hash or hashlib.sha256(
            (doc.raw_text + json.dumps(doc.structured_data, sort_keys=True, default=str)).encode("utf-8")
        ).hexdigest()

        # Store normalized text snapshot and optional raw bytes in sharded CAS
        text_ref = self.cas.put_bytes("texts", doc.raw_text.encode("utf-8"))
        raw_ref = doc.raw_cas_ref
        if doc.raw_bytes is not None:
            raw_ref = self.cas.put_bytes("raw", doc.raw_bytes, digest=content_hash)

        enriched_doc = doc.model_copy(
            update={
                "content_hash": content_hash,
                "text_cas_ref": text_ref,
                "raw_cas_ref": raw_ref,
                "byte_size": doc.byte_size or len(doc.raw_text.encode("utf-8")),
            }
        )

        chunks = self.chunker.chunk(enriched_doc)
        chunk_ids = [c.chunk_id for c in chunks]
        outbox_id = self.catalog.record_outbox("UPSERT", enriched_doc.doc_id, chunk_ids)

        vector_indexed = False
        try:
            # Remove stale chunks for this document before inserting updated set
            self.lexical.delete_document(enriched_doc.doc_id)
            if self.vector is not None:
                self.vector.delete_document(enriched_doc.doc_id)

            entity_count = self.catalog.upsert_document(
                enriched_doc,
                chunk_ids,
                source_filename=source_filename or Path(enriched_doc.source_uri or enriched_doc.doc_id).name,
            )
            if raw_ref:
                self.catalog.register_blob_ref(raw_ref, enriched_doc.doc_id, enriched_doc.byte_size)

            self.lexical.upsert_chunks(chunks)

            if self.vector is not None and self.vector.is_available and chunks:
                vecs: Optional[Sequence[Sequence[float]]] = embeddings
                if vecs is None and self.embedder is not None:
                    try:
                        vecs = self.embedder.embed_documents([c.content for c in chunks])
                    except Exception as exc:
                        logger.debug("Embedding skipped for doc '%s': %s", enriched_doc.doc_id, exc)
                        vecs = None
                if vecs is not None and len(vecs) == len(chunks):
                    vector_indexed = self.vector.upsert_chunks(chunks, vecs)

            self.catalog.complete_outbox(outbox_id, "COMPLETED")
            return IngestReceipt(
                doc_id=enriched_doc.doc_id,
                namespace=enriched_doc.namespace,
                content_hash=content_hash,
                chunk_count=len(chunks),
                entity_count=entity_count,
                text_cas_ref=text_ref,
                raw_cas_ref=raw_ref,
                vector_indexed=vector_indexed,
            )
        except Exception as exc:
            self.catalog.complete_outbox(outbox_id, "FAILED", error_message=str(exc))
            raise

    def delete_document(self, doc_id: str) -> None:
        """Delete a document and its chunks/entities from all index tiers."""
        outbox_id = self.catalog.record_outbox("DELETE", doc_id, [])
        try:
            self.lexical.delete_document(doc_id)
            if self.vector is not None:
                self.vector.delete_document(doc_id)
            self.catalog.delete_document(doc_id)
            self.catalog.complete_outbox(outbox_id, "COMPLETED")
        except Exception as exc:
            self.catalog.complete_outbox(outbox_id, "FAILED", error_message=str(exc))
            raise

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self.catalog.get_document(doc_id)

    def query_entities(
        self,
        *,
        entity_key: Optional[str] = None,
        entity_value_like: Optional[str] = None,
        namespace: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        return self.catalog.query_entities(
            entity_key=entity_key,
            entity_value_like=entity_value_like,
            namespace=namespace,
            limit=limit,
        )

    def search(self, query: SearchQuery) -> List[SearchResult]:
        """Execute lexical, vector, or hybrid float64 RRF search with entity pinning."""
        if not query.query_text.strip():
            return []

        allowed_doc_ids = self.catalog.filter_doc_ids_by_entities(
            query.entity_filters,
            namespace=query.namespace,
        )
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return []

        lexical_hits: List[Dict[str, Any]] = []
        if query.mode in ("hybrid", "lexical"):
            lexical_hits = self.lexical.search(query, rrf_k=self.config.rrf_k)

        vector_hits: List[tuple[str, float]] = []
        vector_rows: Dict[str, Dict[str, Any]] = {}
        if query.mode in ("hybrid", "vector") and self.vector is not None and self.vector.is_available and self.embedder is not None:
            try:
                q_vec = self.embedder.embed_query(query.query_text)
                vector_hits, vector_rows = self.vector.search(q_vec, query)
            except Exception as exc:
                logger.debug("Vector query failed; continuing with lexical results: %s", exc)

        lexical_ranks = {h["chunk_id"]: i + 1 for i, h in enumerate(lexical_hits)}
        lexical_rows = {h["chunk_id"]: h for h in lexical_hits}
        vector_ranks = {cid: i + 1 for i, (cid, _) in enumerate(vector_hits)}
        vector_sims = {cid: sim for cid, sim in vector_hits}

        all_cids: Set[str] = set(lexical_ranks) | set(vector_ranks)
        if not all_cids:
            return []

        # Exact identifier token matching against catalog entities
        id_tokens = [
            t.strip().strip("'").strip('"')
            for t in query.query_text.strip().split()
            if is_identifier_like(t)
        ]
        entity_matches = self.catalog.find_doc_ids_matching_tokens(id_tokens, namespace=query.namespace)

        candidate_doc_ids = list(
            {
                (lexical_rows.get(c) or vector_rows.get(c) or {}).get("doc_id")
                or (c.rsplit("_", 1)[0] if "_" in c else c)
                for c in all_cids
            }
        )
        doc_metas = self.catalog.get_documents_by_ids(candidate_doc_ids)

        k = float(self.config.rrf_k)
        max_rrf = (2.0 / (k + 1.0)) if query.mode == "hybrid" else (1.0 / (k + 1.0))
        results: List[SearchResult] = []

        for cid in all_cids:
            l_row = lexical_rows.get(cid, {})
            v_row = vector_rows.get(cid, {})
            doc_id = l_row.get("doc_id") or v_row.get("doc_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid)
            if allowed_doc_ids is not None and doc_id not in allowed_doc_ids:
                continue

            l_rank = lexical_ranks.get(cid)
            v_rank = vector_ranks.get(cid)
            rrf = 0.0
            if l_rank is not None:
                rrf += 1.0 / (k + float(l_rank))
            if v_rank is not None:
                rrf += 1.0 / (k + float(v_rank))
            score = min(1.0, rrf / max_rrf) if max_rrf > 0 else 0.0

            matched_ents = sorted(entity_matches.get(doc_id, set()))
            content = l_row.get("content") or v_row.get("content") or ""
            exact_id_hit = bool(matched_ents) or any(
                tok.lower() in content.lower() for tok in id_tokens
            )
            if exact_id_hit:
                score = min(1.0, score + 0.2)

            meta_raw = l_row.get("metadata_json") or v_row.get("metadata_json") or "{}"
            try:
                chunk_meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
            except Exception:
                chunk_meta = {}

            doc_info = doc_metas.get(doc_id, {})
            ts_str = l_row.get("timestamp_utc") or v_row.get("timestamp_utc") or doc_info.get("timestamp_utc")

            results.append(
                SearchResult(
                    chunk_id=cid,
                    doc_id=doc_id,
                    score=score,
                    relevance_tier=_relevance_tier(score, exact_id_hit),
                    snippet=l_row.get("snippet_text") or content[:240],
                    content=content,
                    source_type=l_row.get("source_type") or v_row.get("source_type") or doc_info.get("source_type", "document"),
                    namespace=l_row.get("namespace") or v_row.get("namespace") or doc_info.get("namespace", "default"),
                    title=doc_info.get("title") or chunk_meta.get("title"),
                    source_uri=doc_info.get("source_uri"),
                    timestamp_utc=_parse_iso_dt(ts_str),
                    metadata=chunk_meta,
                    matched_entities=matched_ents,
                    lexical_rank=l_rank,
                    vector_rank=v_rank,
                    vector_similarity=vector_sims.get(cid),
                )
            )

        results.sort(key=lambda r: (-r.score, r.chunk_id))
        return results[: query.top_k]
