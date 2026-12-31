"""vector.py - Tier 2 LanceDB semantic vector index."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scryer.index.contracts import DocumentChunk, SearchQuery

logger = logging.getLogger("Scryer.Index.Vector")


def _escape_sql_str(value: str) -> str:
    return value.replace("'", "''")


def get_lancedb_pyarrow_schema(dim: int = 768):
    """Return the PyArrow schema for Scryer's shared ``chunks_vec`` LanceDB table."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("chunk_id", pa.string(), nullable=False),
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("thread_id", pa.string(), nullable=True),
            pa.field("namespace", pa.string(), nullable=False),
            pa.field("source_type", pa.string(), nullable=False),
            pa.field("timestamp_utc", pa.string(), nullable=True),
            pa.field("metadata_json", pa.string(), nullable=True),
            pa.field("content", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), dim), nullable=False),
        ]
    )


class LanceVectorIndex:
    """Tier 2 semantic vector store backed by LanceDB (with graceful degradation if unavailable)."""

    TABLE_NAME = "chunks_vec"

    def __init__(
        self,
        lancedb_dir: str | Path,
        dim: int = 768,
        table: Optional[Any] = None,
    ) -> None:
        self.lancedb_dir = Path(lancedb_dir)
        self.dim = dim
        self._table = table
        if self._table is None:
            self._table = self._open_table()

    def _open_table(self) -> Optional[Any]:
        try:
            import lancedb

            self.lancedb_dir.mkdir(parents=True, exist_ok=True)
            db = lancedb.connect(str(self.lancedb_dir))
            schema = get_lancedb_pyarrow_schema(dim=self.dim)
            return db.create_table(self.TABLE_NAME, schema=schema, exist_ok=True)
        except Exception as exc:
            logger.debug("LanceDB unavailable at %s: %s", self.lancedb_dir, exc)
            return None

    @property
    def is_available(self) -> bool:
        return self._table is not None

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> bool:
        if self._table is None or not chunks or len(chunks) != len(embeddings):
            return False
        try:
            for c in chunks:
                try:
                    self._table.delete(f"chunk_id = '{_escape_sql_str(c.chunk_id)}'")
                except Exception:
                    pass

            records = [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "thread_id": c.thread_id or "",
                    "namespace": c.namespace,
                    "source_type": c.source_type,
                    "timestamp_utc": c.timestamp_utc.isoformat() if c.timestamp_utc else "",
                    "metadata_json": json.dumps(c.metadata or {}, sort_keys=True),
                    "content": c.content,
                    "vector": list(emb),
                }
                for c, emb in zip(chunks, embeddings)
            ]
            self._table.add(records)
            return True
        except Exception as exc:
            logger.warning("Failed to upsert chunks into LanceDB: %s", exc)
            return False

    def delete_document(self, doc_id: str) -> None:
        if self._table is None:
            return
        try:
            self._table.delete(f"doc_id = '{_escape_sql_str(doc_id)}'")
        except Exception as exc:
            logger.debug("LanceDB delete_document failed for %s: %s", doc_id, exc)

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        if self._table is None:
            return
        for cid in chunk_ids:
            try:
                self._table.delete(f"chunk_id = '{_escape_sql_str(cid)}'")
            except Exception:
                pass

    def search(
        self,
        query_vector: Sequence[float],
        query: SearchQuery,
    ) -> Tuple[List[Tuple[str, float]], Dict[str, Dict[str, Any]]]:
        if self._table is None:
            return [], {}
        try:
            fetch_limit = query.top_k * 5 if query.filters else query.top_k
            builder = self._table.search(list(query_vector)).metric("cosine").limit(fetch_limit)

            where_clauses: List[str] = []
            if query.namespace:
                where_clauses.append(f"namespace = '{_escape_sql_str(query.namespace)}'")
            if query.source_types:
                st_expr = " OR ".join(
                    f"source_type = '{_escape_sql_str(st)}'" for st in query.source_types
                )
                where_clauses.append(f"({st_expr})")
            if where_clauses:
                builder = builder.where(" AND ".join(where_clauses), prefilter=True)

            rows = builder.to_list()
            hits: List[Tuple[str, float]] = []
            row_map: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                if query.filters:
                    try:
                        meta = json.loads(r.get("metadata_json") or "{}")
                    except Exception:
                        meta = {}
                    if not all(meta.get(k) == v for k, v in query.filters.items()):
                        continue
                cid = str(r["chunk_id"])
                cos_sim = float(1.0 - float(r.get("_distance", 1.0)))
                hits.append((cid, cos_sim))
                row_map[cid] = dict(r)
                if len(hits) >= query.top_k:
                    break
            return hits, row_map
        except Exception as exc:
            logger.debug("LanceDB search error: %s", exc)
            return [], {}
