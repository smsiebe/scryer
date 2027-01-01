"""catalog.py - Tier 3 SQLite Catalog for Documents, Entities, Blobs, Extraction Cache & Outbox."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from scryer.index.contracts import IndexableDocument

CATALOG_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    source_type TEXT NOT NULL DEFAULT 'document',
    source_uri TEXT NOT NULL DEFAULT '',
    title TEXT,
    parent_id TEXT,
    thread_id TEXT,
    timestamp_utc TEXT,
    content_hash TEXT NOT NULL DEFAULT '',
    byte_size INTEGER NOT NULL DEFAULT 0,
    text_cas_ref TEXT,
    raw_cas_ref TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    structured_json TEXT NOT NULL DEFAULT '{}',
    chunk_ids_json TEXT NOT NULL DEFAULT '[]',
    ingested_at_utc TEXT NOT NULL,
    is_deleted INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_docs_namespace ON documents(namespace, is_deleted);
CREATE INDEX IF NOT EXISTS idx_docs_source_type ON documents(source_type, is_deleted);
CREATE INDEX IF NOT EXISTS idx_docs_thread ON documents(thread_id);
CREATE INDEX IF NOT EXISTS idx_docs_parent ON documents(parent_id);
CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(content_hash);

CREATE TABLE IF NOT EXISTS document_entities (
    doc_id TEXT NOT NULL,
    namespace TEXT NOT NULL DEFAULT 'default',
    entity_key TEXT NOT NULL,
    entity_value TEXT NOT NULL,
    source_filename TEXT NOT NULL DEFAULT '',
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (doc_id, entity_key, entity_value, source_filename),
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_doc_entities_key_val
    ON document_entities(entity_key, entity_value);
CREATE INDEX IF NOT EXISTS idx_doc_entities_ns_val
    ON document_entities(namespace, entity_value);

CREATE TABLE IF NOT EXISTS blobs (
    blob_hash TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    ref_count INTEGER NOT NULL DEFAULT 1,
    first_seen_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blob_references (
    blob_hash TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    PRIMARY KEY (blob_hash, doc_id),
    FOREIGN KEY (blob_hash) REFERENCES blobs(blob_hash) ON DELETE CASCADE,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS extraction_cache (
    blob_hash TEXT NOT NULL,
    template_key TEXT NOT NULL DEFAULT 'default',
    schema_hash TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL DEFAULT '',
    structured_json TEXT,
    metadata_json TEXT,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (blob_hash, template_key, schema_hash)
);

CREATE TABLE IF NOT EXISTS outbox (
    outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
    op TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    chunk_ids_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_outbox_status ON outbox(status);
"""


def flatten_entity_pairs(data: Any, prefix: str = "") -> List[Tuple[str, str]]:
    """Flatten nested dicts/lists into searchable ``(entity_key, entity_value)`` pairs."""
    pairs: List[Tuple[str, str]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            pairs.extend(flatten_entity_pairs(v, key_path))
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, (dict, list)):
                pairs.extend(flatten_entity_pairs(item, prefix))
            elif item is not None and str(item).strip():
                pairs.append((prefix or "item", str(item).strip()))
    elif data is not None and str(data).strip():
        pairs.append((prefix or "value", str(data).strip()))
    return pairs


class MetadataCatalog:
    """Tier 3 SQLite catalog managing document lineage, entities, CAS refs, and outbox."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(CATALOG_SCHEMA_DDL)
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT OR IGNORE INTO schema_version (version, applied_at_utc) VALUES (1, ?)",
                (now,),
            )
            conn.commit()
        finally:
            conn.close()

    def upsert_document(
        self,
        doc: IndexableDocument,
        chunk_ids: Sequence[str],
        *,
        source_filename: str = "",
    ) -> int:
        """Persist document metadata and flattened entities; returns entity count stored."""
        now = datetime.now(timezone.utc).isoformat()
        entity_source = dict(doc.structured_data or {})
        entity_source.update(doc.entities or {})
        entity_pairs = flatten_entity_pairs(entity_source)

        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, namespace, source_type, source_uri, title,
                        parent_id, thread_id, timestamp_utc, content_hash, byte_size,
                        text_cas_ref, raw_cas_ref, metadata_json, structured_json,
                        chunk_ids_json, ingested_at_utc, is_deleted
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        namespace = excluded.namespace,
                        source_type = excluded.source_type,
                        source_uri = excluded.source_uri,
                        title = excluded.title,
                        parent_id = excluded.parent_id,
                        thread_id = excluded.thread_id,
                        timestamp_utc = excluded.timestamp_utc,
                        content_hash = excluded.content_hash,
                        byte_size = excluded.byte_size,
                        text_cas_ref = excluded.text_cas_ref,
                        raw_cas_ref = excluded.raw_cas_ref,
                        metadata_json = excluded.metadata_json,
                        structured_json = excluded.structured_json,
                        chunk_ids_json = excluded.chunk_ids_json,
                        ingested_at_utc = excluded.ingested_at_utc,
                        is_deleted = 0
                    """,
                    (
                        doc.doc_id,
                        doc.namespace,
                        doc.source_type,
                        doc.source_uri,
                        doc.title,
                        doc.parent_id,
                        doc.thread_id,
                        doc.timestamp_utc.isoformat() if doc.timestamp_utc else None,
                        doc.content_hash,
                        doc.byte_size,
                        doc.text_cas_ref,
                        doc.raw_cas_ref,
                        json.dumps(doc.metadata or {}, default=str),
                        json.dumps(doc.structured_data or {}, default=str),
                        json.dumps(list(chunk_ids)),
                        now,
                    ),
                )

                conn.execute("DELETE FROM document_entities WHERE doc_id = ?", (doc.doc_id,))
                unique_pairs = sorted(set(entity_pairs))
                for key, val in unique_pairs:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO document_entities (
                            doc_id, namespace, entity_key, entity_value, source_filename, created_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (doc.doc_id, doc.namespace, key, val, source_filename, now),
                    )
                return len(unique_pairs)
        finally:
            conn.close()

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ? AND is_deleted = 0",
                (doc_id,),
            ).fetchone()
            return self._row_to_doc(row) if row else None
        finally:
            conn.close()

    def get_documents_by_ids(self, doc_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if not doc_ids:
            return {}
        conn = self._connect()
        try:
            placeholders = ",".join("?" for _ in doc_ids)
            rows = conn.execute(
                f"SELECT * FROM documents WHERE doc_id IN ({placeholders}) AND is_deleted = 0",
                list(doc_ids),
            ).fetchall()
            return {r["doc_id"]: self._row_to_doc(r) for r in rows}
        finally:
            conn.close()

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for jcol, target in (
            ("metadata_json", "metadata"),
            ("structured_json", "structured_data"),
            ("chunk_ids_json", "chunk_ids"),
        ):
            try:
                d[target] = json.loads(d.get(jcol) or ("[]" if target == "chunk_ids" else "{}"))
            except Exception:
                d[target] = [] if target == "chunk_ids" else {}
        return d

    def delete_document(self, doc_id: str) -> List[str]:
        """Delete a document and its entities, returning its previous chunk IDs."""
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT chunk_ids_json FROM documents WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
                chunk_ids: List[str] = []
                if row:
                    try:
                        chunk_ids = json.loads(row["chunk_ids_json"] or "[]")
                    except Exception:
                        chunk_ids = []
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                return chunk_ids
        finally:
            conn.close()

    def query_entities(
        self,
        *,
        entity_key: Optional[str] = None,
        entity_value_like: Optional[str] = None,
        namespace: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT doc_id, namespace, entity_key, entity_value, source_filename FROM document_entities WHERE 1=1"
        params: List[Any] = []
        if namespace:
            sql += " AND namespace = ?"
            params.append(namespace)
        if entity_key:
            sql += " AND entity_key = ?"
            params.append(entity_key)
        if entity_value_like:
            sql += " AND entity_value LIKE ?"
            params.append(f"%{entity_value_like}%")
        sql += " LIMIT ?"
        params.append(limit)

        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def find_doc_ids_matching_tokens(
        self,
        tokens: Sequence[str],
        namespace: Optional[str] = None,
    ) -> Dict[str, Set[str]]:
        """Return ``{doc_id: {matched_entity_values}}`` for identifier token boosting."""
        matches: Dict[str, Set[str]] = {}
        clean_tokens = [t for t in tokens if len(t) >= 2]
        if not clean_tokens:
            return matches

        conn = self._connect()
        try:
            for tok in clean_tokens:
                sql = "SELECT doc_id, entity_key, entity_value FROM document_entities WHERE entity_value LIKE ?"
                params: List[Any] = [f"%{tok}%"]
                if namespace:
                    sql += " AND namespace = ?"
                    params.append(namespace)
                for row in conn.execute(sql, params).fetchall():
                    matches.setdefault(row["doc_id"], set()).add(
                        f"{row['entity_key']}={row['entity_value']}"
                    )
            return matches
        finally:
            conn.close()

    def filter_doc_ids_by_entities(
        self,
        entity_filters: Dict[str, str],
        namespace: Optional[str] = None,
    ) -> Optional[Set[str]]:
        """Intersect doc_ids matching all ``key=value`` entity filters."""
        if not entity_filters:
            return None
        allowed: Optional[Set[str]] = None
        for key, val in entity_filters.items():
            rows = self.query_entities(
                entity_key=key,
                entity_value_like=val,
                namespace=namespace,
                limit=10_000,
            )
            matched = {r["doc_id"] for r in rows}
            allowed = matched if allowed is None else (allowed & matched)
            if not allowed:
                return set()
        return allowed

    def record_outbox(self, op: str, doc_id: str, chunk_ids: Sequence[str], status: str = "PENDING") -> int:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO outbox (op, doc_id, chunk_ids_json, status, created_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (op, doc_id, json.dumps(list(chunk_ids)), status, now),
                )
                return int(cur.lastrowid or 0)
        finally:
            conn.close()

    def complete_outbox(self, outbox_id: int, status: str = "COMPLETED", error_message: Optional[str] = None) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "UPDATE outbox SET status = ?, error_message = ? WHERE outbox_id = ?",
                    (status, error_message, outbox_id),
                )
        finally:
            conn.close()

    def list_pending_outbox(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM outbox WHERE status = 'PENDING' ORDER BY outbox_id ASC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def register_blob_ref(self, blob_hash: str, doc_id: str, size_bytes: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO blobs (blob_hash, size_bytes, ref_count, first_seen_utc)
                    VALUES (?, ?, 0, ?)
                    ON CONFLICT(blob_hash) DO NOTHING
                    """,
                    (blob_hash, size_bytes, now),
                )
                cur = conn.execute(
                    "INSERT OR IGNORE INTO blob_references (blob_hash, doc_id) VALUES (?, ?)",
                    (blob_hash, doc_id),
                )
                if cur.rowcount:
                    conn.execute(
                        "UPDATE blobs SET ref_count = ref_count + 1 WHERE blob_hash = ?",
                        (blob_hash,),
                    )
        finally:
            conn.close()
