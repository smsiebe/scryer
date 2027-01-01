"""lexical.py - Tier 1 Dual SQLite FTS5 (Porter + Trigram) Lexical Index & Inner RRF."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from scryer.index.contracts import DocumentChunk, SearchQuery

FTS5_OPERATORS = re.compile(r'[*:\^"(){}]')
FTS5_BOOLEANS = {"AND", "OR", "NOT", "NEAR"}

ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves",
    "give", "tell", "show", "find", "get", "look", "stuff", "things", "please",
}

FTS_SCHEMA_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_porter USING fts5(
    content,
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    namespace UNINDEXED,
    source_type UNINDEXED,
    timestamp_utc UNINDEXED,
    metadata_json UNINDEXED,
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_trigram USING fts5(
    content,
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    namespace UNINDEXED,
    source_type UNINDEXED,
    timestamp_utc UNINDEXED,
    metadata_json UNINDEXED,
    tokenize='trigram'
);
"""


def derive_fts_rowid(chunk_id: str) -> int:
    """Derive a deterministic positive 63-bit integer rowid from SHA-256 of chunk_id."""
    return int(hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()[:15], 16)


def is_identifier_like(token: str) -> bool:
    """Return True if token contains digits, internal punctuation, or alphanumeric codes."""
    t = token.strip().strip('"').strip("'")
    if not t:
        return False
    has_internal_punct = bool(re.search(r"[a-zA-Z0-9][\-_.\/][a-zA-Z0-9]", t))
    has_digit = bool(re.search(r"\d", t))
    has_alpha = bool(re.search(r"[a-zA-Z]", t))
    return has_internal_punct or (has_digit and (has_alpha or bool(re.search(r"[\-_.]", t)))) or (has_digit and len(t) >= 2)


def escape_fts5_query(raw_query: str) -> str:
    """Escape raw user queries for Porter FTS5 matching while quoting identifiers."""
    tokens = raw_query.strip().split()
    if not tokens:
        return '""'
    escaped: List[str] = []
    for tok in tokens:
        clean = tok.strip()
        if not clean:
            continue
        if is_identifier_like(clean):
            escaped.append(f'"{clean.replace(chr(34), chr(34)*2)}"')
        else:
            cleaned = FTS5_OPERATORS.sub("", clean).strip("'-_.,;!?")
            if cleaned and cleaned.upper() not in FTS5_BOOLEANS:
                escaped.append(cleaned)
    return " ".join(escaped) if escaped else '""'


def extract_trigram_query(raw_query: str) -> str:
    """Extract identifier tokens of length >= 3 for exact trigram substring matching."""
    out: List[str] = []
    for tok in raw_query.strip().split():
        clean = tok.strip().strip("'").strip('"')
        if is_identifier_like(clean) and len(clean) >= 3:
            out.append(f'"{clean.replace(chr(34), chr(34)*2)}"')
    return " ".join(out)


class LexicalFTSIndex:
    """Tier 1 dual SQLite FTS5 store (Porter stemming + trigram exact substring)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(FTS_SCHEMA_DDL)
            conn.commit()
        finally:
            conn.close()

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            return
        conn = self._connect()
        try:
            with conn:
                for chunk in chunks:
                    rowid = derive_fts_rowid(chunk.chunk_id)
                    ts_str = chunk.timestamp_utc.isoformat() if chunk.timestamp_utc else ""
                    meta_json = json.dumps(chunk.metadata or {}, sort_keys=True)
                    for table in ("chunks_fts_porter", "chunks_fts_trigram"):
                        conn.execute(f"DELETE FROM {table} WHERE rowid = ?", (rowid,))
                        conn.execute(
                            f"""
                            INSERT INTO {table} (
                                rowid, content, chunk_id, doc_id, namespace,
                                source_type, timestamp_utc, metadata_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                rowid,
                                chunk.content,
                                chunk.chunk_id,
                                chunk.doc_id,
                                chunk.namespace,
                                chunk.source_type,
                                ts_str,
                                meta_json,
                            ),
                        )
        finally:
            conn.close()

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        conn = self._connect()
        try:
            with conn:
                for cid in chunk_ids:
                    rowid = derive_fts_rowid(cid)
                    conn.execute("DELETE FROM chunks_fts_porter WHERE rowid = ?", (rowid,))
                    conn.execute("DELETE FROM chunks_fts_trigram WHERE rowid = ?", (rowid,))
        finally:
            conn.close()

    def delete_document(self, doc_id: str) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM chunks_fts_porter WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM chunks_fts_trigram WHERE doc_id = ?", (doc_id,))
        finally:
            conn.close()

    def _query_table(
        self,
        conn: sqlite3.Connection,
        table: str,
        match_query: str,
        query: SearchQuery,
    ) -> List[Dict[str, Any]]:
        if not match_query or match_query == '""' or not match_query.strip():
            return []
        sql = f"""
            SELECT chunk_id, doc_id, content, namespace, source_type, timestamp_utc, metadata_json,
                   bm25({table}) as score,
                   snippet({table}, 0, '<mark>', '</mark>', '...', 32) as snippet_text
            FROM {table}
            WHERE {table} MATCH ?
        """
        params: List[Any] = [match_query]
        if query.namespace:
            sql += " AND namespace = ?"
            params.append(query.namespace)
        if query.source_types:
            placeholders = ",".join("?" for _ in query.source_types)
            sql += f" AND source_type IN ({placeholders})"
            params.extend(query.source_types)
        # Fetch extra rows when metadata filters are active so post-filtering preserves top_k
        fetch_limit = query.top_k * 5 if query.filters else query.top_k
        sql += " ORDER BY score ASC LIMIT ?"
        params.append(fetch_limit)

        try:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        except Exception:
            return []

        if not query.filters:
            return rows[: query.top_k]

        filtered: List[Dict[str, Any]] = []
        for row in rows:
            try:
                meta = json.loads(row.get("metadata_json") or "{}")
            except Exception:
                meta = {}
            if all(meta.get(k) == v for k, v in query.filters.items()):
                filtered.append(row)
                if len(filtered) >= query.top_k:
                    break
        return filtered

    def search(self, query: SearchQuery, rrf_k: float = 60.0) -> List[Dict[str, Any]]:
        if not self.db_path.exists():
            return []
        conn = self._connect()
        try:
            porter_q = escape_fts5_query(query.query_text)
            porter_hits = self._query_table(conn, "chunks_fts_porter", porter_q, query)

            # Stopword fallback for natural-language conversational queries
            if not porter_hits:
                raw_tokens = query.query_text.strip().split()
                content_tokens = [
                    FTS5_OPERATORS.sub("", t).strip("'-_.,;!?")
                    for t in raw_tokens
                    if t.lower().strip("'-_.,;!?") not in ENGLISH_STOPWORDS and not is_identifier_like(t)
                ]
                content_tokens = [t for t in content_tokens if t and t.upper() not in FTS5_BOOLEANS]
                if content_tokens:
                    porter_hits = self._query_table(conn, "chunks_fts_porter", " ".join(content_tokens), query)
                    if not porter_hits and len(content_tokens) > 1:
                        porter_hits = self._query_table(conn, "chunks_fts_porter", " OR ".join(content_tokens), query)

            trigram_q = extract_trigram_query(query.query_text)
            trigram_hits = (
                self._query_table(conn, "chunks_fts_trigram", trigram_q, query)
                if trigram_q
                else []
            )

            if not trigram_hits:
                return porter_hits
            if not porter_hits:
                return trigram_hits

            porter_ranks = {h["chunk_id"]: i + 1 for i, h in enumerate(porter_hits)}
            trigram_ranks = {h["chunk_id"]: i + 1 for i, h in enumerate(trigram_hits)}
            merged: Dict[str, Dict[str, Any]] = {}
            for hit in porter_hits + trigram_hits:
                merged.setdefault(hit["chunk_id"], dict(hit))

            scored: List[Dict[str, Any]] = []
            for cid, hit in merged.items():
                inner_rrf = 0.0
                if cid in porter_ranks:
                    inner_rrf += 1.0 / (rrf_k + float(porter_ranks[cid]))
                if cid in trigram_ranks:
                    inner_rrf += 1.0 / (rrf_k + float(trigram_ranks[cid]))
                hit["inner_rrf_score"] = inner_rrf
                scored.append(hit)
            scored.sort(key=lambda h: (-h.get("inner_rrf_score", 0.0), h["chunk_id"]))
            return scored[: query.top_k]
        finally:
            conn.close()
