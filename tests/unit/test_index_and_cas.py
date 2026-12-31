"""test_index_and_cas.py - Tests for Scryer's unified 3-tier index and optional encrypted CAS."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pytest

from scryer.index import (
    CASConfig,
    DPAPIKeyProvider,
    EnvKeyProvider,
    HeadOfFolderIndex,
    IndexConfig,
    IndexableDocument,
    PassphraseKeyProvider,
    ScryerIndex,
    SearchQuery,
    ShardedCAS,
    TokenChunker,
    escape_fts5_query,
    matryoshka_reduce,
)


class _DeterministicTestEmbedder:
    dimension = 8

    def _vec(self, text: str) -> List[float]:
        arr = np.zeros(8, dtype=np.float32)
        low = text.lower()
        for idx, kw in enumerate(("alpha", "beta", "gamma", "invoice", "causal", "graph", "satellite", "budget")):
            if kw in low:
                arr[idx] = 1.0
        if np.linalg.norm(arr) == 0:
            arr[0] = 0.1
        return matryoshka_reduce(arr, 8).tolist()

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


def test_sharded_cas_default_unencrypted_obfuscated(tmp_path: Path):
    cas = ShardedCAS(CASConfig(root_dir=tmp_path / "cas"))
    payload = b"hello plain sharded world"
    ref = cas.put_bytes("texts", payload)
    path = cas.resolve_path("texts", ref)

    # Sharded 2 levels deep and obfuscated (filename != raw sha256)
    assert path.exists()
    assert path.stem != ref
    assert len(path.relative_to(tmp_path / "cas" / "texts").parts) == 3
    # Unencrypted at rest by default
    assert path.read_bytes() == payload
    assert cas.get_bytes("texts", ref) == payload
    assert cas.delete("texts", ref) is True
    assert not cas.exists("texts", ref)


def test_sharded_cas_optional_encryption_providers(tmp_path: Path, monkeypatch):
    raw_key = os.urandom(32)
    monkeypatch.setenv("SCRYER_TEST_KEY", base64.b64encode(raw_key).decode("ascii"))
    cas_env = ShardedCAS(
        CASConfig(root_dir=tmp_path / "cas_env", encrypt_at_rest=True),
        key_provider=EnvKeyProvider("SCRYER_TEST_KEY"),
    )
    secret_bytes = b"top secret archive payload"
    ref = cas_env.put_bytes("raw", secret_bytes)
    disk_bytes = cas_env.resolve_path("raw", ref).read_bytes()
    assert disk_bytes.startswith(b"SCRYENC1")
    assert secret_bytes not in disk_bytes
    assert cas_env.get_bytes("raw", ref) == secret_bytes

    cas_pw = ShardedCAS(
        CASConfig(root_dir=tmp_path / "cas_pw", encrypt_at_rest=True),
        key_provider=PassphraseKeyProvider("correct horse battery staple", tmp_path / "salt.bin"),
    )
    ref_pw = cas_pw.put_bytes("blobs", secret_bytes)
    assert cas_pw.get_bytes("blobs", ref_pw) == secret_bytes

    cas_dpapi = ShardedCAS(
        CASConfig(root_dir=tmp_path / "cas_dpapi", encrypt_at_rest=True),
        key_provider=DPAPIKeyProvider(tmp_path / "master.key"),
    )
    ref_dp = cas_dpapi.put_bytes("texts", secret_bytes)
    assert cas_dpapi.get_bytes("texts", ref_dp) == secret_bytes


def test_sharded_cas_requires_key_provider_when_encrypted(tmp_path: Path):
    with pytest.raises(ValueError):
        ShardedCAS(CASConfig(root_dir=tmp_path / "cas_bad", encrypt_at_rest=True))


def test_token_chunker_with_pre_chunk_hook():
    def strip_footer(text: str, _doc: IndexableDocument) -> str:
        return text.split("--FOOTER--")[0].strip()

    chunker = TokenChunker(max_chunk_tokens=20, chunk_overlap=5, pre_chunk_hooks=[strip_footer])
    doc = IndexableDocument(
        doc_id="d1",
        raw_text=" ".join(f"word{i}" for i in range(45)) + " --FOOTER-- ignore me",
        structured_data={"invoice_number": "INV-2026-009"},
    )
    chunks = chunker.chunk(doc)
    assert len(chunks) >= 2
    assert all("--FOOTER--" not in c.content for c in chunks)
    assert any("INV-2026-009" in c.content for c in chunks)


def test_escape_fts5_query_quotes_identifiers():
    q = escape_fts5_query("find INV-2026-009 AND budget*")
    assert '"INV-2026-009"' in q
    assert "AND" not in q.split()


def test_scryer_index_ingest_search_entities_and_delete(tmp_path: Path):
    idx = ScryerIndex(
        IndexConfig(
            index_dir=tmp_path / "idx",
            namespace="org_a",
            enable_vector_index=False,
        ),
        embedder=_DeterministicTestEmbedder(),
    )

    doc1 = IndexableDocument(
        doc_id="doc_inv_1",
        namespace="org_a",
        source_type="invoice",
        title="Alpha Invoice",
        raw_text="Quarterly invoice for satellite budget approval ref INV-2026-0042.",
        structured_data={"invoice_number": "INV-2026-0042", "vendor_name": "Orbital Systems"},
        metadata={"org": "alpha"},
    )
    doc2 = IndexableDocument(
        doc_id="doc_note_2",
        namespace="org_b",
        source_type="note",
        title="Beta Note",
        raw_text="General memo about lunch schedules.",
        structured_data={"vendor_name": "Cafe"},
    )

    r1 = idx.ingest_document(doc1)
    idx.ingest_document(doc2)
    assert r1.chunk_count >= 1
    assert r1.entity_count >= 2
    assert idx.cas.exists("texts", r1.text_cas_ref)

    # Exact identifier & entity pinning search
    hits = idx.search(SearchQuery(query_text="INV-2026-0042", namespace="org_a", mode="lexical"))
    assert len(hits) == 1
    assert hits[0].doc_id == "doc_inv_1"
    assert any("INV-2026-0042" in m for m in hits[0].matched_entities)

    # Entity filter
    filtered = idx.search(
        SearchQuery(
            query_text="satellite",
            entity_filters={"vendor_name": "Orbital"},
            mode="lexical",
        )
    )
    assert [h.doc_id for h in filtered] == ["doc_inv_1"]

    # Namespace isolation
    ns_b_hits = idx.search(SearchQuery(query_text="satellite", namespace="org_b", mode="lexical"))
    assert ns_b_hits == []

    # Delete removes from catalog and lexical index
    idx.delete_document("doc_inv_1")
    assert idx.get_document("doc_inv_1") is None
    assert idx.search(SearchQuery(query_text="INV-2026-0042", mode="lexical")) == []


def test_head_of_folder_index_custom_dir_name(tmp_path: Path):
    folder = tmp_path / "shared"
    folder.mkdir()
    (folder / "alpha.txt").write_text("Satellite telemetry report REF-9901", encoding="utf-8")

    hof = HeadOfFolderIndex(folder, index_dir_name=".oldrag")
    stats = hof.index_folder()
    assert stats["indexed"] == 1
    assert (folder / ".oldrag" / "index.db").exists()

    hits = hof.search("REF-9901")
    assert len(hits) == 1
    assert hits[0]["rel_path"] == "alpha.txt"
