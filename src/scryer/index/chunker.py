"""chunker.py - Token-budgeted document chunker with pluggable pre-chunk hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

from scryer.index.contracts import DocumentChunk, IndexableDocument
from scryer.protocols import ChunkerProtocol

PreChunkHook = Callable[[str, IndexableDocument], str]


def _flatten_structured_fields(data: Any, prefix: str = "") -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            pairs.extend(_flatten_structured_fields(v, key_path))
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, (dict, list)):
                pairs.extend(_flatten_structured_fields(item, f"{prefix}[{idx}]"))
            elif item is not None and str(item).strip():
                pairs.append((prefix or "item", str(item).strip()))
    elif data is not None and str(data).strip():
        pairs.append((prefix or "value", str(data).strip()))
    return pairs


def format_structured_context_text(
    structured_data: dict[str, Any],
    metadata: Optional[dict[str, Any]] = None,
    annotations: Optional[List[str]] = None,
) -> str:
    """Render structured extraction fields, metadata, and annotations into searchable text."""
    lines: List[str] = []
    if metadata:
        meta_bits = [
            f"{k}: {metadata[k]}"
            for k in ("author", "title", "subject", "mime_type", "dimensions", "sheet_names")
            if metadata.get(k)
        ]
        if meta_bits:
            lines.append("Document Metadata: " + " | ".join(meta_bits))
    if structured_data:
        lines.append("<!-- Scryer Structured Context -->")
        for k, v in _flatten_structured_fields(structured_data):
            lines.append(f"{k}: {v}")
    if annotations:
        for note in annotations:
            if note and str(note).strip():
                lines.append(f"Note: {str(note).strip()}")
    return "\n".join(lines).strip()


class TokenChunker(ChunkerProtocol):
    """Splits IndexableDocuments into overlapping token-budgeted chunks.

    Uses a WordPiece ``tokenizers.Tokenizer`` when supplied or available,
    falling back deterministically to whitespace token budgeting otherwise.
    Host applications (e.g. OldRAG) can register ``pre_chunk_hooks`` such as
    parent-aware email reply stripping without coupling Scryer to email stores.
    """

    def __init__(
        self,
        max_chunk_tokens: int = 496,
        chunk_overlap: int = 64,
        tokenizer: Optional[Any] = None,
        tokenizer_path: Optional[str | Path] = None,
        pre_chunk_hooks: Optional[Sequence[PreChunkHook]] = None,
    ) -> None:
        self.max_chunk_tokens = max(16, max_chunk_tokens)
        self.chunk_overlap = max(0, min(chunk_overlap, self.max_chunk_tokens - 1))
        self.tokenizer = (
            tokenizer.compile()
            if tokenizer is not None and not hasattr(tokenizer, "encode") and hasattr(tokenizer, "compile")
            else tokenizer
        )
        self.pre_chunk_hooks: List[PreChunkHook] = list(pre_chunk_hooks or [])

        if self.tokenizer is None and tokenizer_path and Path(tokenizer_path).exists():
            try:
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(tokenizer_path))
                self.tokenizer = tok.compile() if not hasattr(tok, "encode") and hasattr(tok, "compile") else tok
            except Exception:
                self.tokenizer = None

    def chunk(self, doc: IndexableDocument) -> List[DocumentChunk]:
        text = doc.raw_text or ""
        for hook in self.pre_chunk_hooks:
            text = hook(text, doc)

        if (doc.structured_data or doc.annotations) and "<!-- Scryer Structured Context -->" not in text:
            extra = format_structured_context_text(
                doc.structured_data,
                doc.metadata or None,
                doc.annotations or None,
            )
            if extra:
                text = f"{text}\n\n{extra}".strip()

        if not text.strip():
            return []

        base_meta = dict(doc.metadata or {})
        if doc.title and "title" not in base_meta:
            base_meta["title"] = doc.title

        # 1. WordPiece tokenizer path
        if self.tokenizer is not None:
            enc = self.tokenizer.encode(text)
            total_tokens = len(enc.ids)
            if total_tokens <= self.max_chunk_tokens:
                return [
                    DocumentChunk(
                        chunk_id=f"{doc.doc_id}_0",
                        doc_id=doc.doc_id,
                        chunk_index=0,
                        content=text,
                        token_count=total_tokens,
                        namespace=doc.namespace,
                        source_type=doc.source_type,
                        thread_id=doc.thread_id,
                        timestamp_utc=doc.timestamp_utc,
                        metadata=base_meta,
                    )
                ]

            chunks: List[DocumentChunk] = []
            step = max(1, self.max_chunk_tokens - self.chunk_overlap)
            idx = 0
            c_idx = 0
            while idx < total_tokens:
                end_idx = min(idx + self.max_chunk_tokens, total_tokens)
                if hasattr(enc, "offsets"):
                    offsets = [o for o in enc.offsets[idx:end_idx] if o != (0, 0)]
                    window = text[offsets[0][0] : offsets[-1][1]].strip() if offsets else text
                else:
                    window = self.tokenizer.decode(enc.ids[idx:end_idx]).strip()
                if window:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc.doc_id}_{c_idx}",
                            doc_id=doc.doc_id,
                            chunk_index=c_idx,
                            content=window,
                            token_count=end_idx - idx,
                            namespace=doc.namespace,
                            source_type=doc.source_type,
                            thread_id=doc.thread_id,
                            timestamp_utc=doc.timestamp_utc,
                            metadata=base_meta,
                        )
                    )
                    c_idx += 1
                if end_idx >= total_tokens:
                    break
                idx += step
            return chunks

        # 2. Deterministic whitespace fallback
        words = text.split()
        if len(words) <= self.max_chunk_tokens:
            return [
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}_0",
                    doc_id=doc.doc_id,
                    chunk_index=0,
                    content=text.strip(),
                    token_count=len(words),
                    namespace=doc.namespace,
                    source_type=doc.source_type,
                    thread_id=doc.thread_id,
                    timestamp_utc=doc.timestamp_utc,
                    metadata=base_meta,
                )
            ]

        chunks = []
        step = max(1, self.max_chunk_tokens - self.chunk_overlap)
        idx = 0
        c_idx = 0
        while idx < len(words):
            end_idx = min(idx + self.max_chunk_tokens, len(words))
            segment = " ".join(words[idx:end_idx]).strip()
            if segment:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.doc_id}_{c_idx}",
                        doc_id=doc.doc_id,
                        chunk_index=c_idx,
                        content=segment,
                        token_count=end_idx - idx,
                        namespace=doc.namespace,
                        source_type=doc.source_type,
                        thread_id=doc.thread_id,
                        timestamp_utc=doc.timestamp_utc,
                        metadata=base_meta,
                    )
                )
                c_idx += 1
            if end_idx >= len(words):
                break
            idx += step
        return chunks
