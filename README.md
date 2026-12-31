# Scryer

Two-phase lossless document extraction, pluggable domain normalization, and unified 3-tier hybrid indexing library powered by **AuraRouter** (with zero AuraGrid dependency).

## Overview

Scryer `0.4.0` is a **pure library resource** designed for host applications (such as `old_rag` and `bijou`) to embed directly while keeping orchestration, concurrency, and distributed scheduling outside Scryer:

1. **Tier 1 — Hybrid Extraction & Pluggable Normalization**
   - **Phase 1 (Deterministic Parsing):** PDF (`pypdfium2`), Office (`.docx`, `.xlsx`, `.pptx`), Email (`.eml`, `.msg`), Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.tiff`, `.tif`, `.mpo`), and plain text.
   - **Phase 2 (Provider-Agnostic Enrichment + AuraRouter Profiles):** Dispatches via `MultimodalEnricherProtocol`. Host apps may inject any custom enricher or use Scryer's built-in `AuraRouterEnricher` (in-process `AuraRouterAPI` or external IPC/MCP).
   - **Packaged AuraRouter Routing Profiles (`scryer.routing`):** Ready-to-use YAML templates bundled with the package (`local_openweight`, `free_tier_cloud`, `hybrid_sovereign`) that can be exported or merged directly into an `auraconfig.yaml`.
   - **Pluggable Normalization (`scryer.normalizers`):** Core normalization is strictly generic and domain-agnostic. Region- or task-specific rules live in declarative opt-in `DomainProfile` YAML/JSON files (e.g., bundled `receipts_malaysia`).
   - **Profile-Scoped Evaluation Loop (`scryer eval-loop`):** Tunes declarative `DomainProfile` files against benchmark datasets (`sroie`, `cord`, `office_ocb`) without mutating core Python normalizers.

2. **Tier 2 — Unified 3-Tier Indexing, Hybrid Search & Optional Encrypted CAS (`scryer.index`)**
   - **Sharded 3-Tier CAS (`ShardedCAS`):** `texts/`, `blobs/`, and `raw/` tiers with **sharded obfuscated filenames ON by default** (`<tier>/<aa>/<bb>/<digest>.dat`, partition-ready) and **AES-256-GCM encryption at rest OFF by default** (opt-in via `KeyProviderProtocol`: `DPAPIKeyProvider`, `EnvKeyProvider`, `PassphraseKeyProvider`).
   - **Lexical Index (`LexicalFTSIndex`):** Dual SQLite FTS5 (`chunks_fts_porter` + `chunks_fts_trigram`) with operator escaping, stopword fallback, exact-identifier pinning, and Inner RRF.
   - **Semantic Vector Index (`LanceVectorIndex`):** LanceDB cosine vector store with metadata prefiltering and lazy-loaded `FastEmbedProvider` (`nomic-embed-text-v1.5` + Matryoshka reduction) behind `EmbeddingProviderProtocol`.
   - **Catalog & Entities (`MetadataCatalog`):** SQLite metadata catalog with flattened `document_entities`, blob reference counting, and a two-phase `outbox` journal.
   - **Head-of-Folder Index (`HeadOfFolderIndex`):** Cooperative file-locked SQLite FTS5 folder index (default `.scryer/`, configurable e.g. `.oldrag/`).

---

## Installation

Requires **Python 3.12+**. All parsers, `aurarouter`, `lancedb`, `fastembed`, `tokenizers`, and `cryptography` are included in core dependencies (`extract-msg` is included by default).

```bash
pip install -e .
```

Optional extras:
- `[dev]` (`pytest`, `pytest-cov`, `ruff`, `build`)

---

## Quick Start

### Unified 3-Tier Extraction + Indexing

```python
from pathlib import Path
from scryer import IndexConfig, ScryerIndex, SearchQuery

# Default: sharded obfuscated CAS filenames ON, encryption OFF
index = ScryerIndex(IndexConfig(index_dir=Path("./.scryer_index"), namespace="demo"))

receipt = index.ingest_file("report.pdf")
hits = index.search(SearchQuery(query_text="quarterly forecast", top_k=5, mode="hybrid"))
for hit in hits:
    print(hit.doc_id, hit.score, hit.snippet)
```

### Opt-In Data-at-Rest CAS Encryption

```python
from pathlib import Path
from scryer import DPAPIKeyProvider, IndexConfig, ScryerIndex

index = ScryerIndex(
    IndexConfig(index_dir=Path("./.secure_index"), encrypt_at_rest=True),
    key_provider=DPAPIKeyProvider("./master.key"),
)
```

### Packaged AuraRouter Routing Profiles

```bash
# List packaged routing profiles
scryer profiles list

# Merge a profile into your AuraRouter configuration
scryer profiles install --name local_openweight --target ~/.auracore/aurarouter/auraconfig.yaml

# Export a profile template for customization
scryer profiles export --name hybrid_sovereign --out ./my_auraconfig.yaml
```

### CLI Reference

```bash
scryer doctor --json
scryer templates list
scryer profiles list
scryer extract invoice.pdf --template invoice --domain-profile receipts_malaysia --json
scryer batch ./documents --recursive --concurrency 4 --out-dir ./extracted
scryer index ingest ./documents --index-dir ./.scryer_index --recursive
scryer index search "INV-2026-0042" --index-dir ./.scryer_index --mode hybrid
scryer index delete doc_id --index-dir ./.scryer_index
scryer eval --dataset sroie --limit 10 --template invoice --domain-profile receipts_malaysia
scryer eval-loop --dataset sroie --profile-path ./my_profile.yaml --limit 5 --max-iter 20
```
