"""enterprise_rag.py - MIT EnterpriseRAG-Bench (onyx-dot-app/EnterpriseRAG-Bench) adapter."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Generator, List, Optional, Sequence

import httpx

from scryer import __version__
from scryer.eval.adapters.base import BaseDatasetAdapter
from scryer.eval.contracts import BenchmarkSample, DatasetType

logger = logging.getLogger(__name__)

HF_ENTERPRISE_RAG_QUESTIONS_API = (
    "https://datasets-server.huggingface.co/rows?dataset=onyx-dot-app%2FEnterpriseRAG-Bench&config=questions&split=test"
)


class EnterpriseRAGAdapter(BaseDatasetAdapter):
    """Downloads and caches MIT-licensed EnterpriseRAG-Bench multi-source QA & fact documents.

    Each cached sample writes a searchable plain-text document containing the ground-truth
    enterprise facts alongside metadata with ``question``, ``expected_doc_ids``, ``source_types``,
    and ``gold_answer`` for deterministic retrieval-recall verification.
    """

    def __init__(self, cache_mgr, *, source_types: Optional[Sequence[str]] = None) -> None:
        super().__init__(cache_mgr)
        self.source_types = {s.lower() for s in source_types} if source_types else None

    @property
    def dataset_type(self) -> DatasetType:
        return DatasetType.ENTERPRISE_RAG

    def download_and_prepare(self, limit: Optional[int] = 15) -> List[BenchmarkSample]:
        return list(self.iter_samples(limit=limit))

    def _matches_source_filter(self, item_sources: Sequence[str]) -> bool:
        if not self.source_types:
            return True
        return bool({s.lower() for s in item_sources} & self.source_types)

    def iter_samples(self, limit: Optional[int] = 15) -> Generator[BenchmarkSample, None, None]:
        dataset_dir = self.cache_mgr.get_dataset_dir(self.dataset_type.value)
        target_n = limit if (limit and limit > 0) else 20

        # Check local cache first
        cached_jsons = sorted(dataset_dir.glob("qst_*.json"))
        matched_cached: List[BenchmarkSample] = []
        for meta_path in cached_jsons:
            txt_path = meta_path.with_suffix(".txt")
            if not txt_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not self._matches_source_filter(meta.get("source_types") or []):
                continue
            matched_cached.append(
                BenchmarkSample(
                    sample_id=meta["question_id"],
                    dataset=self.dataset_type,
                    file_path=txt_path,
                    mime_type="text/plain",
                    ground_truth_entities={
                        "question_id": meta["question_id"],
                        "source_type": (meta.get("source_types") or ["enterprise"])[0],
                        "expected_doc_id": (meta.get("expected_doc_ids") or [meta["question_id"]])[0],
                    },
                    ground_truth_text=meta.get("gold_answer", ""),
                    metadata=meta,
                )
            )
            if len(matched_cached) >= target_n:
                for sample in matched_cached:
                    yield sample
                return

        headers = {"User-Agent": f"scryer-eval-harness/{__version__}"}
        yielded = 0
        offset = 0
        max_scan = 200

        with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
            while yielded < target_n and offset < max_scan:
                url = f"{HF_ENTERPRISE_RAG_QUESTIONS_API}&offset={offset}&limit=50"
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("EnterpriseRAG-Bench HF API returned %s: %s", resp.status_code, resp.text[:200])
                    break
                rows = resp.json().get("rows", [])
                if not rows:
                    break
                for item in rows:
                    row = item.get("row", {})
                    q_id = str(row.get("question_id") or f"qst_{item.get('row_idx', offset):04d}")
                    src_types = list(row.get("source_types") or ["enterprise"])
                    expected_ids = list(row.get("expected_doc_ids") or [q_id])
                    facts = list(row.get("answer_facts") or [])
                    gold = str(row.get("gold_answer") or "")
                    question = str(row.get("question") or "")

                    doc_body = (
                        f"Source: {', '.join(src_types)}\n"
                        f"Reference ID: {expected_ids[0]}\n"
                        f"Topic: {question}\n\n"
                        f"Summary:\n{gold}\n\n"
                        f"Verified Facts:\n" + "\n".join(f"- {f}" for f in facts) + "\n"
                    )
                    meta: Dict[str, Any] = {
                        "question_id": q_id,
                        "question_type": row.get("question_type", "basic"),
                        "source_types": src_types,
                        "question": question,
                        "expected_doc_ids": expected_ids,
                        "gold_answer": gold,
                        "answer_facts": facts,
                    }
                    txt_path = self.cache_mgr.store_file(
                        self.dataset_type.value, f"{q_id}.txt", doc_body.encode("utf-8")
                    )
                    self.cache_mgr.store_file(
                        self.dataset_type.value,
                        f"{q_id}.json",
                        json.dumps(meta, indent=2).encode("utf-8"),
                    )

                    if not self._matches_source_filter(src_types):
                        continue

                    yield BenchmarkSample(
                        sample_id=q_id,
                        dataset=self.dataset_type,
                        file_path=txt_path,
                        mime_type="text/plain",
                        ground_truth_entities={
                            "question_id": q_id,
                            "source_type": src_types[0],
                            "expected_doc_id": expected_ids[0],
                        },
                        ground_truth_text=gold,
                        metadata=meta,
                    )
                    yielded += 1
                    if yielded >= target_n:
                        break
                offset += len(rows)
