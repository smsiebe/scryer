"""cuad.py - CC BY 4.0 CUAD (theatticusproject/cuad) real commercial contract PDF adapter."""

from __future__ import annotations

import json
import logging
from typing import Generator, List, Optional

import httpx

from scryer import __version__
from scryer.eval.adapters.base import BaseDatasetAdapter
from scryer.eval.contracts import BenchmarkSample, DatasetType

logger = logging.getLogger(__name__)

HF_CUAD_ROWS_API = (
    "https://datasets-server.huggingface.co/rows?dataset=theatticusproject%2Fcuad&config=default&split=train"
)


class CUADContractAdapter(BaseDatasetAdapter):
    """Downloads and caches real CC BY 4.0 commercial contract PDFs from HuggingFace."""

    @property
    def dataset_type(self) -> DatasetType:
        return DatasetType.CUAD

    def download_and_prepare(self, limit: Optional[int] = 3) -> List[BenchmarkSample]:
        return list(self.iter_samples(limit=limit))

    def iter_samples(self, limit: Optional[int] = 3) -> Generator[BenchmarkSample, None, None]:
        dataset_dir = self.cache_mgr.get_dataset_dir(self.dataset_type.value)
        target_n = limit if (limit and limit > 0) else 3
        cached = sorted(dataset_dir.glob("cuad_*.pdf"))

        if len(cached) >= target_n:
            for pdf_path in cached[:target_n]:
                meta_path = pdf_path.with_suffix(".json")
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                yield BenchmarkSample(
                    sample_id=pdf_path.stem,
                    dataset=self.dataset_type,
                    file_path=pdf_path,
                    mime_type="application/pdf",
                    ground_truth_entities={"document_class": "commercial_contract"},
                    metadata=meta,
                )
            return

        headers = {"User-Agent": f"scryer-eval-harness/{__version__}"}
        count = 0
        offset = 0

        with httpx.Client(timeout=45.0, follow_redirects=True, headers=headers) as client:
            while count < target_n:
                req_limit = min(5, target_n - count)
                url = f"{HF_CUAD_ROWS_API}&offset={offset}&limit={req_limit}"
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("CUAD HF API returned %s: %s", resp.status_code, resp.text[:200])
                    break
                rows = resp.json().get("rows", [])
                if not rows:
                    break
                for item in rows:
                    if count >= target_n:
                        break
                    row_idx = item.get("row_idx", offset)
                    pdf_info = item.get("row", {}).get("pdf") or {}
                    src_url = pdf_info.get("src") if isinstance(pdf_info, dict) else None
                    if not src_url:
                        continue
                    pdf_resp = client.get(src_url)
                    if pdf_resp.status_code != 200 or not pdf_resp.content:
                        continue
                    s_id = f"cuad_{row_idx:04d}"
                    pdf_path = self.cache_mgr.store_file(
                        self.dataset_type.value, f"{s_id}.pdf", pdf_resp.content
                    )
                    meta = {"row_idx": row_idx, "source_url": src_url, "size_bytes": len(pdf_resp.content)}
                    self.cache_mgr.store_file(
                        self.dataset_type.value,
                        f"{s_id}.json",
                        json.dumps(meta, indent=2).encode("utf-8"),
                    )
                    yield BenchmarkSample(
                        sample_id=s_id,
                        dataset=self.dataset_type,
                        file_path=pdf_path,
                        mime_type="application/pdf",
                        ground_truth_entities={"document_class": "commercial_contract"},
                        metadata=meta,
                    )
                    count += 1
                offset += len(rows)
