"""redocred.py - MIT Re-DocRED (tonytan48/Re-DocRED) document-level Entity-Relationship adapter."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Generator, List, Optional

import httpx

from scryer import __version__
from scryer.eval.adapters.base import BaseDatasetAdapter
from scryer.eval.contracts import BenchmarkSample, DatasetType

logger = logging.getLogger(__name__)

HF_REDOCRED_ROWS_API = (
    "https://datasets-server.huggingface.co/rows?dataset=tonytan48%2FRe-DocRED&config=default&split=validation"
)


class ReDocREDAdapter(BaseDatasetAdapter):
    """Downloads and caches MIT-licensed Re-DocRED documents with entity vertices & relation triples."""

    @property
    def dataset_type(self) -> DatasetType:
        return DatasetType.REDOCRED

    def download_and_prepare(self, limit: Optional[int] = 10) -> List[BenchmarkSample]:
        return list(self.iter_samples(limit=limit))

    def iter_samples(self, limit: Optional[int] = 10) -> Generator[BenchmarkSample, None, None]:
        dataset_dir = self.cache_mgr.get_dataset_dir(self.dataset_type.value)
        target_n = limit if (limit and limit > 0) else 10
        cached = sorted(dataset_dir.glob("redocred_*.txt"))

        if len(cached) >= target_n:
            for txt_path in cached[:target_n]:
                meta_path = txt_path.with_suffix(".json")
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                yield BenchmarkSample(
                    sample_id=txt_path.stem,
                    dataset=self.dataset_type,
                    file_path=txt_path,
                    mime_type="text/plain",
                    ground_truth_entities=meta.get("entities_by_type", {}),
                    ground_truth_text=txt_path.read_text(encoding="utf-8"),
                    metadata=meta,
                )
            return

        headers = {"User-Agent": f"scryer-eval-harness/{__version__}"}
        count = 0
        offset = 0

        with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
            while count < target_n:
                req_limit = min(20, target_n - count)
                url = f"{HF_REDOCRED_ROWS_API}&offset={offset}&limit={req_limit}"
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("Re-DocRED HF API returned %s: %s", resp.status_code, resp.text[:200])
                    break
                rows = resp.json().get("rows", [])
                if not rows:
                    break
                for item in rows:
                    if count >= target_n:
                        break
                    row_idx = item.get("row_idx", offset)
                    row = item.get("row", {})
                    title = str(row.get("title") or f"Document_{row_idx}")
                    sents = row.get("sents") or []
                    prose = "\n".join(" ".join(sent) for sent in sents if sent)

                    vertex_set = row.get("vertexSet") or []
                    vertices: List[Dict[str, str]] = []
                    entities_by_type: Dict[str, List[str]] = {}
                    for v_idx, mentions in enumerate(vertex_set):
                        if not mentions:
                            continue
                        primary = mentions[0]
                        name = str(primary.get("name") or f"entity_{v_idx}")
                        etype = str(primary.get("type") or "MISC")
                        vertices.append({"index": str(v_idx), "name": name, "type": etype})
                        entities_by_type.setdefault(etype, [])
                        if name not in entities_by_type[etype]:
                            entities_by_type[etype].append(name)

                    triples: List[Dict[str, Any]] = []
                    for lbl in row.get("labels") or []:
                        h_idx = int(lbl.get("h", -1))
                        t_idx = int(lbl.get("t", -1))
                        if 0 <= h_idx < len(vertices) and 0 <= t_idx < len(vertices):
                            triples.append(
                                {
                                    "head": vertices[h_idx]["name"],
                                    "head_type": vertices[h_idx]["type"],
                                    "relation": str(lbl.get("r", "")),
                                    "tail": vertices[t_idx]["name"],
                                    "tail_type": vertices[t_idx]["type"],
                                    "evidence": list(lbl.get("evidence") or []),
                                }
                            )

                    s_id = f"redocred_{row_idx:04d}"
                    full_text = f"Title: {title}\n\n{prose}\n"
                    meta = {
                        "title": title,
                        "vertices": vertices,
                        "entities_by_type": entities_by_type,
                        "relations": triples,
                    }
                    txt_path = self.cache_mgr.store_file(
                        self.dataset_type.value, f"{s_id}.txt", full_text.encode("utf-8")
                    )
                    self.cache_mgr.store_file(
                        self.dataset_type.value,
                        f"{s_id}.json",
                        json.dumps(meta, indent=2).encode("utf-8"),
                    )
                    yield BenchmarkSample(
                        sample_id=s_id,
                        dataset=self.dataset_type,
                        file_path=txt_path,
                        mime_type="text/plain",
                        ground_truth_entities=entities_by_type,
                        ground_truth_text=full_text,
                        metadata=meta,
                    )
                    count += 1
                offset += len(rows)
