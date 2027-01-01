"""enron.py - Apache-2.0 Enron corporate email dataset adapter (snoop2head/enron_aeslc_emails)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Generator, List, Optional

import httpx

from scryer import __version__
from scryer.eval.adapters.base import BaseDatasetAdapter
from scryer.eval.contracts import BenchmarkSample, DatasetType

logger = logging.getLogger(__name__)

HF_ENRON_ROWS_API = (
    "https://datasets-server.huggingface.co/rows?dataset=snoop2head%2Fenron_aeslc_emails&config=default&split=train"
)


def _parse_aeslc_email_text(raw: str) -> tuple[str, Dict[str, Any]]:
    """Convert AESLC header/body text into RFC-822 .eml bytes text + parsed header ground truth."""
    headers: Dict[str, str] = {}
    body_lines: List[str] = []
    in_body = False
    for line in raw.splitlines():
        if not in_body:
            if line.strip().lower().startswith("body:"):
                in_body = True
                rest = line.split(":", 1)[1].strip()
                if rest:
                    body_lines.append(rest)
                continue
            m = re.match(r"^(Date|From|To|Subject|Cc):\s*(.*)$", line, flags=re.IGNORECASE)
            if m:
                headers[m.group(1).lower()] = m.group(2).strip()
                continue
            if not line.strip() and headers:
                in_body = True
                continue
        body_lines.append(line)

    eml_headers = [
        f"Date: {headers.get('date', 'Mon, 14 May 2001 12:00:00 -0700')}",
        f"From: {headers.get('from', 'unknown@enron.com')}",
        f"To: {headers.get('to', 'recipient@enron.com')}",
        f"Subject: {headers.get('subject', '(no subject)')}",
        "MIME-Version: 1.0",
        "Content-Type: text/plain; charset=utf-8",
    ]
    body_text = "\n".join(body_lines).strip()
    eml_text = "\n".join(eml_headers) + "\n\n" + body_text + "\n"
    return eml_text, {
        "sender": headers.get("from", ""),
        "recipient": headers.get("to", ""),
        "subject": headers.get("subject", ""),
        "date": headers.get("date", ""),
    }


class EnronEmailAdapter(BaseDatasetAdapter):
    """Downloads and caches real corporate Enron RFC-822 .eml files from HuggingFace."""

    @property
    def dataset_type(self) -> DatasetType:
        return DatasetType.ENRON_EMAIL

    def download_and_prepare(self, limit: Optional[int] = 10) -> List[BenchmarkSample]:
        return list(self.iter_samples(limit=limit))

    def iter_samples(self, limit: Optional[int] = 10) -> Generator[BenchmarkSample, None, None]:
        dataset_dir = self.cache_mgr.get_dataset_dir(self.dataset_type.value)
        cached = sorted(dataset_dir.glob("enron_*.eml"))
        target_n = limit if (limit and limit > 0) else 20

        if len(cached) >= target_n:
            for eml_path in cached[:target_n]:
                meta_path = eml_path.with_suffix(".json")
                gt = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                yield BenchmarkSample(
                    sample_id=eml_path.stem,
                    dataset=self.dataset_type,
                    file_path=eml_path,
                    mime_type="message/rfc822",
                    ground_truth_entities=gt,
                )
            return

        headers = {"User-Agent": f"scryer-eval-harness/{__version__}"}
        count = 0
        offset = 0
        batch_size = min(25, target_n)

        with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
            while count < target_n:
                req_limit = min(batch_size, target_n - count)
                url = f"{HF_ENRON_ROWS_API}&offset={offset}&limit={req_limit}"
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.warning("Enron HF API returned %s: %s", resp.status_code, resp.text[:200])
                    break
                rows = resp.json().get("rows", [])
                if not rows:
                    break
                for item in rows:
                    if count >= target_n:
                        break
                    row_idx = item.get("row_idx", offset)
                    raw_text = str(item.get("row", {}).get("text", "") or "")
                    if not raw_text.strip():
                        continue
                    s_id = f"enron_{row_idx:04d}"
                    eml_text, gt = _parse_aeslc_email_text(raw_text)
                    eml_path = self.cache_mgr.store_file(
                        self.dataset_type.value, f"{s_id}.eml", eml_text.encode("utf-8")
                    )
                    self.cache_mgr.store_file(
                        self.dataset_type.value,
                        f"{s_id}.json",
                        json.dumps(gt, indent=2).encode("utf-8"),
                    )
                    yield BenchmarkSample(
                        sample_id=s_id,
                        dataset=self.dataset_type,
                        file_path=eml_path,
                        mime_type="message/rfc822",
                        ground_truth_entities=gt,
                    )
                    count += 1
                offset += len(rows)
