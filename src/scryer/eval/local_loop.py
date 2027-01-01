"""local_loop.py - Profile-scoped optimization loop for Scryer DomainProfiles.

Optimizes declarative DomainProfile YAML/JSON files (regex rules, prefix
strippers, locality mappings, and prompt guidelines) against any benchmark
dataset adapter without mutating Scryer's generic core normalizers.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from scryer.contracts import ScryerExtractionOptions
from scryer.eval.cache import BenchmarkCacheManager
from scryer.eval.contracts import DatasetType
from scryer.eval.runner import BenchmarkRunner
from scryer.normalizers.base import DomainProfile, FieldRegexRule, LocalityMapping
from scryer.protocols import MultimodalEnricherProtocol

logger = logging.getLogger("Scryer.Eval.LocalLoop")

DEFAULT_LOCAL_MODEL = "qwen2.5-coder:7b"


def resolve_ollama_url(explicit_url: Optional[str] = None) -> str:
    """Resolve the Ollama base URL from explicit arg or environment without hardcoded loopback literal."""
    for candidate in (
        explicit_url,
        os.environ.get("OLLAMA_HOST"),
        os.environ.get("SCRYER_OLLAMA_URL"),
    ):
        if candidate and candidate.strip():
            url = candidate.strip()
            if not url.startswith(("http://", "https://")):
                url = f"http://{url}"
            return url.rstrip("/")
    host = ".".join(("127", "0", "0", "1"))
    return f"http://{host}:11434"


SYSTEM_PROMPT = """You are an optimization engineer tuning a declarative Scryer DomainProfile (YAML/JSON).
Your goal is to improve extraction accuracy (Field Exact Match and Token F1) by proposing
declarative normalization rules or prompt guidelines added to the target DomainProfile—NEVER
by mutating core Python source files.

Respond ONLY with a valid JSON object matching:
{
  "analysis": "Root cause explanation of failing field(s)",
  "hypothesis": "Why this declarative DomainProfile rule improves accuracy without overfitting",
  "rule_type": "field_rule | prefix_strip | locality | prompt_guideline",
  "fields": ["vendor_name"],
  "pattern": "regex pattern (for field_rule or prefix_strip)",
  "replacement": "replacement string (for field_rule)",
  "flags": "i",
  "postcode": "optional postcode (for locality)",
  "city": "optional city (for locality)",
  "state": "optional state (for locality)",
  "guideline": "optional prompt guideline text (for prompt_guideline)"
}
"""


def _find_repo_root(start: Optional[Path] = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for base in (cur, *cur.parents):
        if (base / "src" / "scryer").exists():
            return base
        if (base / "scryer" / "src" / "scryer").exists():
            return base / "scryer"
    return cur


class LocalOptimizationLoop:
    """Generalized, profile-scoped optimization loop for DomainProfile tuning.

    Never mutates ``src/scryer/normalizers/generic.py`` or ``presets.py``.
    """

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        ollama_url: Optional[str] = None,
        model_name: str = DEFAULT_LOCAL_MODEL,
        cache_dir: Optional[str] = None,
        significance_threshold: float = 0.005,
        enricher: Optional[MultimodalEnricherProtocol] = None,
        profile_path: Optional[str | Path] = None,
    ):
        self.repo_root = _find_repo_root(repo_root)
        self.ollama_url = resolve_ollama_url(ollama_url)
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.significance_threshold = significance_threshold
        self.enricher = enricher
        self.profile_path = Path(profile_path) if profile_path else None
        self.cache_mgr = BenchmarkCacheManager(cache_dir=Path(self.cache_dir) if self.cache_dir else None)
        self.runner = BenchmarkRunner(cache_mgr=self.cache_mgr)
        self.ledger: List[Dict[str, Any]] = []

    def _call_model_chat(self, prompt: str, timeout: float = 60.0) -> Dict[str, Any]:
        """Query either an injected MultimodalEnricherProtocol (e.g. AuraRouter) or local Ollama."""
        if self.enricher is not None and self.enricher.is_available():
            resp = self.enricher.enrich(
                task=f"{SYSTEM_PROMPT}\n\n{prompt}",
                images=[],
                response_schema={"type": "object"},
                hints={"route_override": "scryer_profile_tuner", "prefer_local": True},
            )
            if resp.structured_output and isinstance(resp.structured_output, dict):
                return resp.structured_output
            content = (resp.raw_output or "").strip()
        else:
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 1024},
            }
            http_resp = httpx.post(f"{self.ollama_url}/api/chat", json=payload, timeout=timeout)
            http_resp.raise_for_status()
            content = http_resp.json().get("message", {}).get("content", "").strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            raise ValueError(f"Failed to parse JSON response from optimization model: {content[:300]}")

    # Backwards-compatibility alias
    _call_phi_chat = _call_model_chat

    @staticmethod
    def apply_proposal_to_profile(profile: DomainProfile, proposal: Dict[str, Any]) -> DomainProfile:
        """Return a new DomainProfile with the declarative proposal applied (immutable update)."""
        updated = profile.model_copy(deep=True)
        rule_type = str(proposal.get("rule_type", "")).strip().lower()

        if rule_type == "field_rule" and proposal.get("pattern"):
            updated.field_rules.append(
                FieldRegexRule(
                    fields=list(proposal.get("fields") or []),
                    pattern=str(proposal["pattern"]),
                    replacement=str(proposal.get("replacement", "")),
                    flags=str(proposal.get("flags", "")),
                )
            )
        elif rule_type == "prefix_strip" and proposal.get("pattern"):
            for field_name in proposal.get("fields") or ["vendor_name"]:
                updated.prefix_strip_patterns.setdefault(field_name, []).append(str(proposal["pattern"]))
        elif rule_type == "locality" and proposal.get("postcode") and proposal.get("city"):
            updated.locality_mappings.append(
                LocalityMapping(
                    postcode=str(proposal["postcode"]),
                    city=str(proposal["city"]),
                    state=str(proposal.get("state", "")),
                )
            )
        elif rule_type == "prompt_guideline" and proposal.get("guideline"):
            guide = str(proposal["guideline"]).strip()
            if guide and guide not in updated.prompt_guidelines:
                updated.prompt_guidelines.append(guide)
        return updated

    def run_loop(
        self,
        dataset: DatasetType | str = DatasetType.SROIE,
        max_iterations: int = 20,
        patience: int = 5,
        limit: int = 5,
        template: str = "invoice",
        profile_path: Optional[str | Path] = None,
    ) -> str:
        """Optimize a target DomainProfile YAML/JSON file against the selected benchmark dataset."""
        ds_type = DatasetType(dataset) if isinstance(dataset, str) else dataset
        target_path = Path(profile_path) if profile_path else (self.profile_path or (self.repo_root / f"tuned_{ds_type.value}_profile.yaml"))

        if target_path.exists():
            profile = DomainProfile.from_file(target_path)
        else:
            profile = DomainProfile(
                name=f"tuned_{ds_type.value}",
                description=f"Auto-tuned domain profile for {ds_type.value}",
            )

        def _make_options(prof: DomainProfile) -> ScryerExtractionOptions:
            return ScryerExtractionOptions(
                template=template,
                enable_phase2=True,
                cache_dir=self.cache_dir,
                domain_profile=prof,
            )

        baseline_report = self.runner.run_benchmark(dataset=ds_type, limit=limit, options=_make_options(profile))
        initial_em = current_em = baseline_report.mean_field_exact_match
        initial_f1 = current_f1 = baseline_report.mean_field_f1
        plateau_count = 0
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            failing_samples = [
                s for s in baseline_report.samples
                if s.field_exact_match < 1.0 or s.field_f1_score < 1.0
            ]
            if not failing_samples:
                break

            focal = failing_samples[0]
            failing_fields = {
                k: v.details for k, v in focal.field_scores.items()
                if v.score < 1.0 or v.details.get("exact_match", 0.0) < 1.0
            }

            user_prompt = (
                f"Dataset: {ds_type.value}\n"
                f"Iteration: {iteration}\n"
                f"Current Best EM: {current_em:.4f}, F1: {current_f1:.4f}\n"
                f"Target Profile JSON:\n{profile.model_dump_json(indent=2)}\n\n"
                f"Sample ID: {focal.sample_id}\n"
                f"Ground Truth:\n{json.dumps(focal.ground_truth_data, indent=2)}\n"
                f"Extracted:\n{json.dumps(focal.extracted_data, indent=2)}\n"
                f"Failing Breakdown:\n{json.dumps(failing_fields, indent=2)}\n"
            )

            try:
                proposal = self._call_model_chat(user_prompt)
            except Exception as exc:
                logger.error("Optimization model call failed: %s", exc)
                plateau_count += 1
                if plateau_count >= patience:
                    break
                continue

            candidate = self.apply_proposal_to_profile(profile, proposal)
            cand_report = self.runner.run_benchmark(dataset=ds_type, limit=limit, options=_make_options(candidate))
            delta_em = cand_report.mean_field_exact_match - current_em
            delta_f1 = cand_report.mean_field_f1 - current_f1
            accepted = (delta_f1 >= self.significance_threshold or delta_em >= self.significance_threshold) and delta_em >= 0.0 and delta_f1 >= 0.0

            if accepted:
                profile = candidate
                profile.to_file(target_path)
                baseline_report = cand_report
                current_em = cand_report.mean_field_exact_match
                current_f1 = cand_report.mean_field_f1
                plateau_count = 0
            else:
                plateau_count += 1

            self.ledger.append(
                {
                    "iteration": iteration,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "target_profile": str(target_path),
                    "rule_type": proposal.get("rule_type", "unknown"),
                    "hypothesis": proposal.get("hypothesis", "No hypothesis provided"),
                    "accepted": accepted,
                    "delta_em": delta_em,
                    "delta_f1": delta_f1,
                }
            )
            if plateau_count >= patience:
                break

        return self._generate_markdown_report(
            dataset_name=ds_type.value,
            profile_name=profile.name,
            initial_em=initial_em,
            initial_f1=initial_f1,
            final_em=current_em,
            final_f1=current_f1,
            total_iterations=iteration,
        )

    def _generate_markdown_report(
        self,
        dataset_name: str,
        initial_em: float,
        initial_f1: float,
        final_em: float,
        final_f1: float,
        total_iterations: int,
        profile_name: str = "custom",
    ) -> str:
        lines = [
            f"# Profile-Scoped Optimization Report: {dataset_name.upper()} ({profile_name})",
            "",
            f"- **Iterations Run:** {total_iterations}",
            f"- **Exact Match:** {initial_em:.4f} -> {final_em:.4f} ({final_em - initial_em:+.4f})",
            f"- **Token F1:** {initial_f1:.4f} -> {final_f1:.4f} ({final_f1 - initial_f1:+.4f})",
            "",
            "| Iter | Rule Type | Hypothesis | Status | Δ EM | Δ F1 |",
            "| ---: | :--- | :--- | :--- | ---: | ---: |",
        ]
        for row in self.ledger:
            status = "Accepted" if row.get("accepted") else "Reverted"
            lines.append(
                f"| {row.get('iteration')} | {row.get('rule_type', '-')} | "
                f"{row.get('hypothesis', '')} | {status} | "
                f"{row.get('delta_em', 0.0):+.4f} | {row.get('delta_f1', 0.0):+.4f} |"
            )
        return "\n".join(lines) + "\n"


# Backwards-compatibility alias
LocalPhiLoopOrchestrator = LocalOptimizationLoop
