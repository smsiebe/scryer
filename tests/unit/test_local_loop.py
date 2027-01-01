"""test_local_loop.py - Unit tests for generalized profile-scoped optimization loop."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from scryer.eval.local_loop import LocalOptimizationLoop, LocalPhiLoopOrchestrator
from scryer.normalizers import DomainProfile


def test_orchestrator_initialization(tmp_path: Path):
    orch = LocalPhiLoopOrchestrator(
        repo_root=tmp_path,
        cache_dir=str(tmp_path / "cache"),
        significance_threshold=0.01,
    )
    assert isinstance(orch, LocalOptimizationLoop)
    assert orch.repo_root == tmp_path
    assert orch.significance_threshold == 0.01
    assert orch.model_name == "qwen2.5-coder:7b"


def test_apply_proposal_to_domain_profile():
    prof = DomainProfile(name="test_prof")
    p1 = LocalOptimizationLoop.apply_proposal_to_profile(
        prof,
        {
            "rule_type": "field_rule",
            "fields": ["vendor_name"],
            "pattern": "CO\\.$",
            "replacement": "COMPANY",
            "flags": "i",
        },
    )
    assert len(prof.field_rules) == 0  # original is immutable
    assert len(p1.field_rules) == 1
    assert p1.apply_to_dict({"vendor_name": "Acme CO."})["vendor_name"] == "Acme COMPANY"

    p2 = LocalOptimizationLoop.apply_proposal_to_profile(
        p1,
        {
            "rule_type": "locality",
            "postcode": "90210",
            "city": "Beverly Hills",
            "state": "CA",
        },
    )
    assert "CA" in p2.apply_to_dict({"vendor_address": "123 Rodeo Dr 90210 Beverly Hills"})["vendor_address"]

    p3 = LocalOptimizationLoop.apply_proposal_to_profile(
        p2,
        {"rule_type": "prompt_guideline", "guideline": "Always extract ISO dates."},
    )
    assert "Always extract ISO dates." in p3.prompt_guidelines


@patch("httpx.post")
def test_call_model_chat_success(mock_post, tmp_path: Path):
    orch = LocalOptimizationLoop(repo_root=tmp_path)
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "message": {
            "content": json.dumps(
                {
                    "analysis": "Missing suffix normalization",
                    "hypothesis": "Normalize Co. to Company",
                    "rule_type": "field_rule",
                    "fields": ["vendor_name"],
                    "pattern": "Co\\.$",
                    "replacement": "Company",
                    "flags": "i",
                }
            )
        }
    }
    mock_resp.raise_for_status = MagicMock()
    mock_post.return_value = mock_resp

    res = orch._call_model_chat("Test prompt")
    assert res["rule_type"] == "field_rule"
    assert res["hypothesis"] == "Normalize Co. to Company"


def test_generate_markdown_report(tmp_path: Path):
    orch = LocalOptimizationLoop(repo_root=tmp_path)
    orch.ledger.append(
        {
            "iteration": 1,
            "rule_type": "field_rule",
            "hypothesis": "Normalize suffix",
            "accepted": True,
            "delta_em": 0.05,
            "delta_f1": 0.05,
        }
    )
    orch.ledger.append(
        {
            "iteration": 2,
            "rule_type": "prompt_guideline",
            "hypothesis": "Insignificant change",
            "accepted": False,
            "delta_em": 0.0,
            "delta_f1": 0.001,
        }
    )

    report = orch._generate_markdown_report(
        dataset_name="sroie",
        profile_name="tuned_sroie",
        initial_em=0.50,
        initial_f1=0.52,
        final_em=0.55,
        final_f1=0.57,
        total_iterations=2,
    )
    assert "# Profile-Scoped Optimization Report: SROIE (tuned_sroie)" in report
    assert "Accepted" in report
    assert "Reverted" in report
    assert "+0.0500" in report
