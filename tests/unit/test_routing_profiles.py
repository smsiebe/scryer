"""test_routing_profiles.py - Tests for packaged AuraRouter routing profiles & MultimodalEnricherProtocol."""

from __future__ import annotations

from pathlib import Path
import yaml

from scryer.contracts import EnrichmentResponse, ScryerExtractionOptions
from scryer.extractor import ScryerExtractor
from scryer.protocols import MultimodalEnricherProtocol
from scryer.routing import (
    AuraRouterEnricher,
    export_routing_profile,
    list_routing_profiles,
    load_routing_profile,
    merge_routing_profile,
)


def test_packaged_routing_profiles_present_and_valid():
    profiles = list_routing_profiles()
    names = {p["name"] for p in profiles}
    assert {"local_openweight", "free_tier_cloud", "hybrid_sovereign"}.issubset(names)

    for name in ("local_openweight", "free_tier_cloud", "hybrid_sovereign"):
        data = load_routing_profile(name)
        assert isinstance(data.get("models"), dict) and data["models"]
        assert isinstance(data.get("roles"), dict) and data["roles"]
        assert "vision_ocr" in data["roles"]
        assert "vision_extraction" in data["roles"]


def test_export_and_merge_routing_profile(tmp_path: Path):
    exported = export_routing_profile("local_openweight", tmp_path / "exported.yaml")
    assert exported.exists()

    target_cfg = tmp_path / "auraconfig.yaml"
    target_cfg.write_text(
        yaml.safe_dump(
            {
                "models": {"existing_model": {"provider": "ollama", "model_name": "phi4"}},
                "roles": {"vision_ocr": ["existing_model"]},
            }
        ),
        encoding="utf-8",
    )

    _, summary = merge_routing_profile("local_openweight", target_cfg, overwrite=False)
    assert "vision_ocr" in summary["skipped_roles"]
    assert "scryer_profile_tuner" in summary["added_roles"]
    merged = yaml.safe_load(target_cfg.read_text(encoding="utf-8"))
    assert merged["roles"]["vision_ocr"] == ["existing_model"]
    assert "scryer_local_vlm" in merged["models"]

    _, summary_ow = merge_routing_profile("local_openweight", target_cfg, overwrite=True)
    assert "vision_ocr" in summary_ow["added_roles"]


def test_aurarouter_enricher_implements_protocol():
    enricher = AuraRouterEnricher(routing_profile="local_openweight")
    assert isinstance(enricher, MultimodalEnricherProtocol)
    assert enricher.config_path is not None
    assert enricher.config_path.endswith("local_openweight.yaml")


def test_extractor_with_custom_enricher_protocol():
    class StubEnricher:
        def is_available(self) -> bool:
            return True

        def enrich(self, task, images, response_schema=None, context=None, hints=None):
            return EnrichmentResponse(
                raw_output='{"vendor_name": "Acme", "total_amount": 42.5}',
                structured_output={"vendor_name": "Acme", "total_amount": 42.5},
                intent="GENERAL",
                model_id="stub-model",
                success=True,
            )

    extractor = ScryerExtractor(enricher=StubEnricher())
    res = extractor.extract(
        b"Invoice Acme Total 42.50",
        filename="inv.txt",
        options=ScryerExtractionOptions(force_phase2=True, template={"type": "object"}),
    )
    assert res.structured_data["vendor_name"] == "Acme"
    assert res.structured_data["total_amount"] == 42.5
    assert res.route_telemetry["model_id"] == "stub-model"
