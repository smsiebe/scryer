"""base.py - Composable NormalizerPipeline and declarative DomainProfile definitions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml
from pydantic import BaseModel, Field

from scryer.protocols import NormalizerProtocol

DOMAIN_PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


class FieldRegexRule(BaseModel):
    """Declarative regex substitution applied to specific entity fields."""

    fields: List[str] = Field(default_factory=list)
    pattern: str
    replacement: str = ""
    flags: str = ""  # subset of "ims"

    def compile_flags(self) -> int:
        val = 0
        fl = self.flags.lower()
        if "i" in fl:
            val |= re.IGNORECASE
        if "m" in fl:
            val |= re.MULTILINE
        if "s" in fl:
            val |= re.DOTALL
        return val

    def apply(self, text: str) -> str:
        return re.sub(self.pattern, self.replacement, text, flags=self.compile_flags())


class LocalityMapping(BaseModel):
    """Postcode -> canonical city/state completion rule."""

    postcode: str
    city: str
    state: str
    city_aliases: List[str] = Field(default_factory=list)


class DomainProfile(BaseModel):
    """Declarative, serializable domain-fitting profile for normalization and prompts.

    Profiles are opt-in and can be tuned iteratively by ``scryer eval-loop``
    without mutating Scryer's generic core normalizers.
    """

    name: str
    description: str = ""
    version: str = "1.0"
    prompt_guidelines: List[str] = Field(default_factory=list)
    prefix_strip_patterns: Dict[str, List[str]] = Field(default_factory=dict)
    field_rules: List[FieldRegexRule] = Field(default_factory=list)
    locality_mappings: List[LocalityMapping] = Field(default_factory=list)
    address_fields: List[str] = Field(default_factory=lambda: ["vendor_address", "address"])
    enable_arithmetic_reconciliation: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> DomainProfile:
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(raw) or {}
        else:
            data = json.loads(raw)
        return cls.model_validate(data)

    def to_file(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        if p.suffix.lower() in (".yaml", ".yml"):
            p.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        else:
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p.resolve()

    def apply_to_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply declarative profile rules to an extracted entity dictionary."""
        if not data or not isinstance(data, dict):
            return data
        res = dict(data)

        # 1. Field-scoped prefix stripping
        for field_name, patterns in self.prefix_strip_patterns.items():
            val = res.get(field_name)
            if isinstance(val, str) and val:
                cleaned = val
                for pat in patterns:
                    cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE).strip()
                res[field_name] = cleaned

        # 2. Declarative regex rules
        for rule in self.field_rules:
            target_fields = rule.fields or list(res.keys())
            for field_name in target_fields:
                val = res.get(field_name)
                if isinstance(val, str) and val:
                    res[field_name] = rule.apply(val).strip()

        # 3. Postcode/locality completion
        if self.locality_mappings:
            for field_name in self.address_fields:
                val = res.get(field_name)
                if not isinstance(val, str) or not val:
                    continue
                updated = val
                for loc in self.locality_mappings:
                    if loc.postcode in updated:
                        for alias in loc.city_aliases:
                            updated = re.sub(
                                alias,
                                loc.city,
                                updated,
                                flags=re.IGNORECASE,
                            )
                        if loc.city.upper() in updated.upper() and loc.state.upper() not in updated.upper():
                            updated = f"{updated}, {loc.state}"
                res[field_name] = updated

        return res


class FunctionNormalizer(NormalizerProtocol):
    """Wraps a plain callable into a NormalizerProtocol instance."""

    def __init__(self, fn: Callable[[Dict[str, Any]], Dict[str, Any]], name: str = "") -> None:
        self._fn = fn
        self.name = name or getattr(fn, "__name__", "normalizer")

    def normalize(
        self,
        data: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._fn(data)


class DomainProfileNormalizer(NormalizerProtocol):
    """NormalizerProtocol wrapper applying a declarative DomainProfile."""

    def __init__(self, profile: DomainProfile) -> None:
        self.profile = profile

    def normalize(
        self,
        data: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.profile.apply_to_dict(data)


class NormalizerPipeline(NormalizerProtocol):
    """Executes an ordered sequence of NormalizerProtocol stages."""

    def __init__(self, stages: Optional[Sequence[NormalizerProtocol]] = None) -> None:
        self.stages: List[NormalizerProtocol] = list(stages or [])

    def add(self, stage: NormalizerProtocol) -> NormalizerPipeline:
        self.stages.append(stage)
        return self

    def normalize(
        self,
        data: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not data or not isinstance(data, dict):
            return data
        current = dict(data)
        for stage in self.stages:
            current = stage.normalize(current, context=context)
        return current


class NormalizerRegistry:
    """Registry mapping profile names to DomainProfile loaders or instances."""

    def __init__(self) -> None:
        self._profiles: Dict[str, DomainProfile] = {}

    def register(self, profile: DomainProfile) -> None:
        self._profiles[profile.name] = profile

    def get(self, name_or_path: str | Path | DomainProfile) -> DomainProfile:
        if isinstance(name_or_path, DomainProfile):
            return name_or_path
        key = str(name_or_path).strip()
        if key in self._profiles:
            return self._profiles[key]
        candidate = Path(key)
        if candidate.exists() and candidate.is_file():
            return DomainProfile.from_file(candidate)
        return load_domain_profile(key)

    def list_names(self) -> List[str]:
        names = set(self._profiles.keys())
        names.update(p["name"] for p in list_domain_profiles())
        return sorted(names)


def list_domain_profiles() -> List[Dict[str, Any]]:
    """List bundled opt-in DomainProfile YAML files."""
    if not DOMAIN_PROFILES_DIR.exists():
        return []
    out: List[Dict[str, Any]] = []
    for path in sorted(DOMAIN_PROFILES_DIR.glob("*.yaml")):
        try:
            prof = DomainProfile.from_file(path)
            out.append(
                {
                    "name": prof.name,
                    "path": str(path),
                    "description": prof.description,
                    "version": prof.version,
                    "rule_count": len(prof.field_rules),
                    "locality_count": len(prof.locality_mappings),
                }
            )
        except Exception:
            continue
    return out


def load_domain_profile(name_or_path: str | Path) -> DomainProfile:
    """Load an opt-in DomainProfile by bundled name or explicit file path."""
    candidate = Path(name_or_path)
    if candidate.exists() and candidate.is_file():
        return DomainProfile.from_file(candidate)
    clean = str(name_or_path).strip()
    target = DOMAIN_PROFILES_DIR / (clean if clean.endswith((".yaml", ".yml", ".json")) else f"{clean}.yaml")
    if target.exists():
        return DomainProfile.from_file(target)
    available = ", ".join(p["name"] for p in list_domain_profiles())
    raise FileNotFoundError(
        f"DomainProfile '{name_or_path}' not found. Bundled profiles: {available}"
    )


def resolve_normalizer_pipeline(
    domain_profile: Any = None,
    normalizer_pipeline: Optional[NormalizerPipeline] = None,
) -> Tuple[NormalizerPipeline, List[str]]:
    """Build the effective NormalizerPipeline (generic core + optional DomainProfile)."""
    from scryer.normalizers.generic import canonicalize_extracted_entities

    if normalizer_pipeline is not None:
        return normalizer_pipeline, []

    stages: List[NormalizerProtocol] = [
        FunctionNormalizer(canonicalize_extracted_entities, name="generic_core"),
    ]
    extra_guidelines: List[str] = []

    if domain_profile is not None:
        profile = (
            domain_profile
            if isinstance(domain_profile, DomainProfile)
            else load_domain_profile(domain_profile)
        )
        stages.insert(0, DomainProfileNormalizer(profile))
        extra_guidelines.extend(profile.prompt_guidelines)

    return NormalizerPipeline(stages), extra_guidelines
