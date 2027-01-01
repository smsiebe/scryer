"""profiles.py - Packaged AuraRouter routing profile discovery, export, and merge utilities."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


def list_routing_profiles() -> List[Dict[str, Any]]:
    """List packaged AuraRouter routing profiles bundled with Scryer."""
    if not PROFILES_DIR.exists():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(PROFILES_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        items.append(
            {
                "name": path.stem,
                "path": str(path),
                "models": sorted((data.get("models") or {}).keys()),
                "roles": sorted((data.get("roles") or {}).keys()),
            }
        )
    return items


def get_routing_profile_path(name_or_path: str | Path) -> Path:
    """Resolve a packaged profile name or external YAML file path."""
    candidate = Path(name_or_path)
    if candidate.exists() and candidate.is_file():
        return candidate.resolve()

    clean = str(name_or_path).strip()
    if clean.endswith((".yaml", ".yml")):
        profile_path = PROFILES_DIR / clean
    else:
        profile_path = PROFILES_DIR / f"{clean}.yaml"
    if profile_path.exists():
        return profile_path.resolve()

    available = ", ".join(p["name"] for p in list_routing_profiles())
    raise FileNotFoundError(
        f"Routing profile '{name_or_path}' not found. Packaged profiles: {available}"
    )


def load_routing_profile(name_or_path: str | Path) -> Dict[str, Any]:
    """Load and parse a packaged or external AuraRouter routing profile YAML."""
    path = get_routing_profile_path(name_or_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Routing profile '{path}' must be a YAML mapping.")
    return data


def export_routing_profile(name_or_path: str | Path, dest_path: str | Path) -> Path:
    """Copy a packaged routing profile YAML to a caller-chosen destination."""
    src = get_routing_profile_path(name_or_path)
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest.resolve()


def merge_routing_profile(
    name_or_path: str | Path,
    target_config_path: str | Path,
    *,
    overwrite: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Merge a Scryer routing profile into an existing or new AuraRouter auraconfig.yaml.

    Preserves existing models and roles unless ``overwrite=True``.
    Returns ``(resolved_target_path, summary_dict)``.
    """
    profile_data = load_routing_profile(name_or_path)
    target = Path(target_config_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():
        existing = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if not isinstance(existing, dict):
            raise ValueError(f"Existing config '{target}' must be a YAML mapping.")
    else:
        existing = {}

    existing.setdefault("models", {})
    existing.setdefault("roles", {})

    added_models: List[str] = []
    skipped_models: List[str] = []
    for model_id, model_cfg in (profile_data.get("models") or {}).items():
        if model_id in existing["models"] and not overwrite:
            skipped_models.append(model_id)
            continue
        existing["models"][model_id] = model_cfg
        added_models.append(model_id)

    added_roles: List[str] = []
    skipped_roles: List[str] = []
    for role_name, chain in (profile_data.get("roles") or {}).items():
        if role_name in existing["roles"] and not overwrite:
            skipped_roles.append(role_name)
            continue
        existing["roles"][role_name] = list(chain)
        added_roles.append(role_name)

    target.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")

    # Best-effort validation against installed aurarouter schema
    validation_warnings: List[str] = []
    validation_errors: List[str] = []
    try:
        from aurarouter.routing_schema import validate_v2_routing_config

        res = validate_v2_routing_config(existing)
        validation_warnings = list(res.warnings)
        validation_errors = list(res.errors)
    except Exception:
        pass

    return target.resolve(), {
        "profile": str(name_or_path),
        "target": str(target.resolve()),
        "added_models": added_models,
        "skipped_models": skipped_models,
        "added_roles": added_roles,
        "skipped_roles": skipped_roles,
        "validation_warnings": validation_warnings,
        "validation_errors": validation_errors,
    }


def resolve_default_aurarouter_config_path() -> Optional[Path]:
    """Return the default AuraRouter config path if present on disk."""
    import os

    env_path = os.environ.get("AURACORE_ROUTER_CONFIG")
    if env_path and Path(env_path).exists():
        return Path(env_path).resolve()
    home_cfg = Path.home() / ".auracore" / "aurarouter" / "auraconfig.yaml"
    if home_cfg.exists():
        return home_cfg.resolve()
    return None
