"""scryer.normalizers - Generic deterministic normalizers & pluggable DomainProfile pipelines."""

from scryer.normalizers.base import (
    DOMAIN_PROFILES_DIR,
    DomainProfile,
    DomainProfileNormalizer,
    FieldRegexRule,
    FunctionNormalizer,
    LocalityMapping,
    NormalizerPipeline,
    NormalizerRegistry,
    list_domain_profiles,
    load_domain_profile,
    resolve_normalizer_pipeline,
)
from scryer.normalizers.generic import (
    canonicalize_extracted_entities,
    clean_extracted_address,
    clean_extracted_date,
    clean_extracted_total,
    clean_vendor_name,
    clean_whitespace,
    parse_date_flexible,
    reconcile_receipt_totals,
)

__all__ = [
    "DOMAIN_PROFILES_DIR",
    "DomainProfile",
    "DomainProfileNormalizer",
    "FieldRegexRule",
    "FunctionNormalizer",
    "LocalityMapping",
    "NormalizerPipeline",
    "NormalizerRegistry",
    "canonicalize_extracted_entities",
    "clean_extracted_address",
    "clean_extracted_date",
    "clean_extracted_total",
    "clean_vendor_name",
    "clean_whitespace",
    "list_domain_profiles",
    "load_domain_profile",
    "parse_date_flexible",
    "reconcile_receipt_totals",
    "resolve_normalizer_pipeline",
]
