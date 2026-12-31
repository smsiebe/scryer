"""generic.py - Domain-agnostic deterministic post-extraction normalizers.

Contains only universal, cross-domain cleanup and arithmetic reconciliation.
Region- or benchmark-specific rules belong in opt-in DomainProfile YAML files
under ``scryer/normalizers/profiles/`` or caller-provided profiles.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

# Generic registered company suffix patterns (international)
_COMPANY_SUFFIXES = [
    r"SDN\.?\s*BHD\.?",
    r"BHD\.?",
    r"ENTERPRISE",
    r"HOLDINGS",
    r"CORPORATION",
    r"CORP\.?",
    r"LTD\.?",
    r"LIMITED",
    r"INC\.?",
    r"INCORPORATED",
    r"LLC",
    r"PTE\.?\s*LTD\.?",
    r"GMBH",
    r"S\.?R\.?O\.?",
    r"CO\.?",
]

# Generic role/label prefixes (no dataset-specific personal names)
_GENERIC_OPERATOR_PREFIXES = [
    r"^cashier\s*[:#-]?\s*[\w\s]+?\s+(?=[A-Z0-9])",
    r"^clerk\s*[:#-]?\s*[\w\s]+?\s+(?=[A-Z0-9])",
    r"^operator\s*[:#-]?\s*[\w\s]+?\s+(?=[A-Z0-9])",
    r"^served\s+by\s*[:#-]?\s*[\w\s]+?\s+(?=[A-Z0-9])",
]


def clean_whitespace(val: Any) -> Optional[str]:
    """Collapse repeated whitespace and strip surrounding quotes."""
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip().strip('",\'')
    if not s or s.lower() in ("none", "null", "n/a", "not visible"):
        return None
    return s


def clean_extracted_date(val: Any) -> Optional[str]:
    """Clean and isolate a calendar date string, stripping timestamps or register codes."""
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "not visible", "n/a"):
        return None

    s = re.sub(r"^(?:date|transaction\s*date|invoice\s*date)\s*[:#-]?\s*", "", s, flags=re.IGNORECASE)

    date_match = re.search(
        r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
        s,
    )
    if date_match:
        return date_match.group(1)

    month_match = re.search(
        r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b",
        s,
        flags=re.IGNORECASE,
    )
    if month_match:
        return month_match.group(1)

    return s.split()[0] if s.split() else s


def clean_vendor_name(val: Any) -> Optional[str]:
    """Clean vendor/company name using generic label and capitalization rules only."""
    if val is None:
        return None
    s = str(val).strip().strip('",\'')
    if not s or s.lower() in ("none", "null", "n/a"):
        return None

    for pat in _GENERIC_OPERATOR_PREFIXES:
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()

    # Strip leading lowercase operator tokens preceding an ALL-CAPS company name
    caps_match = re.search(r"^(?:[a-z]{2,12}\s+){1,4}([A-Z0-9][A-Z0-9\s.,&()'-]{4,})$", s)
    if caps_match:
        company_candidate = caps_match.group(1).strip()
        if any(re.search(sfx, company_candidate, re.IGNORECASE) for sfx in _COMPANY_SUFFIXES) or len(company_candidate) >= 8:
            s = company_candidate

    return s.strip()


def clean_extracted_address(val: Any) -> Optional[str]:
    """Clean generic address labels and whitespace without region-specific assumptions."""
    if val is None:
        return None
    s = str(val).strip().strip('",\'')
    if not s or s.lower() in ("none", "null", "n/a"):
        return None

    s = re.sub(r"^(?:address|location|store\s*address)\s*[:#-]?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_extracted_total(val: Any) -> Optional[float]:
    """Clean and parse numeric currency amounts into a float."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    s = re.sub(r"^(?:RM|MYR|USD|EUR|GBP|SGD|CAD|AUD|JPY|INR|\$|€|£|¥)\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^(?:total|total\s*amount|amount|grand\s*total|net)\s*[:#-]?\s*", "", s, flags=re.IGNORECASE)
    s = s.replace(",", "").strip()
    match = re.search(r"[-+]?\d*\.?\d+", s)
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None


def parse_date_flexible(date_str: str) -> Optional[Tuple[int, int, int]]:
    """Parse common calendar date formats into ``(year, month, day)``."""
    if not date_str or not isinstance(date_str, str):
        return None
    s = date_str.strip()
    formats = [
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y-%m-%d",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%Y",
        "%d.%m.%y",
        "%Y/%m/%d",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(s, fmt)
            year = dt.year + 2000 if dt.year < 100 else dt.year
            return (year, dt.month, dt.day)
        except ValueError:
            pass
    return None


def reconcile_receipt_totals(data: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically reconcile ``total_amount`` using cash/change and line item math."""
    if not isinstance(data, dict):
        return data

    total = data.get("total_amount")
    cash = data.get("cash_tendered")
    change = data.get("change_amount")
    discount = data.get("discount_amount") or 0.0

    # 1. Cash - Change reconciliation
    if cash is not None and change is not None:
        try:
            c_val = float(cash)
            ch_val = float(change)
            computed_net = round(c_val - ch_val, 2)
            if computed_net > 0:
                if total is None or abs(float(total) - computed_net) > 0.05:
                    data["total_amount"] = computed_net
                    return data
        except (ValueError, TypeError):
            pass

    # 2. Line items sum minus discount
    items = data.get("line_items")
    if isinstance(items, list) and items:
        valid_amounts = []
        for item in items:
            if isinstance(item, dict):
                amt = None
                for key in ("amount", "unit_price"):
                    if key in item and item[key] is not None:
                        try:
                            amt = float(item[key])
                            break
                        except (ValueError, TypeError):
                            pass
                if amt is not None:
                    valid_amounts.append(amt)
        if valid_amounts:
            try:
                items_sum = round(sum(valid_amounts) - float(discount), 2)
                if items_sum > 0:
                    if total is None or total == 0:
                        data["total_amount"] = items_sum
                    elif (
                        float(total) > items_sum
                        and (
                            float(total) in (10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
                            or float(total) - items_sum > 5.0
                        )
                    ):
                        data["total_amount"] = items_sum
            except (ValueError, TypeError):
                pass

    return data


def canonicalize_extracted_entities(data: Dict[str, Any]) -> Dict[str, Any]:
    """Apply generic, domain-agnostic normalizers to a structured extraction dict."""
    if not data or not isinstance(data, dict):
        return data

    res = dict(data)

    for key in ("vendor_name", "company"):
        if key in res and res[key]:
            res[key] = clean_vendor_name(res[key])

    for key in ("invoice_date", "date"):
        if key in res and res[key]:
            res[key] = clean_extracted_date(res[key])

    for key in ("vendor_address", "address"):
        if key in res and res[key]:
            res[key] = clean_extracted_address(res[key])

    for key in ("total_amount", "total", "amount_due", "grand_total"):
        if key in res and res[key] is not None:
            cleaned_tot = clean_extracted_total(res[key])
            if cleaned_tot is not None:
                res[key] = cleaned_tot

    res = reconcile_receipt_totals(res)
    return res
