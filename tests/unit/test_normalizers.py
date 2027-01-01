"""test_normalizers.py - Unit tests for generic normalizers and opt-in DomainProfiles."""

from __future__ import annotations

from pathlib import Path

from scryer.normalizers import (
    DomainProfile,
    NormalizerPipeline,
    canonicalize_extracted_entities,
    clean_extracted_address,
    clean_extracted_date,
    clean_extracted_total,
    clean_vendor_name,
    list_domain_profiles,
    load_domain_profile,
    parse_date_flexible,
    reconcile_receipt_totals,
    resolve_normalizer_pipeline,
)


def test_clean_extracted_date():
    assert clean_extracted_date("25/12/2018 8:13:39 PM") == "25/12/2018"
    assert clean_extracted_date("18-11-18 13:58 SH01 2153") == "18-11-18"
    assert clean_extracted_date("Date: 12-01-2019") == "12-01-2019"
    assert clean_extracted_date("Transaction Date: 19/10/2018") == "19/10/2018"
    assert clean_extracted_date(None) is None
    assert clean_extracted_date("Not visible") is None


def test_clean_vendor_name_is_generic():
    assert clean_vendor_name("Cashier: 01 MR D.I.Y. (JOHOR) SDN BHD") == "MR D.I.Y. (JOHOR) SDN BHD"
    assert clean_vendor_name("Clerk: Sarah INDAH GIFT & HOME DECO") == "INDAH GIFT & HOME DECO"
    assert clean_vendor_name("YONGFATT ENTERPRISE") == "YONGFATT ENTERPRISE"
    # Generic core does NOT hardcode SROIE-specific store numbers or names
    assert clean_vendor_name("1950 Acme Corp") == "1950 Acme Corp"
    assert clean_vendor_name(None) is None


def test_clean_extracted_address_is_generic():
    assert clean_extracted_address("Address: 27, Main Street\n12345 Metropolis") == "27, Main Street 12345 Metropolis"
    assert clean_extracted_address("Store Address: NO 122.124. Oak Ave") == "NO 122.124. Oak Ave"
    # Generic core does NOT append region-specific states
    assert clean_extracted_address("43300 SERI KEMBANG") == "43300 SERI KEMBANG"
    assert clean_extracted_address(None) is None


def test_opt_in_domain_profile_malaysia(tmp_path: Path):
    names = [p["name"] for p in list_domain_profiles()]
    assert "receipts_malaysia" in names

    profile = load_domain_profile("receipts_malaysia")
    pipeline, guidelines = resolve_normalizer_pipeline(domain_profile=profile)
    assert guidelines

    cleaned = pipeline.normalize(
        {
            "vendor_name": "1950 PERNIAAGAN ABC",
            "vendor_address": "10T 12 JLN SAGU 43300 SERI KEMBANG",
            "invoice_date": "25/12/2018 8:13:39 PM",
            "total_amount": "RM 12.50",
        }
    )
    assert cleaned["vendor_name"] == "PERNIAGAAN ABC"
    assert "LOT 12 JALAN SAGU 43300 SERI KEMBANGAN" in cleaned["vendor_address"]
    assert "SELANGOR" in cleaned["vendor_address"]
    assert cleaned["invoice_date"] == "25/12/2018"
    assert cleaned["total_amount"] == 12.50

    # Verify round-trip YAML serialization
    out_file = tmp_path / "custom.yaml"
    profile.to_file(out_file)
    reloaded = DomainProfile.from_file(out_file)
    assert reloaded.name == profile.name
    assert isinstance(pipeline, NormalizerPipeline)


def test_parse_date_flexible():
    assert parse_date_flexible("25/12/2018") == (2018, 12, 25)
    assert parse_date_flexible("12-01-19") == (2019, 1, 12)
    assert parse_date_flexible("2019-01-12") == (2019, 1, 12)
    assert parse_date_flexible("invalid") is None


def test_canonicalize_extracted_entities():
    raw = {
        "vendor_name": "alice BOOK TA.K (TAMAN DAYA) SDN BHD",
        "invoice_date": "25/12/2018 8:13:39 PM",
        "vendor_address": "Address: NO. 55 JALAN SAGU",
        "total_amount": 9.0,
    }
    cleaned = canonicalize_extracted_entities(raw)
    assert cleaned["vendor_name"] == "BOOK TA.K (TAMAN DAYA) SDN BHD"
    assert cleaned["invoice_date"] == "25/12/2018"
    assert cleaned["vendor_address"] == "NO. 55 JALAN SAGU"
    assert cleaned["total_amount"] == 9.0


def test_clean_extracted_total():
    assert clean_extracted_total("RM 60.30") == 60.30
    assert clean_extracted_total("$1,234.50") == 1234.50
    assert clean_extracted_total("Total: 80.91") == 80.91
    assert clean_extracted_total(None) is None


def test_reconcile_receipt_totals():
    data1 = {
        "total_amount": 70.30,
        "cash_tendered": 70.00,
        "change_amount": 9.70,
    }
    assert reconcile_receipt_totals(data1)["total_amount"] == 60.30

    data2 = {
        "total_amount": 100.0,
        "line_items": [{"description": "Item 1", "amount": 80.91}],
    }
    assert reconcile_receipt_totals(data2)["total_amount"] == 80.91
