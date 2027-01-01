"""cli.py - Command-line interface for Scryer extraction, routing profiles, and 3-tier indexing."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from scryer.bridge import TriModeBridge
from scryer.contracts import ScryerExtractionOptions, TriMode, safe_json_dumps
from scryer.extractor import AsyncScryerExtractor, ScryerExtractor
from scryer.normalizers import list_domain_profiles
from scryer.routing import (
    export_routing_profile,
    list_routing_profiles,
    merge_routing_profile,
    resolve_default_aurarouter_config_path,
)
from scryer.templates.presets import INVOICE_TEMPLATE, SCENE_TEMPLATE, SUMMARY_TEMPLATE

_PRESET_MAP = {
    "invoice": INVOICE_TEMPLATE,
    "scene": SCENE_TEMPLATE,
    "summary": SUMMARY_TEMPLATE,
}


def _resolve_template_arg(template_name: Optional[str], template_file: Optional[str]) -> Any:
    if template_name and template_name in _PRESET_MAP:
        return _PRESET_MAP[template_name]
    if template_file:
        return template_file
    return None


def _run_doctor(pipe_name: Optional[str] = None, mcp_url: Optional[str] = None) -> Dict[str, Any]:
    """Probe local parsers, indexing packages, AuraRouter bridges, and packaged profiles."""
    packages = {}
    for mod in (
        "aurarouter",
        "pydantic",
        "jsonschema",
        "mcp",
        "httpx",
        "PIL",
        "pypdfium2",
        "docx",
        "openpyxl",
        "pptx",
        "extract_msg",
        "yaml",
        "numpy",
        "tokenizers",
        "fastembed",
        "lancedb",
        "pyarrow",
        "cryptography",
    ):
        packages[mod] = importlib.util.find_spec(mod) is not None

    bridge = TriModeBridge()
    if pipe_name:
        bridge.ipc.pipe_name = pipe_name
    if mcp_url:
        bridge.ipc.mcp_url = mcp_url

    return {
        "python_version": sys.version.split()[0],
        "packages": packages,
        "bridges": {
            "python_in_process": bridge.in_process.is_available(),
            "ipc_or_mcp": bridge.ipc.is_available(),
        },
        "routing_profiles": [p["name"] for p in list_routing_profiles()],
        "domain_profiles": [p["name"] for p in list_domain_profiles()],
    }


def _cmd_extract(args: argparse.Namespace) -> int:
    target_path = Path(args.path)
    if not target_path.exists():
        sys.stderr.write(f"Error: file not found '{target_path}'\n")
        return 1

    selected_template = _resolve_template_arg(args.template, args.template_file)
    options = ScryerExtractionOptions(
        template=selected_template,
        enable_phase2=not args.no_phase2,
        force_phase2=args.force_phase2,
        tri_mode=TriMode(args.tri_mode),
        prefer_local=args.prefer_local,
        cache_dir=args.cache_dir,
        aurarouter_config_path=args.aurarouter_config_path,
        routing_profile=args.routing_profile,
        domain_profile=args.domain_profile,
    )

    extractor = ScryerExtractor()
    try:
        result = extractor.extract(target_path, options=options)
    except Exception as e:
        sys.stderr.write(f"Extraction failed: {e}\n")
        return 1

    output_str = (
        result.to_json(indent=2)
        if args.json
        else (
            f"=== Scryer Extraction: {result.doc_id} ===\n"
            f"MIME: {result.mime_type} | Size: {result.metadata.file_size} bytes\n\n"
            f"--- Phase 1 Raw Text ({len(result.raw_text)} chars) ---\n"
            f"{result.raw_text[:1000]}...\n\n"
            f"--- Phase 2 Structured Data ---\n"
            f"{result.structured_data}\n\n"
            f"--- Annotations ({len(result.unstructured_annotations)}) ---\n"
            f"{result.unstructured_annotations}\n"
        )
    )

    if args.out:
        Path(args.out).write_text(output_str, encoding="utf-8")
    else:
        print(output_str)
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    root = Path(args.directory)
    if not root.exists() or not root.is_dir():
        sys.stderr.write(f"Error: directory not found '{root}'\n")
        return 1

    iterator = root.rglob(args.glob) if args.recursive else root.glob(args.glob)
    extractor = ScryerExtractor()
    files = sorted(
        p for p in iterator if p.is_file() and extractor.parser_registry.can_parse(p.name)
    )
    if not files:
        print(safe_json_dumps({"processed": 0, "results": []}, indent=2))
        return 0

    selected_template = _resolve_template_arg(args.template, args.template_file)
    options = ScryerExtractionOptions(
        template=selected_template,
        enable_phase2=not args.no_phase2,
        force_phase2=args.force_phase2,
        tri_mode=TriMode(args.tri_mode),
        prefer_local=args.prefer_local,
        cache_dir=args.cache_dir,
        aurarouter_config_path=args.aurarouter_config_path,
        routing_profile=args.routing_profile,
        domain_profile=args.domain_profile,
    )
    async_extractor = AsyncScryerExtractor(
        extractor=extractor,
        max_concurrency=max(1, args.concurrency),
    )
    results = asyncio.run(async_extractor.extract_batch_async(files, options=options))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for res in results:
            target = out_dir / f"{Path(res.doc_id).name}.scryer.json"
            target.write_text(res.to_json(indent=2), encoding="utf-8")

    summary = {"processed": len(results), "files": [r.doc_id for r in results]}
    print(safe_json_dumps(summary if not args.json else [r.to_dict() for r in results], indent=2))
    return 0


def _cmd_templates(args: argparse.Namespace) -> int:
    payload = [
        {
            "key": k,
            "name": tmpl.name,
            "description": tmpl.description,
            "categories": tmpl.categories,
        }
        for k, tmpl in _PRESET_MAP.items()
    ]
    print(safe_json_dumps(payload, indent=2))
    return 0


def _cmd_profiles(args: argparse.Namespace) -> int:
    action = args.action
    if action == "list":
        print(safe_json_dumps(list_routing_profiles(), indent=2))
        return 0
    if action == "export":
        if not args.name or not args.out:
            sys.stderr.write("Error: 'profiles export' requires --name and --out\n")
            return 1
        dest = export_routing_profile(args.name, args.out)
        print(safe_json_dumps({"exported": str(dest)}, indent=2))
        return 0
    if action == "install":
        if not args.name:
            sys.stderr.write("Error: 'profiles install' requires --name\n")
            return 1
        target = (
            Path(args.target)
            if args.target
            else (
                resolve_default_aurarouter_config_path()
                or (Path.home() / ".auracore" / "aurarouter" / "auraconfig.yaml")
            )
        )
        resolved, summary = merge_routing_profile(
            args.name,
            target,
            overwrite=args.overwrite,
        )
        print(safe_json_dumps(summary, indent=2))
        return 0
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from scryer.index import IndexConfig, ScryerIndex, SearchQuery

    cfg = IndexConfig(
        index_dir=Path(args.index_dir),
        namespace=args.namespace,
        enable_vector_index=not args.no_vector,
    )
    index = ScryerIndex(cfg)
    action = args.action

    if action == "ingest":
        target = Path(args.path)
        if not target.exists():
            sys.stderr.write(f"Error: path not found '{target}'\n")
            return 1
        opts = ScryerExtractionOptions(
            enable_phase2=not args.no_phase2,
            domain_profile=args.domain_profile,
            routing_profile=args.routing_profile,
        )
        if target.is_dir():
            receipts = []
            for p in sorted(target.rglob("*") if args.recursive else target.glob("*")):
                if p.is_file() and index.extractor.parser_registry.can_parse(p.name):
                    receipts.append(
                        index.ingest_file(p, namespace=args.namespace, extraction_options=opts).model_dump(mode="json")
                    )
            print(safe_json_dumps({"ingested": len(receipts), "receipts": receipts}, indent=2))
        else:
            receipt = index.ingest_file(target, namespace=args.namespace, extraction_options=opts)
            print(safe_json_dumps(receipt.model_dump(mode="json"), indent=2))
        return 0

    if action == "search":
        q = SearchQuery(
            query_text=args.query,
            top_k=args.top_k,
            namespace=args.namespace if args.namespace != "default" else None,
            mode=args.mode,
        )
        hits = index.search(q)
        print(safe_json_dumps([h.model_dump(mode="json") for h in hits], indent=2))
        return 0

    if action == "delete":
        index.delete_document(args.doc_id)
        print(safe_json_dumps({"deleted": args.doc_id}, indent=2))
        return 0

    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = _run_doctor(pipe_name=args.pipe_name, mcp_url=args.mcp_url)
    print(safe_json_dumps(report, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from scryer.eval import BenchmarkRunner, DatasetType
    from scryer.eval.cache import BenchmarkCacheManager

    cache_mgr = BenchmarkCacheManager(cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    extractor = ScryerExtractor()
    runner = BenchmarkRunner(extractor=extractor, cache_mgr=cache_mgr)

    options = ScryerExtractionOptions(
        template=args.template,
        tri_mode=TriMode(args.tri_mode),
        enable_phase2=not args.no_phase2,
        prefer_local=args.prefer_local,
        aurarouter_config_path=args.aurarouter_config_path,
        routing_profile=args.routing_profile,
        domain_profile=args.domain_profile,
    )

    report = runner.run_benchmark(
        dataset=DatasetType(args.dataset),
        limit=args.limit,
        options=options,
    )

    out_json = report.model_dump_json(indent=2)
    if args.out:
        Path(args.out).write_text(out_json, encoding="utf-8")
        print(f"Report written to {args.out}")
    else:
        print(out_json)
    return 0


def _cmd_eval_loop(args: argparse.Namespace) -> int:
    from scryer.eval.local_loop import LocalOptimizationLoop

    orchestrator = LocalOptimizationLoop(
        ollama_url=args.ollama_url,
        model_name=args.model,
        cache_dir=args.cache_dir,
        significance_threshold=args.threshold,
        profile_path=args.profile_path,
    )
    report_md = orchestrator.run_loop(
        dataset=args.dataset,
        max_iterations=args.max_iter,
        patience=args.patience,
        limit=args.limit,
        profile_path=args.profile_path,
    )
    if args.out:
        Path(args.out).write_text(report_md, encoding="utf-8")
        print(f"Loop report written to {args.out}")
    else:
        print(report_md)
    return 0


def _add_extraction_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--template", choices=["invoice", "scene", "summary"], help="Named preset template")
    p.add_argument("--template-file", help="Path to custom YAML or JSON template file")
    p.add_argument("--tri-mode", choices=["python", "ipc"], default="python", help="AuraRouter mode")
    p.add_argument("--no-phase2", action="store_true", help="Disable Phase 2 VLM inferencing")
    p.add_argument("--force-phase2", action="store_true", help="Invoke Phase 2 even for plain text without template")
    p.add_argument("--prefer-local", action="store_true", default=None, help="Prefer local AuraRouter models")
    p.add_argument("--aurarouter-config-path", help="Explicit auraconfig.yaml path for AuraRouter")
    p.add_argument("--routing-profile", help="Packaged AuraRouter routing profile name (e.g. local_openweight)")
    p.add_argument("--domain-profile", help="Opt-in DomainProfile name or YAML/JSON path")
    p.add_argument("--cache-dir", help="Directory for content-addressed SQLite extraction cache")
    p.add_argument("--json", action="store_true", help="Output JSON")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scryer",
        description="Scryer: Two-Phase Lossless Context Extraction & Unified 3-Tier Indexing CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")

    extract_parser = subparsers.add_parser("extract", help="Extract context from a document or image file")
    extract_parser.add_argument("path", help="Path to the document or image file")
    _add_extraction_flags(extract_parser)
    extract_parser.add_argument("--out", "-o", help="Write output to specified file path")

    batch_parser = subparsers.add_parser("batch", help="Extract all supported files in a directory concurrently")
    batch_parser.add_argument("directory", help="Directory to scan")
    batch_parser.add_argument("--glob", default="*", help="Glob pattern (default: *)")
    batch_parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    batch_parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent extractions")
    batch_parser.add_argument("--out-dir", help="Write per-file .scryer.json results to directory")
    _add_extraction_flags(batch_parser)

    templates_parser = subparsers.add_parser("templates", help="List built-in extraction preset templates")
    templates_parser.add_argument("action", nargs="?", default="list", choices=["list"])

    profiles_parser = subparsers.add_parser("profiles", help="List, export, or install AuraRouter routing profiles")
    profiles_parser.add_argument("action", nargs="?", default="list", choices=["list", "export", "install"])
    profiles_parser.add_argument("--name", help="Profile name or YAML path")
    profiles_parser.add_argument("--out", "-o", help="Destination YAML path for export")
    profiles_parser.add_argument("--target", help="Target auraconfig.yaml path for install")
    profiles_parser.add_argument("--overwrite", action="store_true", help="Overwrite existing model/role entries")

    index_parser = subparsers.add_parser("index", help="Ingest, search, or delete documents in Scryer's 3-tier index")
    index_sub = index_parser.add_subparsers(dest="action", required=True)

    idx_ingest = index_sub.add_parser("ingest", help="Ingest a file or directory into the 3-tier index")
    idx_ingest.add_argument("path", help="File or directory path")
    idx_ingest.add_argument("--index-dir", default=".scryer_index", help="Index storage directory")
    idx_ingest.add_argument("--namespace", default="default", help="Logical namespace")
    idx_ingest.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    idx_ingest.add_argument("--no-phase2", action="store_true", help="Use Phase 1 deterministic extraction only")
    idx_ingest.add_argument("--no-vector", action="store_true", help="Disable Tier 2 LanceDB vector indexing")
    idx_ingest.add_argument("--routing-profile", help="Packaged AuraRouter routing profile name")
    idx_ingest.add_argument("--domain-profile", help="Opt-in DomainProfile name or path")

    idx_search = index_sub.add_parser("search", help="Search the 3-tier index")
    idx_search.add_argument("query", help="Search query text")
    idx_search.add_argument("--index-dir", default=".scryer_index", help="Index storage directory")
    idx_search.add_argument("--namespace", default="default", help="Logical namespace filter")
    idx_search.add_argument("--top-k", type=int, default=10, help="Max results")
    idx_search.add_argument("--mode", choices=["hybrid", "lexical", "vector"], default="hybrid")
    idx_search.add_argument("--no-vector", action="store_true", help="Disable Tier 2 LanceDB vector search")

    idx_del = index_sub.add_parser("delete", help="Delete a document from the 3-tier index")
    idx_del.add_argument("doc_id", help="Document ID to remove")
    idx_del.add_argument("--index-dir", default=".scryer_index", help="Index storage directory")
    idx_del.add_argument("--namespace", default="default")
    idx_del.add_argument("--no-vector", action="store_true")

    doctor_parser = subparsers.add_parser("doctor", help="Diagnose installed parsers, index tiers, and AuraRouter bridges")
    doctor_parser.add_argument("--json", action="store_true", default=True, help="JSON output")
    doctor_parser.add_argument("--pipe-name", help="Override IPC pipe/socket path to probe")
    doctor_parser.add_argument("--mcp-url", help="MCP StreamableHTTP/SSE URL to probe")

    eval_parser = subparsers.add_parser("eval", help="Evaluate Scryer accuracy across benchmark datasets (sroie, cord, office_ocb)")
    eval_parser.add_argument("--dataset", "-d", required=True, choices=["sroie", "cord", "office_ocb"], help="Target benchmark dataset")
    eval_parser.add_argument("--limit", "-n", type=int, default=10, help="Sample limit (default: 10, 0 for all)")
    eval_parser.add_argument("--template", help="Extraction template preset or model to use")
    eval_parser.add_argument("--tri-mode", choices=["python", "ipc"], default="python", help="AuraRouter execution backend")
    eval_parser.add_argument("--no-phase2", action="store_true", help="Disable Phase 2 enrichment")
    eval_parser.add_argument("--prefer-local", action="store_true", default=None, help="Forward local model preference")
    eval_parser.add_argument("--aurarouter-config-path", help="Explicit auraconfig.yaml path for AuraRouter")
    eval_parser.add_argument("--routing-profile", help="Packaged AuraRouter routing profile name")
    eval_parser.add_argument("--domain-profile", help="Opt-in DomainProfile name or YAML/JSON path")
    eval_parser.add_argument("--cache-dir", help="Directory for dataset cache")
    eval_parser.add_argument("--out", "-o", help="Write evaluation JSON report to path")

    loop_parser = subparsers.add_parser("eval-loop", help="Profile-scoped optimization loop tuning declarative DomainProfiles")
    loop_parser.add_argument("--dataset", "-d", choices=["sroie", "cord", "office_ocb"], default="sroie", help="Target benchmark dataset")
    loop_parser.add_argument("--profile-path", help="Target DomainProfile YAML/JSON file to optimize")
    loop_parser.add_argument("--limit", "-n", type=int, default=5, help="Sample count per evaluation (default: 5)")
    loop_parser.add_argument("--max-iter", type=int, default=20, help="Maximum iterations (default: 20)")
    loop_parser.add_argument("--patience", type=int, default=5, help="Iterations without significant delta before stopping")
    loop_parser.add_argument("--threshold", type=float, default=0.005, help="Statistical significance threshold")
    loop_parser.add_argument("--model", default="qwen2.5-coder:7b", help="Local Ollama model name")
    loop_parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST"), help="Local Ollama server URL (defaults to OLLAMA_HOST)")
    loop_parser.add_argument("--cache-dir", help="Directory for dataset cache")
    loop_parser.add_argument("--out", "-o", help="Write final Markdown report to path")

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "extract":
        return _cmd_extract(args)
    if args.command == "batch":
        return _cmd_batch(args)
    if args.command == "templates":
        return _cmd_templates(args)
    if args.command == "profiles":
        return _cmd_profiles(args)
    if args.command == "index":
        return _cmd_index(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "eval-loop":
        return _cmd_eval_loop(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
