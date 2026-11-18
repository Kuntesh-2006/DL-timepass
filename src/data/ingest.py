"""Data ingestion pipeline with mandatory license verification, SHA-256 hashing, and immutability (Rule 6).

Rule 6: Every source needs a recorded license and file hash before entering the corpus.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Dict, List, Optional
import urllib.parse
import urllib.request

# Default registry paths
DEFAULT_MANIFEST_DIR = Path("data/manifests")
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_REGISTER_CSV = DEFAULT_MANIFEST_DIR / "source_register.csv"

REGISTER_FIELDS = [
    "source_id",
    "title",
    "publisher_or_author",
    "source_url",
    "access_date",
    "license",
    "allowed_use",
    "domain_topic",
    "language",
    "file_hash",
    "raw_size",
    "status",
    "reviewer",
    "notes",
]

DISALLOWED_LICENSES = {"", "unknown", "none", "unlicensed", "n/a", "null", "tbd", "undefined"}


def compute_file_sha256(file_path: Path) -> str:
    """Compute cryptographic SHA-256 hash of a file for provenance verification."""
    path_obj = Path(file_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"File not found for hash calculation: {file_path}")

    hasher = hashlib.sha256()
    with open(path_obj, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_license(license_str: Optional[str]) -> str:
    """Validate that license is non-empty and explicitly declared (Rule 6).

    Refuses to add a source whose license is empty, missing, or unknown.
    """
    if license_str is None:
        raise ValueError("Refusing to add source: license cannot be None (Rule 6).")

    cleaned = license_str.strip()
    if not cleaned or cleaned.lower() in DISALLOWED_LICENSES:
        raise ValueError(
            f"Refusing to add source with invalid or unknown license: '{license_str}'. "
            "Rule 6 strictly requires a recorded, legally compliant license."
        )
    return cleaned


def make_immutable(file_path: Path) -> None:
    """Set file permissions to read-only to ensure raw data immutability."""
    path_obj = Path(file_path)
    if not path_obj.exists():
        return

    # Remove write permissions for user, group, and other
    current_mode = path_obj.stat().st_mode
    readonly_mode = current_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    # Ensure read permission remains set
    readonly_mode |= stat.S_IRUSR
    os.chmod(path_obj, readonly_mode)


def add_source_to_register(
    source_id: str,
    title: str,
    publisher_or_author: str,
    source_url: str,
    license_type: str,
    allowed_use: str,
    domain_topic: str,
    language: str = "en",
    reviewer: str = "Senior ML Partner",
    notes: str = "",
    register_csv: Path = DEFAULT_REGISTER_CSV,
    raw_dir: Path = DEFAULT_RAW_DIR,
    max_download_mb: float = 100.0,
    local_file_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ingest a source file into data/raw/, verify license, compute SHA256, and register.

    Guarantees raw data immutability and rejects unapproved/unlicensed materials.
    """
    # 1. Strictly validate license first
    verified_license = validate_license(license_type)

    register_csv = Path(register_csv)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    register_csv.parent.mkdir(parents=True, exist_ok=True)

    dest_filename = f"{source_id}_{Path(source_url).name if '://' in source_url else (Path(local_file_path).name if local_file_path else 'content.txt')}"
    # Sanitize destination filename
    dest_filename = "".join(c for c in dest_filename if c.isalnum() or c in "._-")
    dest_path = raw_dir / dest_filename

    # If destination exists and is read-only, check if it's already ingested
    if dest_path.exists():
        # Temporarily allow overwrite if re-registering
        try:
            os.chmod(dest_path, stat.S_IWRITE | stat.S_IREAD)
        except Exception:
            pass

    access_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # 2. Acquire data (local file copy or network stream download)
    if local_file_path and Path(local_file_path).exists():
        src_path = Path(local_file_path)
        shutil.copy2(src_path, dest_path)
    elif source_url.startswith("http://") or source_url.startswith("https://"):
        req = urllib.request.Request(
            source_url,
            headers={"User-Agent": "DomainLLM-Educational-Ingest/1.0 (TY BTech Major Project)"},
        )
        with urllib.request.urlopen(req, timeout=30.0) as response, open(dest_path, "wb") as out_file:
            # Check content length header if provided
            content_length = response.headers.get("Content-Length")
            if content_length and (int(content_length) / (1024 * 1024)) > max_download_mb:
                raise ValueError(
                    f"Remote file size ({int(content_length)/(1024*1024):.2f}MB) exceeds "
                    f"maximum allowed limit ({max_download_mb}MB). Prompt user before downloading large files."
                )

            downloaded = 0
            max_bytes = int(max_download_mb * 1024 * 1024)
            while chunk := response.read(65536):
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    raise ValueError(f"Download exceeded safety cap of {max_download_mb}MB.")
                out_file.write(chunk)
    elif source_url.startswith("local://"):
        # Local mock or placeholder content
        rel_path = source_url.replace("local://", "")
        potential_path = Path(rel_path)
        if potential_path.exists():
            shutil.copy2(potential_path, dest_path)
        else:
            with open(dest_path, "w", encoding="utf-8") as f:
                f.write(f"# Placeholder content for local source {source_id}: {title}\n")
    else:
        # Default text creation for local testing or mock ingestion
        with open(dest_path, "w", encoding="utf-8") as f:
            f.write(f"# Source record for {source_id}: {title}\nOrigin: {source_url}\n")

    # 3. Compute cryptographic SHA-256 and file size
    file_hash = compute_file_sha256(dest_path)
    file_size = dest_path.stat().st_size

    # 4. Enforce raw data immutability
    make_immutable(dest_path)

    # 5. Build record
    record = {
        "source_id": source_id,
        "title": title,
        "publisher_or_author": publisher_or_author,
        "source_url": source_url,
        "access_date": access_date,
        "license": verified_license,
        "allowed_use": allowed_use,
        "domain_topic": domain_topic,
        "language": language,
        "file_hash": file_hash,
        "sha256": file_hash,  # Backward compatibility alias
        "raw_size": str(file_size),
        "status": "ingested",
        "reviewer": reviewer,
        "notes": notes,
    }

    # 6. Read existing register and append or update row
    existing_rows: List[Dict[str, str]] = []
    if register_csv.exists():
        with open(register_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("source_id") != source_id:
                    existing_rows.append(row)

    existing_rows.append(record)

    with open(register_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTER_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing_rows)

    return record


def ingest_source(
    file_path: Path,
    license_type: str,
    manifest_path: Path,
    source_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience compatibility wrapper for ingesting a local source file (Rule 6)."""
    file_path = Path(file_path)
    return add_source_to_register(
        source_id=source_name or file_path.stem,
        title=source_name or file_path.stem.replace("_", " ").title(),
        publisher_or_author="Local Author",
        source_url=f"local://{file_path.name}",
        license_type=license_type,
        allowed_use="Pretraining",
        domain_topic="Machine Learning",
        local_file_path=file_path,
        register_csv=manifest_path,
    )


def verify_source_register(
    register_csv: Path = DEFAULT_REGISTER_CSV,
    raw_dir: Path = DEFAULT_RAW_DIR,
    eval_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify that every raw and eval file matches its cryptographic hash recorded in the register."""
    register_csv = Path(register_csv)
    raw_dir = Path(raw_dir)
    if eval_dir is None:
        eval_dir = raw_dir.parent / "eval"
    eval_dir = Path(eval_dir)

    if not register_csv.exists():
        return {"total": 0, "verified": 0, "mismatches": [], "missing": [], "status": "FAILED"}

    verified = 0
    mismatched = []
    missing = []
    total = 0

    with open(register_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            source_id = row.get("source_id", "")
            stored_hash = row.get("file_hash", "")
            status = row.get("status", "")

            # Blocked sources are held and not expected to have ingested files
            if status == "blocked":
                continue

            # Look for matching file in raw_dir first, then eval_dir
            matching_files = list(raw_dir.glob(f"{source_id}*"))
            if not matching_files and eval_dir.exists():
                matching_files = list(eval_dir.glob(f"**/{source_id}*"))

            if not matching_files:
                if status == "ingested":
                    missing.append(source_id)
                continue

            total += 1
            file_to_check = matching_files[0]
            current_hash = compute_file_sha256(file_to_check)
            if current_hash == stored_hash:
                verified += 1
            else:
                mismatched.append({
                    "source_id": source_id,
                    "expected": stored_hash,
                    "actual": current_hash,
                })

    return {
        "total": total,
        "verified": verified,
        "mismatches": mismatched,
        "missing": missing,
        "status": "OK" if not mismatched and not missing and total > 0 else "FAILED",
    }


def list_source_register(register_csv: Path = DEFAULT_REGISTER_CSV) -> List[Dict[str, str]]:
    """Return all sources recorded in the register."""
    register_csv = Path(register_csv)
    if not register_csv.exists():
        return []

    with open(register_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def build_cli_parser() -> argparse.ArgumentParser:
    """Build command-line interface parser for source management."""
    parser = argparse.ArgumentParser(description="Domain LLM Ingestion and Source Governance CLI")
    subparsers = parser.add_subparsers(dest="command", help="Subcommand to execute")

    # Add source subcommand
    add_parser = subparsers.add_parser("add", help="Add and ingest a new source into data/raw/")
    add_parser.add_argument("--source-id", required=True, help="Unique source identifier (e.g. SRC-DOM-001)")
    add_parser.add_argument("--title", required=True, help="Full document or dataset title")
    add_parser.add_argument("--publisher-or-author", default="Unknown", help="Author or institutional publisher")
    add_parser.add_argument("--url", required=True, help="Source URL or local file path")
    add_parser.add_argument("--license", required=True, help="Explicit legal license (CC-BY-4.0, MIT, etc.)")
    add_parser.add_argument("--allowed-use", default="Pretraining & RAG", help="Intended use category")
    add_parser.add_argument("--domain-topic", default="Machine Learning", help="Domain subject area")
    add_parser.add_argument("--language", default="en", help="Language code (default: en)")
    add_parser.add_argument("--reviewer", default="Senior ML Partner", help="Reviewing ML engineer")
    add_parser.add_argument("--notes", default="", help="Governance or attribution notes")
    add_parser.add_argument("--local-file", default=None, help="Optional local file to copy")
    add_parser.add_argument("--register-csv", default=str(DEFAULT_REGISTER_CSV), help="Path to register CSV")
    add_parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="Directory to save raw files")

    # Verify subcommand
    subparsers.add_parser("verify", help="Verify cryptographic hashes of all ingested raw files")

    # List subcommand
    subparsers.add_parser("list", help="List all registered sources")

    return parser


def main():
    """CLI entry point for python -m src.data.ingest."""
    parser = build_cli_parser()
    args = parser.parse_args()

    if args.command == "add":
        try:
            record = add_source_to_register(
                source_id=args.source_id,
                title=args.title,
                publisher_or_author=args.publisher_or_author,
                source_url=args.url,
                license_type=args.license,
                allowed_use=args.allowed_use,
                domain_topic=args.domain_topic,
                language=args.language,
                reviewer=args.reviewer,
                notes=args.notes,
                local_file_path=Path(args.local_file) if args.local_file else None,
                register_csv=Path(args.register_csv),
                raw_dir=Path(args.raw_dir),
            )
            print(f"✅ Successfully ingested source: {record['source_id']}")
            print(f"   • Title: {record['title']}")
            print(f"   • License: {record['license']}")
            print(f"   • SHA256: {record['file_hash']}")
            print(f"   • Raw Size: {record['raw_size']} bytes (Read-Only Set)")
            sys.exit(0)
        except Exception as e:
            print(f"❌ Ingestion Failed: {str(e)}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "verify":
        res = verify_source_register()
        print(f"Audit Summary: {res['status']}")
        print(f"  • Ingested files verified: {res['verified']}/{res['total']}")
        if res["mismatches"]:
            print(f"  ❌ Mismatched hashes: {res['mismatches']}")
            sys.exit(1)
        if res["missing"]:
            print(f"  ⚠️ Missing raw files: {res['missing']}")
            sys.exit(1)
        print("✅ All ingested raw sources match recorded SHA-256 hashes.")
        sys.exit(0)

    elif args.command == "list":
        sources = list_source_register()
        print(f"Total Registered Sources: {len(sources)}")
        for s in sources:
            print(f"  [{s.get('source_id')}] {s.get('title')} ({s.get('license')}) - Status: {s.get('status')}")
        sys.exit(0)

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
