"""Verification script for frozen evaluation benchmark integrity (Phase 11).

Recalculates SHA256 hashes of all evaluation files against data/eval/manifest_sha256.json.
Fails with AssertionError and non-zero exit code if any file is missing, altered, or resized.
"""

import hashlib
import json
from pathlib import Path
import sys

MANIFEST_PATH = Path("data/eval/manifest_sha256.json")
EVAL_DIR = Path("data/eval/frozen_eval")


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_eval() -> bool:
    if not MANIFEST_PATH.exists():
        print(f"❌ FAIL: Manifest not found: {MANIFEST_PATH}")
        return False

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files = manifest.get("files", {})
    if not files:
        print("❌ FAIL: No files listed in manifest.")
        return False

    all_passed = True
    verified_count = 0

    print("=" * 65)
    print("🔒 VERIFYING FROZEN EVALUATION BENCHMARK INTEGRITY")
    print("=" * 65)

    for filename, meta in files.items():
        file_path = EVAL_DIR / filename
        if not file_path.exists():
            print(f"❌ MISSING FILE: {file_path}")
            all_passed = False
            continue

        current_size = file_path.stat().st_size
        expected_size = meta["file_size_bytes"]
        if current_size != expected_size:
            print(f"❌ SIZE MISMATCH: {filename} (expected {expected_size}, got {current_size})")
            all_passed = False
            continue

        current_sha256 = sha256_file(file_path)
        expected_sha256 = meta["sha256"]
        if current_sha256 != expected_sha256:
            print(f"❌ HASH MISMATCH: {filename}")
            print(f"   Expected: {expected_sha256}")
            print(f"   Got:      {current_sha256}")
            all_passed = False
            continue

        # Verify line count
        with open(file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) != meta["count"]:
            print(f"❌ RECORD COUNT MISMATCH: {filename} (expected {meta['count']}, got {len(lines)})")
            all_passed = False
            continue

        # Check manual review status
        for line in lines:
            rec = json.loads(line)
            if rec.get("review_status") != "MANUALLY_REVIEWED_AND_VERIFIED":
                print(f"❌ UNVERIFIED RECORD in {filename}: {rec.get('eval_id')}")
                all_passed = False
                break

        print(f"  ✅ Verified: {filename:<40} ({meta['count']:>3} items, hash: {current_sha256[:12]}...)")
        verified_count += 1

    if all_passed and verified_count == len(files):
        print("=" * 65)
        print(f"🎉 100% INTEGRITY VERIFIED: All {verified_count} frozen evaluation files match manifest.")
        print("=" * 65)
        return True
    else:
        print("=" * 65)
        print("❌ INTEGRITY CHECK FAILED: Differences detected in frozen evaluation files.")
        print("=" * 65)
        return False


if __name__ == "__main__":
    success = verify_frozen_eval()
    sys.exit(0 if success else 1)
