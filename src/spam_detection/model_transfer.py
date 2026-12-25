"""Export and install a trained model bundle for machines without Internet access.

The bundle is a regular ZIP file so it can be transferred over an approved LAN
share or removable storage. Installation verifies the model checksum and then
replaces the destination atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BUNDLE_VERSION = 1
MODEL_FILENAME = "model.joblib"
MANIFEST_FILENAME = "manifest.json"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_MODEL_BYTES = 512 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(model_path: Path) -> dict[str, Any]:
    return {
        "bundle_version": BUNDLE_VERSION,
        "artifact_file": MODEL_FILENAME,
        "size_bytes": model_path.stat().st_size,
        "sha256": _sha256_file(model_path),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def export_model_bundle(model_path: str | Path, bundle_path: str | Path) -> Path:
    """Create a portable ZIP containing a model and its integrity manifest."""
    source = Path(model_path)
    bundle = Path(bundle_path)
    if not source.is_file():
        raise FileNotFoundError(f"Model file not found: {source}")
    if source.resolve() == bundle.resolve():
        raise ValueError("Bundle output path must be different from the model path")

    bundle.parent.mkdir(parents=True, exist_ok=True)
    manifest = _write_manifest(source)
    fd, temporary_name = tempfile.mkstemp(dir=bundle.parent, suffix=".tmp")
    os.close(fd)
    temporary_bundle = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary_bundle, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.write(source, arcname=MODEL_FILENAME)
            archive.writestr(
                MANIFEST_FILENAME,
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            )

        # Refuse to publish a bundle if the source changed while it was copied.
        if _sha256_file(source) != manifest["sha256"]:
            raise ValueError("Model file changed while the bundle was being created")
        os.replace(temporary_bundle, bundle)
    except Exception:
        temporary_bundle.unlink(missing_ok=True)
        raise
    return bundle


def _read_manifest(archive: zipfile.ZipFile) -> dict[str, Any]:
    names = archive.namelist()
    if len(names) != 2 or set(names) != {MODEL_FILENAME, MANIFEST_FILENAME}:
        raise ValueError("Bundle must contain only model.joblib and manifest.json")

    info = archive.getinfo(MANIFEST_FILENAME)
    if info.file_size > MAX_MANIFEST_BYTES:
        raise ValueError("Bundle manifest is unexpectedly large")
    try:
        manifest = json.loads(archive.read(MANIFEST_FILENAME))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("Bundle manifest is not valid JSON") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Bundle manifest must be a JSON object")
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError(f"Unsupported model bundle version: {manifest.get('bundle_version')}")
    if manifest.get("artifact_file") != MODEL_FILENAME:
        raise ValueError("Bundle manifest names an unexpected model file")
    if not isinstance(manifest.get("size_bytes"), int) or manifest["size_bytes"] <= 0:
        raise ValueError("Bundle manifest has an invalid model size")
    if manifest["size_bytes"] > MAX_MODEL_BYTES:
        raise ValueError("Model exceeds the maximum supported bundle size")
    expected_hash = manifest.get("sha256")
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(char not in "0123456789abcdef" for char in expected_hash)
    ):
        raise ValueError("Bundle manifest has an invalid SHA-256 checksum")
    if archive.getinfo(MODEL_FILENAME).file_size != manifest["size_bytes"]:
        raise ValueError("Model size does not match the bundle manifest")
    return manifest


def install_model_bundle(
    bundle_path: str | Path,
    destination: str | Path,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Verify a transferred bundle and atomically install its model file."""
    bundle = Path(bundle_path)
    target = Path(destination)
    if not bundle.is_file():
        raise FileNotFoundError(f"Model bundle not found: {bundle}")

    if expected_sha256 is not None:
        normalized_expected = expected_sha256.strip().lower()
        if len(normalized_expected) != 64 or any(
            char not in "0123456789abcdef" for char in normalized_expected
        ):
            raise ValueError("expected_sha256 must be a valid 64-character hex SHA-256 digest")
    else:
        normalized_expected = None

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    os.close(fd)
    temporary_model = Path(temporary_name)
    try:
        with zipfile.ZipFile(bundle, "r") as archive:
            manifest = _read_manifest(archive)
            if normalized_expected is not None and manifest["sha256"] != normalized_expected:
                raise ValueError(
                    "Bundle manifest SHA-256 does not match expected_sha256; "
                    "destination was not changed"
                )
            digest = hashlib.sha256()
            copied = 0
            max_allowed = manifest["size_bytes"]
            with archive.open(MODEL_FILENAME) as source, temporary_model.open("wb") as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    copied += len(chunk)
                    if copied > max_allowed:
                        raise ValueError("Installed model size exceeds the bundle manifest")
                    output.write(chunk)
                    digest.update(chunk)

        if copied != max_allowed:
            raise ValueError("Installed model size does not match the bundle manifest")
        if digest.hexdigest() != manifest["sha256"]:
            raise ValueError("Model SHA-256 verification failed; destination was not changed")

        os.replace(temporary_model, target)
    except Exception:
        temporary_model.unlink(missing_ok=True)
        raise
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package or install a trained model for offline deployment"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    export_parser = commands.add_parser("export", help="Create a transferable model ZIP")
    export_parser.add_argument("--model", default="models/model.joblib")
    export_parser.add_argument("--bundle", required=True)

    install_parser = commands.add_parser("install", help="Verify and install a model ZIP")
    install_parser.add_argument("--bundle", required=True)
    install_parser.add_argument("--destination", default="models/model.joblib")
    install_parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Optional out-of-band SHA-256 checksum to authenticate the bundle",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_model_bundle(args.model, args.bundle)
            print(f"Model bundle created: {result}")
        else:
            result = install_model_bundle(
                args.bundle,
                args.destination,
                expected_sha256=args.expected_sha256,
            )
            print(f"Model installed and verified: {result}")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
