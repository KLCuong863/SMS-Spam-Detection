import hashlib
import io
import json
import zipfile

import joblib
import pytest

from spam_detection import LABELS
from spam_detection.model_transfer import (
    BUNDLE_VERSION,
    MANIFEST_FILENAME,
    MODEL_FILENAME,
    export_model_bundle,
    install_model_bundle,
    main,
)


def _dump_sample_artifact(trained_pipeline, path):
    joblib.dump(
        {
            "pipeline": trained_pipeline,
            "model_name": "logreg",
            "labels": list(LABELS),
            "threshold": 0.5,
            "run_id": "logreg_transfer_test",
        },
        path,
    )
    return path


def test_export_and_install_roundtrip_with_joblib_inference(trained_pipeline, tmp_path):
    src = _dump_sample_artifact(trained_pipeline, tmp_path / "src_model.joblib")
    orig_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    bundle = tmp_path / "dist" / "sms-model.zip"
    dst = tmp_path / "offline" / "model.joblib"

    export_model_bundle(src, bundle)
    assert bundle.is_file()

    with zipfile.ZipFile(bundle, "r") as zf:
        assert set(zf.namelist()) == {MODEL_FILENAME, MANIFEST_FILENAME}
        manifest = json.loads(zf.read(MANIFEST_FILENAME))
        assert manifest["bundle_version"] == BUNDLE_VERSION
        assert manifest["artifact_file"] == MODEL_FILENAME
        assert manifest["size_bytes"] == src.stat().st_size
        assert manifest["sha256"] == orig_sha

    install_model_bundle(bundle, dst, expected_sha256=orig_sha)
    assert hashlib.sha256(dst.read_bytes()).hexdigest() == orig_sha

    loaded = joblib.load(dst)
    pred = loaded["pipeline"].predict(["URGENT verify bank account http://bit.ly/verify"])[0]
    assert pred in set(LABELS)


def test_install_expected_sha256_mismatch_and_invalid_format(trained_pipeline, tmp_path):
    src = _dump_sample_artifact(trained_pipeline, tmp_path / "model.joblib")
    bundle = export_model_bundle(src, tmp_path / "sms-model.zip")
    dst = tmp_path / "dest.joblib"

    with pytest.raises(ValueError, match="expected_sha256"):
        install_model_bundle(bundle, dst, expected_sha256="not-a-valid-sha")

    wrong_hash = "0" * 64
    with pytest.raises(ValueError, match="does not match expected_sha256"):
        install_model_bundle(bundle, dst, expected_sha256=wrong_hash)
    assert not dst.exists()


def test_install_rejects_tampered_model_and_preserves_existing_destination(
    trained_pipeline, tmp_path
):
    src = _dump_sample_artifact(trained_pipeline, tmp_path / "model.joblib")
    orig_bytes = src.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    dst = tmp_path / "prod_model.joblib"
    dst.write_bytes(orig_bytes)

    tampered = tmp_path / "tampered.zip"
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "artifact_file": MODEL_FILENAME,
        "size_bytes": len(orig_bytes),
        "sha256": orig_sha,
        "created_at": "2026-12-26T00:00:00+00:00",
    }
    with zipfile.ZipFile(tampered, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(MODEL_FILENAME, b"X" * len(orig_bytes))
        zf.writestr(MANIFEST_FILENAME, json.dumps(manifest))

    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        install_model_bundle(tampered, dst)

    assert dst.read_bytes() == orig_bytes


def test_install_rejects_extra_or_traversal_zip_entry(trained_pipeline, tmp_path):
    src = _dump_sample_artifact(trained_pipeline, tmp_path / "model.joblib")
    bundle = export_model_bundle(src, tmp_path / "good.zip")
    with zipfile.ZipFile(bundle, "r") as zf:
        manifest_bytes = zf.read(MANIFEST_FILENAME)

    bad_bundle = tmp_path / "extra.zip"
    with zipfile.ZipFile(bad_bundle, "w") as zf:
        zf.write(src, arcname=MODEL_FILENAME)
        zf.writestr(MANIFEST_FILENAME, manifest_bytes)
        zf.writestr("../escape.txt", "malicious")

    with pytest.raises(ValueError, match="only model.joblib and manifest.json"):
        install_model_bundle(bad_bundle, tmp_path / "out.joblib")


def test_install_rejects_corrupt_zip_and_missing_bundle(tmp_path):
    with pytest.raises(FileNotFoundError):
        install_model_bundle(tmp_path / "missing.zip", tmp_path / "out.joblib")

    corrupt = tmp_path / "corrupt.zip"
    corrupt.write_bytes(b"not-a-zip")
    with pytest.raises(zipfile.BadZipFile):
        install_model_bundle(corrupt, tmp_path / "out.joblib")


@pytest.mark.parametrize(
    ("manifest_raw", "match"),
    [
        ("{invalid-json", "not valid JSON"),
        ("[]", "must be a JSON object"),
        (
            json.dumps(
                {
                    "bundle_version": 99,
                    "artifact_file": MODEL_FILENAME,
                    "size_bytes": 4,
                    "sha256": "a" * 64,
                }
            ),
            "Unsupported model bundle version",
        ),
        (
            json.dumps(
                {
                    "bundle_version": 1,
                    "artifact_file": "other.bin",
                    "size_bytes": 4,
                    "sha256": "a" * 64,
                }
            ),
            "unexpected model file",
        ),
        (
            json.dumps(
                {
                    "bundle_version": 1,
                    "artifact_file": MODEL_FILENAME,
                    "size_bytes": 0,
                    "sha256": "a" * 64,
                }
            ),
            "invalid model size",
        ),
        (
            json.dumps(
                {
                    "bundle_version": 1,
                    "artifact_file": MODEL_FILENAME,
                    "size_bytes": 4,
                    "sha256": "ZZZZ",
                }
            ),
            "invalid SHA-256",
        ),
        (
            json.dumps(
                {
                    "bundle_version": 1,
                    "artifact_file": MODEL_FILENAME,
                    "size_bytes": 100,
                    "sha256": "a" * 64,
                }
            ),
            "size does not match",
        ),
    ],
)
def test_install_rejects_invalid_manifest_variants(tmp_path, manifest_raw, match):
    bad = tmp_path / "bad_manifest.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(MODEL_FILENAME, b"1234")
        zf.writestr(MANIFEST_FILENAME, manifest_raw)

    with pytest.raises(ValueError, match=match):
        install_model_bundle(bad, tmp_path / "out.joblib")


def test_install_aborts_mid_stream_on_zip_bomb_oversize(tmp_path, monkeypatch):
    payload = b"ABCD"
    bundle = tmp_path / "bomb.zip"
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "artifact_file": MODEL_FILENAME,
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr(MODEL_FILENAME, payload)
        zf.writestr(MANIFEST_FILENAME, json.dumps(manifest))

    # Simulate a crafted zip whose stream yields more bytes than declared in header/manifest
    orig_open = zipfile.ZipFile.open

    def fake_open(self, name, *args, **kwargs):
        if name == MODEL_FILENAME:
            return io.BytesIO(b"A" * 100)
        return orig_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", fake_open)

    dst = tmp_path / "out.joblib"
    with pytest.raises(ValueError, match="exceeds the bundle manifest"):
        install_model_bundle(bundle, dst)
    assert not dst.exists()


def test_export_guards_missing_source_and_same_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        export_model_bundle(tmp_path / "missing.joblib", tmp_path / "out.zip")

    src = tmp_path / "same.joblib"
    src.write_bytes(b"data")
    with pytest.raises(ValueError, match="different from the model path"):
        export_model_bundle(src, src)


def test_cli_export_install_and_error_exit_codes(trained_pipeline, tmp_path):
    src = _dump_sample_artifact(trained_pipeline, tmp_path / "model.joblib")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    bundle = tmp_path / "cli_bundle.zip"
    dst = tmp_path / "cli_dst.joblib"

    assert main(["export", "--model", str(src), "--bundle", str(bundle)]) == 0
    assert (
        main(
            [
                "install",
                "--bundle",
                str(bundle),
                "--destination",
                str(dst),
                "--expected-sha256",
                sha,
            ]
        )
        == 0
    )
    assert dst.is_file()

    with pytest.raises(SystemExit) as exc_info:
        main(["install", "--bundle", str(tmp_path / "nope.zip"), "--destination", str(dst)])
    assert exc_info.value.code == 2
