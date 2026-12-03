from __future__ import annotations

import hashlib
import zipfile
from io import BytesIO
from pathlib import Path

from scripts import download_coco_karpathy as download


def _zip_payload() -> bytes:
    output = BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("payload.txt", "autoquant")
    return output.getvalue()


class _Response(BytesIO):
    def __init__(self, payload: bytes, status: int) -> None:
        super().__init__(payload)
        self.status = status

    def getcode(self) -> int:
        return self.status


def test_download_resumes_part_file(monkeypatch, tmp_path: Path) -> None:
    payload = _zip_payload()
    output = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    offset = len(payload) // 2
    part.write_bytes(payload[:offset])

    def fake_urlopen(request, timeout):
        assert request.get_header("Range") == f"bytes={offset}-"
        return _Response(payload[offset:], 206)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    download._download(
        "https://example.test/asset.zip",
        output,
        len(payload),
        retries=1,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )

    assert output.read_bytes() == payload
    assert not part.exists()


def test_download_reuses_verified_final_zip(monkeypatch, tmp_path: Path) -> None:
    payload = _zip_payload()
    output = tmp_path / "asset.zip"
    output.write_bytes(payload)

    def unexpected_urlopen(*args, **kwargs):
        raise AssertionError("network must not be used for a verified archive")

    monkeypatch.setattr(download.urllib.request, "urlopen", unexpected_urlopen)
    download._download(
        "https://example.test/asset.zip",
        output,
        len(payload),
        retries=1,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )

    assert output.read_bytes() == payload


def test_download_replaces_same_size_checksum_mismatch(
    monkeypatch, tmp_path: Path
) -> None:
    payload = _zip_payload()
    corrupt = bytearray(payload)
    corrupt[len(corrupt) // 2] ^= 1
    output = tmp_path / "asset.zip"
    output.write_bytes(corrupt)

    def fake_urlopen(request, timeout):
        assert request.get_header("Range") is None
        return _Response(payload, 200)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    download._download(
        "https://example.test/asset.zip",
        output,
        len(payload),
        retries=1,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )

    assert output.read_bytes() == payload
    assert len(list(tmp_path.glob("asset.zip.part.invalid-*"))) == 1


def test_official_coco_archive_sha256_values_are_pinned() -> None:
    assert download.EXPECTED_ZIP_SHA256 == {
        "train2014": "ede4087e640bddba550e090eae701092534b554b42b05ac33f0300b984b31775",
        "val2014": "fe9be816052049c34717e077d9e34aa60814a55679f804cd043e3cbee3b9fde0",
        "karpathy": "4cfd70132527b80933105e5829dc9034eaab9573482e2e680abbab6130244817",
    }


def test_image_count_only_counts_jpegs(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"a")
    (tmp_path / "b.jpg").write_bytes(b"b")
    (tmp_path / "note.txt").write_text("ignored", encoding="utf-8")

    assert download._image_count(tmp_path) == 2


def test_karpathy_contract_rejects_truncated_json(tmp_path: Path) -> None:
    path = tmp_path / "dataset_coco.json"
    path.write_text('{"images": [', encoding="utf-8")

    ready, detail = download._karpathy_contract(path)

    assert not ready
    assert "invalid JSON" in detail
