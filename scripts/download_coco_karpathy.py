#!/usr/bin/env python3
"""
Download MS-COCO 2014 images (train2014/val2014) and the Karpathy split JSON
(dataset_coco.json), and arrange them under a chosen root.

Default layout:
  <root>/
    train2014/                # extracted images
    val2014/
    karpathy/dataset_coco.json

Examples
  # Full download (train2014 + val2014 + Karpathy JSON)
  python scripts/download_coco_karpathy.py --root data/eval/coco

  # JSON only (no images)
  python scripts/download_coco_karpathy.py --root data/eval/coco --json-only

  # Download to zips only (skip extraction)
  python scripts/download_coco_karpathy.py --root data/eval/coco --skip-extract
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

IMAGES_2014 = {
    # The COCO CDN certificate does not cover images.cocodataset.org over HTTPS.
    # These official HTTP objects support byte ranges; exact sizes and ZIP structure
    # are verified before extraction.
    "train2014": "http://images.cocodataset.org/zips/train2014.zip",
    "val2014": "http://images.cocodataset.org/zips/val2014.zip",
}
EXPECTED_ZIP_BYTES = {
    "train2014": 13_510_573_713,
    "val2014": 6_645_013_297,
    "karpathy": 36_745_453,
}
EXPECTED_ZIP_SHA256 = {
    "train2014": "ede4087e640bddba550e090eae701092534b554b42b05ac33f0300b984b31775",
    "val2014": "fe9be816052049c34717e077d9e34aa60814a55679f804cd043e3cbee3b9fde0",
    "karpathy": "4cfd70132527b80933105e5829dc9034eaab9573482e2e680abbab6130244817",
}
EXPECTED_IMAGE_COUNTS = {
    "train2014": 82_783,
    "val2014": 40_504,
}
EXPECTED_KARPATHY_SPLITS = {
    "train": 82_783,
    "restval": 30_504,
    "val": 5_000,
    "test": 5_000,
}
EXPECTED_KARPATHY_IMAGES = 123_287
EXPECTED_KARPATHY_SENTENCES = 616_767

# Karpathy splits (caption_datasets.zip contains dataset_coco.json)
KARPATHY_ZIP = (
    "https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip"
)


def _human(n: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while n >= 1024 and i < len(units) - 1:
        n /= 1024.0
        i += 1
    return f"{n:.1f} {units[i]}"


def _sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _complete_zip(
    path: Path, expected_bytes: int, expected_sha256: str | None = None
) -> bool:
    if not (
        path.is_file()
        and path.stat().st_size == expected_bytes
        and zipfile.is_zipfile(path)
    ):
        return False
    return expected_sha256 is None or _sha256(path) == expected_sha256


def _quarantine_invalid(path: Path) -> Path:
    invalid = path.with_name(f"{path.name}.invalid-{time.time_ns()}")
    os.replace(path, invalid)
    print(f"[quarantine] invalid archive: {path} -> {invalid}")
    return invalid


def _download(
    url: str,
    out_path: Path,
    expected_bytes: int,
    chunk: int = 1 << 20,
    retries: int = 5,
    expected_sha256: str | None = None,
) -> None:
    """Download a known ZIP through a resumable `.part` file."""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _complete_zip(out_path, expected_bytes, expected_sha256):
        print(f"[skip] verified {out_path}")
        return

    part_path = out_path.with_suffix(f"{out_path.suffix}.part")
    if out_path.exists():
        if part_path.exists():
            raise RuntimeError(
                f"both an invalid final ZIP and partial ZIP exist: {out_path}, {part_path}"
            )
        if out_path.stat().st_size > expected_bytes:
            raise RuntimeError(f"oversized or invalid ZIP: {out_path}")
        out_path.replace(part_path)
        print(f"[resume] moved incomplete legacy download to {part_path}")

    for attempt in range(1, retries + 1):
        offset = part_path.stat().st_size if part_path.exists() else 0
        if offset > expected_bytes:
            raise RuntimeError(f"partial download is larger than expected: {part_path}")
        if offset == expected_bytes:
            if _complete_zip(part_path, expected_bytes, expected_sha256):
                break
            _quarantine_invalid(part_path)
            offset = 0

        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            print(
                f"[download {attempt}/{retries}] {url} -> {part_path} "
                f"(resume={_human(offset)})"
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                status = getattr(response, "status", response.getcode())
                resumed = offset > 0 and status == 206
                mode = "ab" if resumed else "wb"
                downloaded = offset if resumed else 0
                started = time.time()
                last_print = 0.0
                with part_path.open(mode) as output:
                    while True:
                        buffer = response.read(chunk)
                        if not buffer:
                            break
                        output.write(buffer)
                        downloaded += len(buffer)
                        now = time.time()
                        if now - last_print >= 0.5:
                            last_print = now
                            elapsed_bytes = downloaded - (offset if resumed else 0)
                            speed = elapsed_bytes / max(now - started, 1e-6)
                            sys.stdout.write(
                                f"\r  {100.0 * downloaded / expected_bytes:6.2f}%  "
                                f"{_human(downloaded):>10} / {_human(expected_bytes):<10}  "
                                f"({_human(speed)}/s)"
                            )
                            sys.stdout.flush()
                sys.stdout.write("\n")
        except (
            http.client.HTTPException,
            OSError,
            TimeoutError,
            urllib.error.URLError,
        ) as exc:
            if attempt == retries:
                raise RuntimeError(
                    f"download failed after {retries} attempts: {url}"
                ) from exc
            delay = min(2 ** (attempt - 1), 16)
            print(f"[retry] {type(exc).__name__}: {exc}; retrying in {delay}s")
            time.sleep(delay)
            continue

        actual_bytes = part_path.stat().st_size
        if actual_bytes == expected_bytes:
            if _complete_zip(part_path, expected_bytes, expected_sha256):
                break
            _quarantine_invalid(part_path)
            if attempt == retries:
                raise RuntimeError("downloaded ZIP failed integrity validation")
            continue
        if actual_bytes > expected_bytes:
            raise RuntimeError(
                f"download size exceeds expected bytes: {actual_bytes} > {expected_bytes}"
            )
        if attempt == retries:
            raise RuntimeError(
                f"incomplete download after {retries} attempts: {actual_bytes} != {expected_bytes}"
            )

    if not _complete_zip(part_path, expected_bytes, expected_sha256):
        raise RuntimeError(f"downloaded file is not the expected ZIP: {part_path}")
    os.replace(part_path, out_path)
    print(f"[done] verified {out_path} ({_human(expected_bytes)})")


def _extract_zip(
    zip_path: Path, out_dir: Path, only_members: list[str] | None = None
) -> None:
    if only_members is None:
        print(f"[extract] {zip_path} -> {out_dir}")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(out_dir)
        print("[done] extract all")
    else:
        with zipfile.ZipFile(zip_path, "r") as z:
            for member in only_members:
                print(f"[extract] member {member}")
                z.extract(member, out_dir)


def _find_in_zip(zip_path: Path, name: str) -> str | None:
    with zipfile.ZipFile(zip_path, "r") as z:
        for info in z.infolist():
            if info.filename.endswith(name):
                return info.filename
    return None


def _karpathy_contract(path: Path) -> tuple[bool, str]:
    if not path.is_file() or path.stat().st_size == 0:
        return False, "missing or empty"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"invalid JSON: {type(exc).__name__}: {exc}"

    if not isinstance(payload, dict):
        return False, "top-level JSON is not an object"
    images = payload.get("images")
    if not isinstance(images, list):
        return False, "images is not a list"
    if not all(isinstance(image, dict) for image in images):
        return False, "images contains a non-object entry"
    split_counts = Counter(str(image.get("split", "")) for image in images)
    sentence_count = sum(
        len(image.get("sentences", []))
        for image in images
        if isinstance(image.get("sentences", []), list)
    )
    if len(images) != EXPECTED_KARPATHY_IMAGES:
        return False, f"image count {len(images)} != {EXPECTED_KARPATHY_IMAGES}"
    if dict(split_counts) != EXPECTED_KARPATHY_SPLITS:
        return False, f"split counts {dict(split_counts)} != {EXPECTED_KARPATHY_SPLITS}"
    if sentence_count != EXPECTED_KARPATHY_SENTENCES:
        return (
            False,
            f"sentence count {sentence_count} != {EXPECTED_KARPATHY_SENTENCES}",
        )
    return True, "verified"


def _image_count(path: Path) -> int:
    return sum(1 for candidate in path.glob("*.jpg") if candidate.is_file())


def download_images_2014(
    root: Path,
    splits: list[str],
    skip_extract: bool,
    retries: int,
) -> None:
    for split in splits:
        if split not in IMAGES_2014:
            print(f"[warn] unknown split: {split}")
            continue
        url = IMAGES_2014[split]
        zip_out = root / f"{split}.zip"
        _download(
            url,
            zip_out,
            EXPECTED_ZIP_BYTES[split],
            retries=retries,
            expected_sha256=EXPECTED_ZIP_SHA256[split],
        )
        if not skip_extract:
            target_dir = root / split
            expected_count = EXPECTED_IMAGE_COUNTS[split]
            existing_count = _image_count(target_dir) if target_dir.is_dir() else 0
            if existing_count == expected_count:
                print(f"[skip] verified {target_dir}: {existing_count} images")
                continue
            if existing_count:
                print(
                    f"[repair] {target_dir} has {existing_count}/{expected_count} images; "
                    "extracting the verified archive"
                )
            _extract_zip(zip_out, root)
            final_count = _image_count(target_dir)
            if final_count != expected_count:
                raise RuntimeError(
                    f"image count mismatch for {split}: {final_count} != {expected_count}"
                )
            print(f"[verify] {target_dir}: {final_count} images")


def download_karpathy_json(root: Path, skip_extract: bool, retries: int) -> Path:
    zip_out = root / "karpathy" / "caption_datasets.zip"
    _download(
        KARPATHY_ZIP,
        zip_out,
        EXPECTED_ZIP_BYTES["karpathy"],
        retries=retries,
        expected_sha256=EXPECTED_ZIP_SHA256["karpathy"],
    )
    json_out = root / "karpathy" / "dataset_coco.json"
    valid, detail = _karpathy_contract(json_out)
    if valid:
        print(f"[skip] verified {json_out}")
        return json_out
    if skip_extract:
        print(f"[info] skip_extract set; Karpathy JSON is not ready: {detail}")
        return json_out
    if json_out.exists():
        print(f"[repair] replacing invalid Karpathy JSON ({detail}): {json_out}")
    member = _find_in_zip(zip_out, "dataset_coco.json")
    if member is None:
        raise RuntimeError("dataset_coco.json not found inside caption_datasets.zip")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    part_path = json_out.with_suffix(f"{json_out.suffix}.part")
    with zipfile.ZipFile(zip_out, "r") as archive:
        print(f"[extract] {member} -> {part_path}")
        with archive.open(member, "r") as source, part_path.open("wb") as target:
            shutil.copyfileobj(source, target, length=1 << 20)
    valid, detail = _karpathy_contract(part_path)
    if not valid:
        raise RuntimeError(f"extracted Karpathy JSON failed validation: {detail}")
    os.replace(part_path, json_out)
    print(f"[done] verified Karpathy JSON -> {json_out}")
    return json_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download COCO 2014 + Karpathy JSON")
    parser.add_argument("--root", type=Path, default=Path("data/eval/coco"))
    parser.add_argument(
        "--splits",
        nargs="*",
        default=["train2014", "val2014"],
        help="Image splits to download",
    )
    parser.add_argument(
        "--json-only", action="store_true", help="Download only Karpathy JSON"
    )
    parser.add_argument(
        "--skip-extract", action="store_true", help="Do not extract zip files"
    )
    parser.add_argument(
        "--retries", type=int, default=5, help="Maximum attempts per archive"
    )
    args = parser.parse_args()

    if args.retries < 1:
        parser.error("--retries must be at least 1")

    root = args.root
    root.mkdir(parents=True, exist_ok=True)

    if not args.json_only:
        download_images_2014(root, list(args.splits), args.skip_extract, args.retries)
    json_path = download_karpathy_json(root, args.skip_extract, args.retries)
    print("\nSummary:")
    if not args.json_only:
        for split in args.splits:
            print(f"  images: {split}: {(root / split)}")
    print(f"  karpathy json: {json_path}")


if __name__ == "__main__":
    # Avoid torch import to keep this lightweight
    sys.exit(main())
