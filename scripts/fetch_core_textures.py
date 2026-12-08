#!/usr/bin/env python3
"""Fetch CC0 1K PBR texture maps for packs/core from ambientCG using Python 3 stdlib."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request
import zipfile

USER_AGENT = "Verdantor-Texture-Fetcher/1.0 (+https://ambientcg.com)"

# (local_prefix, ambientcg_asset_id)
CORE_ASSETS: tuple[tuple[str, str], ...] = (
    ("grass", "Grass004"),
    ("soil", "Ground037"),
    ("rock", "Rock035"),
    ("sand", "Ground054"),
    ("brick", "Bricks059"),
    ("stone", "PavingStones131"),
    ("wood", "Planks021"),
)

# (output_suffix, expected_ambientcg_suffix)
MAP_CHANNELS: tuple[tuple[str, str], ...] = (
    ("albedo", "_Color.jpg"),
    ("normal", "_NormalGL.jpg"),
    ("roughness", "_Roughness.jpg"),
    ("ao", "_AmbientOcclusion.jpg"),
)


def default_output_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "packs" / "core" / "textures"


def download_zip_bytes(asset_id: str, timeout_sec: float) -> bytes:
    url = f"https://ambientcg.com/get?file={asset_id}_1K-JPG.zip"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise RuntimeError(f"HTTP {status} from {url}")
            content_type = resp.headers.get("Content-Type", "")
            payload = resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP error {exc.code} downloading {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error downloading {url}: {exc.reason}") from exc

    if not zipfile.is_zipfile(io.BytesIO(payload)):
        raise RuntimeError(
            f"Response for {asset_id} is not a valid ZIP archive "
            f"(Content-Type={content_type!r}, size={len(payload)} B). "
            "Blocked or unexpected response; aborting without bypass."
        )
    return payload


def extract_maps(zip_bytes: bytes, prefix: str, asset_id: str, out_dir: Path) -> int:
    written_bytes = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        for out_suffix, zip_suffix in MAP_CHANNELS:
            matches = [n for n in names if n.endswith(zip_suffix)]
            if not matches:
                if out_suffix == "ao":
                    print(f"  [warn] {asset_id}: missing {zip_suffix}, client will auto-fill AO=255")
                    continue
                raise RuntimeError(f"{asset_id}: missing required map '{zip_suffix}' in archive")

            data = zf.read(matches[0])
            dest = out_dir / f"{prefix}_{out_suffix}.jpg"
            tmp = out_dir / f".{prefix}_{out_suffix}.jpg.tmp"
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            written_bytes += len(data)
    return written_bytes


def expected_files_present(prefix: str, out_dir: Path) -> bool:
    required = ("albedo", "normal", "roughness")
    for suffix in required:
        path = out_dir / f"{prefix}_{suffix}.jpg"
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download CC0 1K PBR textures for Verdantor packs/core from ambientCG."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_output_dir(),
        help="Destination directory for textures (default: packs/core/textures).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite textures even if they already exist.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-asset HTTP timeout in seconds (default: 60).",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped = 0
    total_bytes = 0

    for prefix, asset_id in CORE_ASSETS:
        if not args.force and expected_files_present(prefix, out_dir):
            print(f"[skip] {prefix} ({asset_id}) already present in {out_dir}")
            skipped += 1
            continue

        print(f"[fetch] {prefix} <- ambientCG {asset_id} (1K-JPG)...")
        zip_bytes = download_zip_bytes(asset_id, args.timeout)
        written = extract_maps(zip_bytes, prefix, asset_id, out_dir)
        total_bytes += written
        downloaded += 1
        print(f"  [ok] extracted {written / (1024 * 1024):.2f} MiB")

    print(
        f"Done: {downloaded} downloaded ({total_bytes / (1024 * 1024):.2f} MiB), "
        f"{skipped} skipped, target={out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
