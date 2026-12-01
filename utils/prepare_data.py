"""Consistent data download, quality check, geographic split, and cropping script.

Implements the proposal's shared preprocessing pipeline for AI4Boundaries:
  1. Loads the official JRC Sentinel-2 split index CSV
     (`ai4boundaries_ftp_urls_sentinel2_split.csv`), downloading it if absent.
  2. Filters to a single European region (default: NL; supports AT, ES, FR, LU, NL, SE, SI)
     and drops any rows with missing (`NA`) split tags.
  3. Deterministically selects up to `--max-train`, `--max-val`, `--max-test` chips
     BEFORE downloading or cropping, preserving strict chip-level geographic
     separation (no location can ever span two splits).
  4. Downloads raw NetCDF (.nc) and GeoTIFF (.tif) files in parallel (resumable).
  5. Validates spatial/temporal dimensions (T=6, H=W=256), cleans occasional NaNs,
     and drops chips with excessive invalid pixels or empty masks.
  6. Crops each 256x256 chip into non-overlapping `crop_size x crop_size` tiles
     (4 tiles of 128x128 per chip by default) and writes compressed `.npz` files
     under `data/subset_<REGION>/{train,val,test}/`.
  7. Computes per-band normalization statistics strictly on the `train` split
     (zero data leakage) and writes `normalization_stats.json`, `manifest.csv`,
     and `split_summary.json`.

Usage examples:
  # Small pilot subset for fast sequential debugging (24 train / 6 val / 6 test chips -> 96/24/24 crops)
  python -m utils.prepare_data --region NL --max-train 24 --max-val 6 --max-test 6 --crop-size 128

  # Scale up to full regional subset (e.g., ~650 ES chips or 900 NL chips)
  python -m utils.prepare_data --region NL --max-train 600 --max-val 150 --max-test 150 --crop-size 128
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from utils.io_readers import clean_sentinel2_array, read_mask_tif, read_sentinel2_nc

INDEX_CSV_URL = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/"
    "sentinel2/ai4boundaries_ftp_urls_sentinel2_split.csv"
)
VALID_REGIONS = ("AT", "ES", "FR", "LU", "NL", "SE", "SI")
DEFAULT_BANDS = ("B4", "B3", "B2", "B8")  # R, G, B, NIR


def download_file(url: str, dest: Path, timeout: int = 60, retries: int = 3) -> Path:
    """Download a file to `dest` with resume/skip-if-exists and retry logic."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ELEC576-AI4Boundaries/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_path.replace(dest)
            return dest
        except Exception as err:
            last_err = err
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def load_region_index(
    index_csv: Path,
    region: str,
    max_per_split: Dict[str, int],
    seed: int = 42,
) -> Dict[str, List[dict]]:
    """Filter official split CSV to one region and sample chips deterministically."""
    if not index_csv.exists():
        print(f"Downloading AI4Boundaries Sentinel-2 split index to {index_csv}...")
        download_file(INDEX_CSV_URL, index_csv)

    buckets: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    with index_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fid = row["file_id"].strip()
            split = row["split"].strip().lower()
            if not fid.startswith(f"{region}_"):
                continue
            if split not in buckets:
                continue
            buckets[split].append(row)

    # Sort by file_id first for deterministic shuffling regardless of CSV row order
    rng = random.Random(seed)
    selected: Dict[str, List[dict]] = {}
    for split in ("train", "val", "test"):
        rows = sorted(buckets[split], key=lambda r: r["file_id"])
        rng.shuffle(rows)
        limit = max_per_split[split]
        selected[split] = rows[:limit] if limit > 0 else rows

    # Sanity audit: zero file_id overlap across splits
    ids_train = {r["file_id"] for r in selected["train"]}
    ids_val = {r["file_id"] for r in selected["val"]}
    ids_test = {r["file_id"] for r in selected["test"]}
    assert not (ids_train & ids_val), "Leakage detected between train and val!"
    assert not (ids_train & ids_test), "Leakage detected between train and test!"
    assert not (ids_val & ids_test), "Leakage detected between val and test!"
    return selected


def tile_chip(
    image: np.ndarray,
    mask: np.ndarray,
    crop_size: int,
) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """Split (T, C, H, W) image and (2, H, W) mask into non-overlapping crops."""
    _, _, h, w = image.shape
    if crop_size > h or crop_size > w or h % crop_size != 0 or w % crop_size != 0:
        raise ValueError(f"crop_size={crop_size} must evenly divide chip size {(h, w)}")

    crops = []
    for r in range(0, h, crop_size):
        for c in range(0, w, crop_size):
            img_crop = image[:, :, r : r + crop_size, c : c + crop_size]
            msk_crop = mask[:, r : r + crop_size, c : c + crop_size]
            crops.append((r, c, img_crop, msk_crop))
    return crops


def _process_one_chip(
    row: dict,
    split: str,
    raw_dir: Path,
    out_split_dir: Path,
    crop_size: int,
    max_invalid_frac: float,
    min_extent_frac: float,
    cleanup_raw: bool = False,
) -> Tuple[List[dict], dict | None]:
    """Download, validate, crop, and save one Sentinel-2 chip + mask pair."""
    fid = row["file_id"].strip()
    img_url = row["sentinel2_images_file_url"].strip()
    msk_url = row["sentinel2_masks_file_url"].strip()

    nc_path = raw_dir / "images" / Path(img_url).name
    tif_path = raw_dir / "masks" / Path(msk_url).name

    try:
        download_file(img_url, nc_path)
        download_file(msk_url, tif_path)

        image, meta = read_sentinel2_nc(nc_path, bands=DEFAULT_BANDS)
        raw_mask = read_mask_tif(tif_path)

        # Validate shapes
        if image.ndim != 4 or image.shape[0] != 6 or image.shape[1] != 4:
            return [], {"file_id": fid, "reason": f"unexpected image shape {image.shape}"}
        if raw_mask.ndim != 3 or raw_mask.shape[0] < 2 or raw_mask.shape[1:] != image.shape[2:]:
            return [], {"file_id": fid, "reason": f"unexpected mask shape {raw_mask.shape}"}

        image, invalid_frac = clean_sentinel2_array(image)
        if invalid_frac > max_invalid_frac:
            return [], {"file_id": fid, "reason": f"invalid_frac={invalid_frac:.3f} > {max_invalid_frac}"}

        # Targets: channel 0 = extent (binary), channel 1 = boundary (binary)
        extent = (np.nan_to_num(raw_mask[0], nan=0.0) > 0.5).astype(np.uint8)
        boundary = (np.nan_to_num(raw_mask[1], nan=0.0) > 0.5).astype(np.uint8)
        mask_2ch = np.stack([extent, boundary], axis=0)

        records: List[dict] = []
        for r, c, img_crop, msk_crop in tile_chip(image, mask_2ch, crop_size=crop_size):
            ext_frac = float(msk_crop[0].mean())
            bnd_frac = float(msk_crop[1].mean())
            if ext_frac < min_extent_frac:
                continue

            sample_id = f"{fid}_r{r}_c{c}"
            npz_path = out_split_dir / f"{sample_id}.npz"
            np.savez_compressed(
                npz_path,
                image=img_crop.astype(np.float16),  # (6, 4, H, W) compact storage; cast to float32 on load
                mask=msk_crop.astype(np.uint8),     # (2, H, W) binary {0, 1}
            )
            records.append(
                {
                    "sample_id": sample_id,
                    "file_id": fid,
                    "split": split,
                    "row_offset": r,
                    "col_offset": c,
                    "rel_path": f"{split}/{sample_id}.npz",
                    "x_center": meta.get("x_center", ""),
                    "y_center": meta.get("y_center", ""),
                    "invalid_frac": round(invalid_frac, 6),
                    "extent_frac": round(ext_frac, 6),
                    "boundary_frac": round(bnd_frac, 6),
                }
            )

        if not records:
            return [], {"file_id": fid, "reason": "all crops below min_extent_frac"}
        return records, None
    finally:
        if cleanup_raw:
            nc_path.unlink(missing_ok=True)
            tif_path.unlink(missing_ok=True)


def compute_train_stats(out_dir: Path, train_records: List[dict]) -> dict:
    """Compute per-band mean, std, and percentiles strictly on the train split."""
    n_bands = len(DEFAULT_BANDS)
    sum_c = np.zeros(n_bands, dtype=np.float64)
    sum_sq_c = np.zeros(n_bands, dtype=np.float64)
    pixel_count = 0
    extent_pos = 0.0
    boundary_pos = 0.0
    mask_pixels = 0

    sample_vals = [[] for _ in range(n_bands)]
    rng = np.random.default_rng(42)

    for rec in train_records:
        data = np.load(out_dir / rec["rel_path"])
        img = data["image"].astype(np.float64)  # (6, 4, H, W)
        msk = data["mask"].astype(np.float64)   # (2, H, W)

        # Accumulate per-band stats over (T, H, W)
        t_len, _, h, w = img.shape
        flat = img.transpose(1, 0, 2, 3).reshape(n_bands, -1)
        sum_c += flat.sum(axis=1)
        sum_sq_c += (flat ** 2).sum(axis=1)
        pixel_count += t_len * h * w

        # Subsample pixels for robust p2/p98 visualization scaling
        idx = rng.choice(flat.shape[1], size=min(2048, flat.shape[1]), replace=False)
        for b in range(n_bands):
            sample_vals[b].append(flat[b, idx])

        extent_pos += float(msk[0].sum())
        boundary_pos += float(msk[1].sum())
        mask_pixels += h * w

    mean = sum_c / max(pixel_count, 1)
    var = np.maximum(sum_sq_c / max(pixel_count, 1) - mean ** 2, 1e-8)
    std = np.sqrt(var)
    p2 = [float(np.percentile(np.concatenate(v), 2)) for v in sample_vals]
    p98 = [float(np.percentile(np.concatenate(v), 98)) for v in sample_vals]

    ext_rate = extent_pos / max(mask_pixels, 1)
    bnd_rate = boundary_pos / max(mask_pixels, 1)

    return {
        "bands": list(DEFAULT_BANDS),
        "mean": [round(float(x), 4) for x in mean],
        "std": [round(float(x), 4) for x in std],
        "p2": [round(float(x), 4) for x in p2],
        "p98": [round(float(x), 4) for x in p98],
        "train_extent_pos_rate": round(ext_rate, 6),
        "train_boundary_pos_rate": round(bnd_rate, 6),
        "recommended_boundary_pos_weight": round(min((1.0 - bnd_rate) / max(bnd_rate, 1e-4), 10.0), 2),
        "num_train_samples": len(train_records),
    }


def generate_synthetic_subset(
    out_dir: Path,
    crop_size: int = 128,
    n_train: int = 32,
    n_val: int = 8,
    n_test: int = 8,
    seed: int = 42,
) -> None:
    """Create a tiny synthetic subset matching real .npz schema for offline smoke tests."""
    rng = np.random.default_rng(seed)
    all_records: List[dict] = []
    counts = {"train": n_train, "val": n_val, "test": n_test}

    for split, n_samples in counts.items():
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_samples):
            img = rng.normal(loc=1500.0, scale=400.0, size=(6, 4, crop_size, crop_size)).astype(np.float32)
            extent = np.zeros((crop_size, crop_size), dtype=np.float32)
            boundary = np.zeros((crop_size, crop_size), dtype=np.float32)
            # Draw 2-3 rectangular synthetic parcels with distinct seasonal trajectories
            for _ in range(3):
                r0 = int(rng.integers(8, crop_size // 2))
                c0 = int(rng.integers(8, crop_size // 2))
                r1 = int(rng.integers(r0 + 20, min(crop_size - 4, r0 + 64)))
                c1 = int(rng.integers(c0 + 20, min(crop_size - 4, c0 + 64)))
                extent[r0:r1, c0:c1] = 1.0
                boundary[r0 : r0 + 2, c0:c1] = 1.0
                boundary[r1 - 2 : r1, c0:c1] = 1.0
                boundary[r0:r1, c0 : c0 + 2] = 1.0
                boundary[r0:r1, c1 - 2 : c1] = 1.0
                # Inject temporal NIR signal inside parcel
                season = np.linspace(0.5, 2.0, 6, dtype=np.float32)[:, None, None, None]
                img[:, 3:4, r0:r1, c0:c1] += 1200.0 * season
            mask = np.stack([extent, boundary], axis=0)
            fid = f"SYN_{split}_{i:04d}"
            sample_id = f"{fid}_r0_c0"
            np.savez_compressed(split_dir / f"{sample_id}.npz", image=img, mask=mask)
            all_records.append(
                {
                    "sample_id": sample_id,
                    "file_id": fid,
                    "split": split,
                    "row_offset": 0,
                    "col_offset": 0,
                    "rel_path": f"{split}/{sample_id}.npz",
                    "x_center": float(i * 1000),
                    "y_center": float(i * 1000),
                    "invalid_frac": 0.0,
                    "extent_frac": round(float(extent.mean()), 6),
                    "boundary_frac": round(float(boundary.mean()), 6),
                }
            )

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    train_recs = [r for r in all_records if r["split"] == "train"]
    stats = compute_train_stats(out_dir, train_recs)
    (out_dir / "normalization_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    summary = {"region": "SYNTHETIC", "crop_size": crop_size, "counts": counts}
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Created synthetic subset at {out_dir} ({counts})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare one-region AI4Boundaries subset.")
    parser.add_argument("--region", type=str, default="NL", choices=VALID_REGIONS,
                        help="European NUTS-0 region code from AI4Boundaries (default: NL).")
    parser.add_argument("--max-train", type=int, default=24,
                        help="Max raw 256x256 chips for train split (0 = all chips in region).")
    parser.add_argument("--max-val", type=int, default=6,
                        help="Max raw 256x256 chips for val split (0 = all chips in region).")
    parser.add_argument("--max-test", type=int, default=6,
                        help="Max raw 256x256 chips for test split (0 = all chips in region).")
    parser.add_argument("--crop-size", type=int, default=128, choices=[128, 256],
                        help="Spatial crop size (128 -> 4 crops per chip; 256 -> full chip).")
    parser.add_argument("--max-invalid-frac", type=float, default=0.10,
                        help="Skip chips with more than this fraction of NaN/Inf pixels.")
    parser.add_argument("--min-extent-frac", type=float, default=0.01,
                        help="Skip crops with fewer than this fraction of agricultural extent pixels.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of concurrent download/preprocess threads.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-root", type=str, default="data/raw")
    parser.add_argument("--cleanup-raw", action="store_true",
                        help="Delete each raw .nc/.tif file immediately after cropping to save disk space.")
    parser.add_argument("--out-dir", type=str, default="",
                        help="Output subset folder (default: data/subset_<REGION>).")
    parser.add_argument("--index-csv", type=str,
                        default="data/metadata/ai4boundaries_ftp_urls_sentinel2_split.csv")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate an offline synthetic subset instead of downloading JRC data.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"data/subset_{args.region}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        generate_synthetic_subset(
            out_dir=out_dir,
            crop_size=args.crop_size,
            n_train=max(args.max_train, 16),
            n_val=max(args.max_val, 8),
            n_test=max(args.max_test, 8),
            seed=args.seed,
        )
        return

    raw_dir = Path(args.raw_root) / args.region
    index_csv = Path(args.index_csv)
    selected = load_region_index(
        index_csv=index_csv,
        region=args.region,
        max_per_split={"train": args.max_train, "val": args.max_val, "test": args.max_test},
        seed=args.seed,
    )

    print(
        f"Selected region={args.region} chips: "
        f"train={len(selected['train'])}, val={len(selected['val'])}, test={len(selected['test'])}"
    )

    all_records: List[dict] = []
    skipped: List[dict] = []

    for split in ("train", "val", "test"):
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        rows = selected[split]

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _process_one_chip,
                    row,
                    split,
                    raw_dir,
                    split_dir,
                    args.crop_size,
                    args.max_invalid_frac,
                    args.min_extent_frac,
                    args.cleanup_raw,
                )
                for row in rows
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Preparing {split}"):
                recs, skip_info = fut.result()
                all_records.extend(recs)
                if skip_info is not None:
                    skipped.append(skip_info)

    if not all_records:
        raise RuntimeError("No valid crops were produced! Check download connectivity or thresholds.")

    # Sort manifest deterministically
    all_records.sort(key=lambda r: (r["split"], r["sample_id"]))
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    # Audit chip-level geographic disjointness on final saved crops
    split_fids = {
        s: {r["file_id"] for r in all_records if r["split"] == s}
        for s in ("train", "val", "test")
    }
    assert not (split_fids["train"] & split_fids["val"]), "Chip leakage: train vs val"
    assert not (split_fids["train"] & split_fids["test"]), "Chip leakage: train vs test"
    assert not (split_fids["val"] & split_fids["test"]), "Chip leakage: val vs test"

    train_records = [r for r in all_records if r["split"] == "train"]
    stats = compute_train_stats(out_dir, train_records)
    (out_dir / "normalization_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    summary = {
        "region": args.region,
        "bands": list(DEFAULT_BANDS),
        "num_months": 6,
        "crop_size": args.crop_size,
        "seed": args.seed,
        "raw_chips_used": {s: len(split_fids[s]) for s in ("train", "val", "test")},
        "crops_per_split": {
            s: sum(1 for r in all_records if r["split"] == s) for s in ("train", "val", "test")
        },
        "skipped_chips": skipped,
        "zero_chip_leakage_verified": True,
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Subset Preparation Complete ===")
    print(json.dumps(summary, indent=2))
    print("\nTrain-only normalization stats:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
