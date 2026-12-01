"""Unified readers for AI4Boundaries Sentinel-2 NetCDF (.nc) and GeoTIFF (.tif) files.

Verified file structure on JRC AI4Boundaries Sentinel-2 chips:
  - Image (.nc, NetCDF-4 / HDF5):
      Keys: ['time', 'x', 'y', 'B2', 'B3', 'B4', 'B8', 'NDVI', 'spatial_ref']
      Each band has shape (6, 256, 256), float32, Mar-Aug 2019 monthly composites.
  - Mask (.tif, 4-band float32 LZW-compressed GeoTIFF):
      Shape: (256, 256, 4), float32
      Band 0: extent   (binary {0, 1})
      Band 1: boundary (binary {0, 1})
      Band 2: distance (float in [0, 1])
      Band 3: enum     (parcel instance ID, -10000 for background)

Includes a zero-dependency pure-Python TIFF LZW fallback decoder so GeoTIFF masks
can be read cleanly even when `rasterio` or `imagecodecs` is not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import h5py
import numpy as np
import tifffile


def _tiff_lzw_decode(data: bytes) -> bytes:
    """Decode a TIFF LZW (compression=5, MSB-first, 9-12 bit) strip/tile."""
    bits = int.from_bytes(data, "big")
    total_bits = len(data) * 8
    pos = 0
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    code_size = 9
    old_code = None

    while pos + code_size <= total_bits:
        shift = total_bits - pos - code_size
        code = (bits >> shift) & ((1 << code_size) - 1)
        pos += code_size

        if code == 256:  # Clear code
            table = [bytes([i]) for i in range(256)] + [b"", b""]
            code_size = 9
            old_code = None
            continue
        if code == 257:  # End of information
            break

        if old_code is None:
            out.extend(table[code])
            old_code = code
        else:
            if code < len(table):
                entry = table[code]
            elif code == len(table):
                entry = table[old_code] + table[old_code][:1]
            else:
                raise ValueError(f"Corrupt TIFF LZW stream: code={code}, table_len={len(table)}")
            out.extend(entry)
            table.append(table[old_code] + entry[:1])
            old_code = code
            if len(table) == 511:
                code_size = 10
            elif len(table) == 1023:
                code_size = 11
            elif len(table) == 2047:
                code_size = 12
    return bytes(out)


def read_sentinel2_nc(
    nc_path: str | Path,
    bands: Sequence[str] = ("B4", "B3", "B2", "B8"),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Read Sentinel-2 multi-temporal NetCDF chip into (T, C, H, W) float32 array.

    Default band order is (B4=Red, B3=Green, B2=Blue, B8=NIR), matching the
    project proposal. Also extracts spatial centroid (x_center, y_center) from
    coordinate arrays for geographic split auditing.
    """
    nc_path = Path(nc_path)
    with h5py.File(nc_path, "r") as f:
        missing = [b for b in bands if b not in f]
        if missing:
            raise KeyError(f"{nc_path.name} is missing bands {missing}; found {list(f.keys())}")

        # Each band is (T, H, W); stack -> (T, C, H, W)
        band_arrays = [np.asarray(f[b][:], dtype=np.float32) for b in bands]
        image = np.stack(band_arrays, axis=1)

        meta: Dict[str, float] = {}
        if "x" in f and "y" in f:
            x_arr = np.asarray(f["x"][:], dtype=np.float64)
            y_arr = np.asarray(f["y"][:], dtype=np.float64)
            meta["x_center"] = float(np.nanmean(x_arr))
            meta["y_center"] = float(np.nanmean(y_arr))
        if "time" in f:
            meta["num_timesteps"] = int(f["time"].shape[0])

    return image, meta


def read_mask_tif(tif_path: str | Path) -> np.ndarray:
    """Read AI4Boundaries 4-band GeoTIFF mask into (4, H, W) float32 array.

    Band order: [0: extent, 1: boundary, 2: distance, 3: enum].
    Tries rasterio -> tifffile -> built-in LZW fallback automatically.
    """
    tif_path = Path(tif_path)

    # Fast path 1: rasterio (if installed)
    try:
        import rasterio  # type: ignore

        with rasterio.open(tif_path) as src:
            arr = src.read().astype(np.float32)  # (C, H, W)
        return arr
    except ImportError:
        pass

    # Fast path 2: tifffile + imagecodecs (if available)
    try:
        arr = tifffile.imread(tif_path).astype(np.float32)
        if arr.ndim == 3 and arr.shape[-1] in (2, 3, 4) and arr.shape[0] not in (2, 3, 4):
            arr = np.transpose(arr, (2, 0, 1))
        return arr
    except ValueError as err:
        if "imagecodecs" not in str(err) and "COMPRESSION" not in str(err):
            raise

    # Pure-Python fallback for LZW-compressed uncompressed-predictor GeoTIFFs
    with tifffile.TiffFile(tif_path) as tf:
        page = tf.pages[0]
        if int(page.compression) != 5 or int(page.predictor) != 1:
            raise RuntimeError(
                f"Unsupported TIFF compression={page.compression}, predictor={page.predictor}. "
                "Install `imagecodecs` or `rasterio`."
            )
        raw = bytearray()
        with tif_path.open("rb") as fp:
            for offset, bytecount in zip(page.dataoffsets, page.databytecounts):
                fp.seek(offset)
                raw.extend(_tiff_lzw_decode(fp.read(bytecount)))
        arr = np.frombuffer(raw, dtype=page.dtype).reshape(page.shape).astype(np.float32)

    # Convert (H, W, C) -> (C, H, W)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = np.transpose(arr, (2, 0, 1))
    return arr


def clean_sentinel2_array(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """Replace NaN/Inf values with per-band temporal median and return invalid fraction."""
    invalid_mask = ~np.isfinite(image)
    invalid_frac = float(invalid_mask.mean())
    if invalid_frac == 0.0:
        return image, 0.0

    cleaned = image.copy()
    # Fill per (T, C) slice first, falling back to band-level median, then 0.0
    t_len, c_len = cleaned.shape[:2]
    for c in range(c_len):
        band_vals = cleaned[:, c]
        valid_band = band_vals[np.isfinite(band_vals)]
        band_fill = float(np.median(valid_band)) if valid_band.size > 0 else 0.0
        for t in range(t_len):
            sl = cleaned[t, c]
            bad = ~np.isfinite(sl)
            if bad.any():
                good = sl[~bad]
                fill = float(np.median(good)) if good.size > 0 else band_fill
                sl[bad] = fill
                cleaned[t, c] = sl
    return cleaned, invalid_frac
