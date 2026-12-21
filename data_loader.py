"""
Dataset Loader & Preparation Script for the 195-Country World Flag Recognition System.

Supports two verified modes:
1. Default (FlagCDN public-domain / Wikimedia-sourced official flags):
   - Downloads official flag PNGs for all 195 countries from https://flagcdn.com
     (193 UN member states + Vatican City + Palestine).
   - Validates every image, converts RGBA/palette images cleanly to 3-channel RGB,
     checks for duplicate file hashes across countries (e.g., Monaco vs. Indonesia),
     and prepares `dataset/train/`, `dataset/validation/`, and `dataset/test/`.
   - Saves the ordered 195-class label mapping to `model/class_names.json`.

   SCIENTIFIC HONESTY NOTE:
   FlagCDN provides 1 canonical flat flag design per country, not multiple
   independent outdoor photographs.
     - `dataset/train/` contains the real canonical PNGs (augmented on-the-fly during training).
     - `dataset/validation/` and `dataset/test/` hold seed-isolated degraded variants
       (lighting, contrast, mild rotation, blur, sensor noise, JPEG compression) to evaluate
       robustness on unseen degraded captures — clearly documented as derived from canonical
       official flags, NOT independent field photographs.

2. Local multi-image dataset mode (`--local-dir path/to/country_folders`):
   - Accepts a folder structured as `local_dir/<Country Name>/*.{png,jpg,jpeg}`.
   - Removes exact duplicate images using MD5 hashing before splitting (prevents data leakage).
   - Splits each country into 70% train / 15% validation / 15% test.
   - Verifies coverage across the 195 supported countries and saves `model/class_names.json`.

Windows usage:
    python src/data_loader.py
    python src/data_loader.py --local-dir "C:\\path\\to\\flag_photos"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.countries import get_countries, validate_country_scope

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
TRAIN_DIR = PROJECT_ROOT / "dataset" / "train"
VAL_DIR = PROJECT_ROOT / "dataset" / "validation"
TEST_DIR = PROJECT_ROOT / "dataset" / "test"
MODEL_DIR = PROJECT_ROOT / "model"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

FLAGCDN_BASE_URL = "https://flagcdn.com"


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def md5_file(path: Path) -> str:
    return md5_bytes(path.read_bytes())


def convert_to_clean_rgb(
    img: Image.Image,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Safely convert any image mode (RGBA, LA, P, L, CMYK) to 3-channel RGB."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, bg_color)
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return img.convert("RGB")


def pad_to_standard_canvas(
    img: Image.Image,
    size: tuple[int, int] = (320, 213),
    bg_color: tuple[int, int, int] = (245, 245, 245),
) -> Image.Image:
    """Resize preserving aspect ratio (important for Nepal, Switzerland) and center on canvas."""
    target_w, target_h = size
    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError("Invalid image with zero dimension.")
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), bg_color)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def download_flagcdn_raw(width: str = "w640", force: bool = False) -> dict[str, Path]:
    """Download official flag PNGs for all 195 countries into `dataset/raw/<country>/`."""
    validate_country_scope()
    countries = get_countries()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "WorldFlagRecognitionAcademicProject/1.0"})

    downloaded: dict[str, Path] = {}
    failed: list[tuple[str, str, str]] = []
    hash_to_countries: dict[str, list[str]] = defaultdict(list)

    print(f"Downloading {len(countries)} official flag PNGs from FlagCDN ({width})...")
    for idx, (code, name) in enumerate(countries.items(), start=1):
        country_dir = RAW_DIR / name
        country_dir.mkdir(parents=True, exist_ok=True)
        out_path = country_dir / f"{code}_{width}.png"

        if out_path.exists() and not force:
            downloaded[name] = out_path
            hash_to_countries[md5_file(out_path)].append(name)
            continue

        url = f"{FLAGCDN_BASE_URL}/{width}/{code}.png"
        ok = False
        last_err = ""
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=20)
                if resp.status_code == 200:
                    img = Image.open(BytesIO(resp.content))
                    img.load()
                    rgb = convert_to_clean_rgb(img)
                    rgb.save(out_path, format="PNG")
                    downloaded[name] = out_path
                    hash_to_countries[md5_file(out_path)].append(name)
                    ok = True
                    break
                last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.5 * (attempt + 1))

        if not ok:
            failed.append((code, name, last_err))
            print(f"  [ERROR] Failed {name} ({code}): {last_err}")

        if idx % 25 == 0 or idx == len(countries):
            print(f"  Progress: {idx}/{len(countries)} flags processed...")

    identical_groups = [names for names in hash_to_countries.values() if len(names) > 1]
    if identical_groups:
        print("\n[NOTE] Countries sharing identical/near-identical raw PNGs:")
        for grp in identical_groups:
            print(f"  - {', '.join(grp)}")

    if failed:
        print(f"\n[WARNING] {len(failed)} flag(s) failed to download. Check your internet connection.")
        sys.exit(1)

    print(f"\nSuccessfully verified {len(downloaded)}/195 official flag PNGs in {RAW_DIR}")
    return downloaded


def create_perturbed_variant(
    base_img: Image.Image,
    rng: random.Random,
    np_rng: np.random.Generator,
    strength: str = "val",
) -> Image.Image:
    """
    Apply identity-preserving capture variations (never flips or hue-swaps flags).
    """
    img = base_img.copy().convert("RGB")
    w, h = img.size

    if strength == "val":
        rot_max = 3.0
        bright_range = (0.88, 1.12)
        contrast_range = (0.90, 1.12)
        noise_std = 3.5
        blur_prob = 0.25
        jpeg_quality = rng.randint(70, 95)
        crop_frac = 0.04
    else:
        rot_max = 6.0
        bright_range = (0.78, 1.22)
        contrast_range = (0.82, 1.20)
        noise_std = 6.5
        blur_prob = 0.45
        jpeg_quality = rng.randint(45, 85)
        crop_frac = 0.07

    angle = rng.uniform(-rot_max, rot_max)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(235, 235, 235))

    if rng.random() < 0.5:
        dx = int(w * rng.uniform(0.0, crop_frac))
        dy = int(h * rng.uniform(0.0, crop_frac))
        if w - 2 * dx > 20 and h - 2 * dy > 20:
            img = img.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.Resampling.BILINEAR)
    else:
        pad_x = int(w * rng.uniform(0.01, crop_frac + 0.02))
        pad_y = int(h * rng.uniform(0.01, crop_frac + 0.02))
        bg = tuple(int(v) for v in np_rng.integers(200, 250, size=3))
        padded = Image.new("RGB", (w + 2 * pad_x, h + 2 * pad_y), bg)
        padded.paste(img, (pad_x, pad_y))
        img = padded.resize((w, h), Image.Resampling.BILINEAR)

    img = ImageEnhance.Brightness(img).enhance(rng.uniform(*bright_range))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(*contrast_range))

    if rng.random() < blur_prob:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))

    arr = np.asarray(img, dtype=np.float32)
    noise = np_rng.normal(0.0, noise_std, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def clear_split_dirs() -> None:
    """Safely recreate train/validation/test directories."""
    for split_dir in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)


def build_flagcdn_splits(
    downloaded: dict[str, Path],
    val_per_class: int = 3,
    test_per_class: int = 3,
) -> None:
    """Prepare train/validation/test folders from canonical FlagCDN PNGs."""
    clear_split_dirs()
    val_rng = random.Random(101)
    val_np_rng = np.random.default_rng(101)
    test_rng = random.Random(202)
    test_np_rng = np.random.default_rng(202)

    print(
        f"\nBuilding dataset directories "
        f"(train=canonical + padded, val={val_per_class}/class, test={test_per_class}/class)..."
    )
    for name in sorted(downloaded.keys()):
        base_img = Image.open(downloaded[name]).convert("RGB")

        t_dir = TRAIN_DIR / name
        v_dir = VAL_DIR / name
        te_dir = TEST_DIR / name
        t_dir.mkdir(parents=True, exist_ok=True)
        v_dir.mkdir(parents=True, exist_ok=True)
        te_dir.mkdir(parents=True, exist_ok=True)

        base_img.save(t_dir / "canonical.png", format="PNG")
        pad_to_standard_canvas(base_img, size=(320, 213)).save(t_dir / "canonical_padded.png", format="PNG")

        for i in range(val_per_class):
            create_perturbed_variant(base_img, val_rng, val_np_rng, strength="val").save(
                v_dir / f"val_{i + 1}.jpg", format="JPEG", quality=92
            )

        for i in range(test_per_class):
            create_perturbed_variant(base_img, test_rng, test_np_rng, strength="test").save(
                te_dir / f"test_{i + 1}.jpg", format="JPEG", quality=92
            )

    save_class_names(sorted(downloaded.keys()), source="flagcdn_canonical_195")
    print("\n[SCIENTIFIC HONESTY NOTE]")
    print("  FlagCDN provides 1 canonical official design per country (not independent field photos).")
    print("  - `dataset/train` holds the real official PNGs (augmented on-the-fly during training).")
    print("  - `dataset/validation` and `dataset/test` hold seed-isolated degraded versions")
    print("    (lighting, blur, noise, rotation, JPEG compression) to test robustness.")
    print("  - For true real-world photo splits (70/15/15), pass a local folder via `--local-dir`.")


def build_local_multi_image_splits(
    local_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """
    Create a leakage-free 70/15/15 split from a local multi-image directory
    structured as `local_dir/<Country Name>/*.{png,jpg,jpeg}` with MD5 deduplication.
    """
    if not local_dir.exists():
        raise FileNotFoundError(f"Local dataset directory not found: {local_dir}")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    allowed_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    clear_split_dirs()
    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    duplicates_removed = 0
    corrupted_skipped = 0
    class_names: list[str] = []

    country_dirs = sorted([d for d in local_dir.iterdir() if d.is_dir()], key=lambda d: d.name)
    if not country_dirs:
        raise ValueError(f"No country subfolders found in {local_dir}")

    for c_dir in country_dirs:
        unique_files: list[Path] = []
        for f in sorted(c_dir.iterdir()):
            if f.suffix.lower() not in allowed_exts:
                continue
            try:
                digest = md5_file(f)
                if digest in seen_hashes:
                    duplicates_removed += 1
                    continue
                with Image.open(f) as im:
                    im.verify()
                seen_hashes.add(digest)
                unique_files.append(f)
            except Exception:
                corrupted_skipped += 1

        if len(unique_files) < 3:
            print(f"  [WARNING] Skipping '{c_dir.name}': only {len(unique_files)} unique valid images.")
            continue

        rng.shuffle(unique_files)
        n = len(unique_files)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        splits = {
            TRAIN_DIR / c_dir.name: unique_files[:n_train],
            VAL_DIR / c_dir.name: unique_files[n_train : n_train + n_val],
            TEST_DIR / c_dir.name: unique_files[n_train + n_val :],
        }

        for dst_dir, files in splits.items():
            dst_dir.mkdir(parents=True, exist_ok=True)
            for idx, src_file in enumerate(files, start=1):
                with Image.open(src_file) as im:
                    convert_to_clean_rgb(im).save(dst_dir / f"img_{idx:04d}.png", format="PNG")

        class_names.append(c_dir.name)

    save_class_names(sorted(class_names), source=f"local_multi_image:{local_dir}")
    print(f"\nSplit complete for {len(class_names)} classes.")
    print(f"Duplicates removed (MD5): {duplicates_removed} | Corrupted skipped: {corrupted_skipped}")
    if len(class_names) != 195:
        print(f"[WARNING] Found {len(class_names)} classes (expected 195 countries).")


def save_class_names(class_names: list[str], source: str) -> None:
    """Save the ordered 195-class label mapping separately in `model/class_names.json`."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    countries = get_countries()
    name_to_code = {name: code for code, name in countries.items()}

    payload = {
        "num_classes": len(class_names),
        "source": source,
        "class_names": class_names,
        "iso_codes": {name: name_to_code.get(name, "") for name in class_names},
    }
    CLASS_NAMES_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(class_names)}-class label mapping to {CLASS_NAMES_PATH}")


def inspect_existing_dataset() -> dict[str, int]:
    """Return image counts across train/validation/test directories."""
    counts = {}
    for label, folder in (("train", TRAIN_DIR), ("validation", VAL_DIR), ("test", TEST_DIR)):
        if folder.exists():
            counts[label] = sum(
                1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
        else:
            counts[label] = 0
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the 195-country flag dataset.")
    parser.add_argument("--width", default="w640", choices=["w160", "w320", "w640", "w1280"], help="FlagCDN PNG width.")
    parser.add_argument("--val-per-class", type=int, default=3, help="Validation images per country (FlagCDN mode).")
    parser.add_argument("--test-per-class", type=int, default=3, help="Test images per country (FlagCDN mode).")
    parser.add_argument("--force", action="store_true", help="Re-download existing raw PNGs.")
    parser.add_argument("--local-dir", type=Path, default=None, help="Local multi-image dataset folder for 70/15/15 split.")
    args = parser.parse_args()

    if args.local_dir is not None:
        build_local_multi_image_splits(args.local_dir)
    else:
        downloaded = download_flagcdn_raw(width=args.width, force=args.force)
        build_flagcdn_splits(downloaded, val_per_class=args.val_per_class, test_per_class=args.test_per_class)


if __name__ == "__main__":
    main()
