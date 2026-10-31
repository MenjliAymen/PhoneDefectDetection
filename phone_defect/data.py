"""Dataset loading and preprocessing."""
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Scratches are annotated as yellow strokes on a black mask image.
YELLOW_LOW = (20, 100, 100)
YELLOW_HIGH = (30, 255, 255)


def read_image(path):
    """Read an image as RGB uint8. Works with non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def annotation_to_binary(mask_rgb):
    """Convert a yellow-stroke annotation into a 0/1 mask."""
    hsv = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2HSV)
    return (cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH) > 0).astype(np.uint8)


def resize_image(img, size):
    """Resize an RGB image to (width, height) = size."""
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def resize_mask(mask, size, min_coverage=0.1):
    """Downscale a thin-line mask without erasing it.

    Bilinear/nearest resizing drops most 3-5 px wide scratches when going from
    1920x1080 down to a few hundred pixels. Area interpolation keeps the
    fraction of each output pixel that is covered, which we then threshold.
    """
    area = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return (area > min_coverage).astype(np.uint8)


def list_pairs(image_dir, mask_dir):
    """Return (image_path, mask_path) pairs that exist in both folders."""
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    masks = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    pairs = []
    for img in sorted(image_dir.iterdir()):
        if img.suffix.lower() in IMAGE_EXTS and img.stem in masks:
            pairs.append((img, masks[img.stem]))
    return pairs


def load_dataset(image_dir, mask_dir, size, cache_path=None):
    """Load all pairs resized to `size`, as uint8 arrays X (N,H,W,3) and Y (N,H,W,1).

    Decoding hundreds of full-HD images is slow, so results are cached to an
    .npz file keyed by the target size.
    """
    if cache_path and Path(cache_path).exists():
        cached = np.load(cache_path)
        if tuple(cached["size"]) == tuple(size):
            return cached["X"], cached["Y"], list(cached["names"])

    pairs = list_pairs(image_dir, mask_dir)
    if not pairs:
        raise FileNotFoundError(f"No matching image/mask pairs in {image_dir} and {mask_dir}")

    X, Y, names = [], [], []
    for i, (img_path, mask_path) in enumerate(pairs, 1):
        X.append(resize_image(read_image(img_path), size))
        Y.append(resize_mask(annotation_to_binary(read_image(mask_path)), size)[..., None])
        names.append(img_path.name)
        if i % 50 == 0 or i == len(pairs):
            print(f"  loaded {i}/{len(pairs)}")

    X, Y = np.stack(X), np.stack(Y)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, X=X, Y=Y, names=np.array(names), size=np.array(size))
    return X, Y, names
