"""
Prepare training images: resize eye crops to 224x224.

MRL Eye dataset images are already eye close-ups, so we resize directly.
Full-face images (if any) are center-cropped as fallback.
"""

import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CLASS_NAMES, CROPPED_DATA_DIR, PROCESSED_DATA_DIR


def crop_dataset():
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CROPPED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    stats = {cls: {"ok": 0, "skip": 0} for cls in CLASS_NAMES}

    for cls in CLASS_NAMES:
        src_dir = PROCESSED_DATA_DIR / cls
        dst_dir = CROPPED_DATA_DIR / cls
        dst_dir.mkdir(parents=True, exist_ok=True)

        images = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.png"))
        for img_path in tqdm(images, desc=f"Preparing {cls}"):
            img = cv2.imread(str(img_path))
            if img is None:
                stats[cls]["skip"] += 1
                continue

            h, w = img.shape[:2]
            if h > 256 or w > 256:
                size = min(h, w)
                y0 = (h - size) // 2
                x0 = (w - size) // 2
                img = img[y0:y0 + size, x0:x0 + size]

            resized = cv2.resize(img, (224, 224))
            cv2.imwrite(str(dst_dir / img_path.name), resized)
            stats[cls]["ok"] += 1

    print("\n=== Preparation complete ===")
    for cls in CLASS_NAMES:
        n = len(list((CROPPED_DATA_DIR / cls).glob("*.jpg"))) + len(
            list((CROPPED_DATA_DIR / cls).glob("*.png"))
        )
        print(f"  {cls}: {n} images (skipped: {stats[cls]['skip']})")
    print(f"\nTraining data at: {CROPPED_DATA_DIR}")


if __name__ == "__main__":
    crop_dataset()
