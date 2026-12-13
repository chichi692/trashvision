"""Build a small, diverse set of demo images (one per material class)."""

from __future__ import annotations

import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "dataset" / "images" / "test"
LBL_DIR = ROOT / "data" / "dataset" / "labels" / "test"
SAMPLES = ROOT / "data" / "samples"
CLASSES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]
CN = {
    "biodegradable": "food",
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
}


def main() -> None:
    files = sorted(IMG_DIR.glob("*.jpg"))
    by_class: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        label = LBL_DIR / (path.stem + ".txt")
        if not label.is_file():
            continue
        lines = [ln for ln in label.read_text().splitlines() if ln.strip()]
        if not lines:
            continue
        main_cls = CLASSES[int(lines[0].split()[0])]
        if 1 <= len(lines) <= 4:  # clear single-object shots read best in a demo
            by_class[main_cls].append(path)

    rng = random.Random(5)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for old in SAMPLES.glob("*.jpg"):
        old.unlink()

    picked = 0
    for cls in CLASSES:
        pool = by_class.get(cls) or []
        if not pool:
            continue
        src = rng.choice(pool)
        picked += 1
        shutil.copy2(src, SAMPLES / f"sample_{picked:02d}_{CN[cls]}.jpg")
        print(f"sample_{picked:02d}_{CN[cls]}.jpg  <- {src.name}")
    print(f"total {picked}")


if __name__ == "__main__":
    main()
