"""Draw ground-truth boxes for a few validation images (label sanity check)."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "dataset" / "images" / "val"
LBL_DIR = ROOT / "data" / "dataset" / "labels" / "val"
OUT = ROOT / "runs" / "preview_gt.png"
NAMES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]
COLORS = ["#2e7d32", "#c62828", "#1565c0", "#6a1b9a", "#ef6c00", "#00838f"]


def main() -> None:
    files = sorted(IMG_DIR.glob("*.jpg"))
    rng = random.Random(3)
    picked = rng.sample(files, 6)
    thumbs = []
    for path in picked:
        img = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(img)
        label = LBL_DIR / (path.stem + ".txt")
        if label.is_file():
            for line in label.read_text().splitlines():
                cls, cx, cy, w, h = line.split()
                cls = int(cls)
                W, H = img.size
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
                draw.rectangle(box, outline=COLORS[cls], width=3)
                draw.text((box[0] + 4, box[1] + 3), NAMES[cls], fill=COLORS[cls])
        img.thumbnail((320, 320))
        thumbs.append(img)

    cols, rows = 3, 2
    cell = (330, 330)
    sheet = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    for i, im in enumerate(thumbs):
        x = (i % cols) * cell[0] + 5
        y = (i // cols) * cell[1] + 5
        sheet.paste(im, (x, y))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
