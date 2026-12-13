"""Run the trained model on the demo samples and write an annotated contact sheet."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"
WEIGHTS = ROOT / "models" / "trash_best.pt"
OUT = ROOT / "runs" / "predictions.png"

CAT_COLORS = {
    "recyclable": (30, 136, 229),
    "hazardous": (229, 57, 53),
    "kitchen": (67, 160, 71),
    "other": (96, 125, 139),
}
CLASS_CN = {
    "biodegradable": "生物可降解物",
    "cardboard": "纸板",
    "glass": "玻璃",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
}
CLASS_CAT = {
    "biodegradable": "kitchen",
    "cardboard": "recyclable",
    "glass": "recyclable",
    "metal": "recyclable",
    "paper": "recyclable",
    "plastic": "recyclable",
}


def cjk_font(size: int = 16):
    """Pick a font that actually has Chinese glyphs."""
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    for name in candidates:
        if Path(name).is_file():
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    return ImageFont.load_default()


def main() -> int:
    from ultralytics import YOLO

    if not WEIGHTS.is_file():
        print(f"missing weights {WEIGHTS}")
        return 2
    model = YOLO(str(WEIGHTS))
    files = sorted(p for p in SAMPLES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:6]
    font = cjk_font(18)
    thumbs = []
    for path in files:
        image = Image.open(path).convert("RGB")
        result = model.predict(source=str(path), imgsz=512, conf=0.4, verbose=False)[0]
        draw = ImageDraw.Draw(image)
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            name = result.names[int(box.cls[0])]
            color = CAT_COLORS[CLASS_CAT[name]]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
            tag = f"{CLASS_CN[name]} {float(box.conf[0]) * 100:.0f}%"
            tw = int(draw.textlength(tag, font=font))
            th = 22
            draw.rectangle([x1, max(0, y1 - th), x1 + tw + 8, y1], fill=color)
            draw.text((x1 + 4, max(0, y1 - th + 2)), tag, fill="white", font=font)
        image.thumbnail((360, 360))
        thumbs.append(image)

    cols = 3
    rows = max(1, (len(thumbs) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * 370, rows * 380), "#f4f6f8")
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 370 + 5, (i // cols) * 380 + 5))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
