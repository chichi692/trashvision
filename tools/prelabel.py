"""批量预标注：用现有模型给一个文件夹里的图片先生成 YOLO 标签。

用法：
    python tools/prelabel.py --src D:\\photos              # 结果写到 D:\\photos\\labels
    python tools/prelabel.py --src D:\\photos --conf 0.15  # 更宽松，召回更高（框更多）
    python tools/prelabel.py --src D:\\photos --overwrite  # 覆盖已有标签

产物：
    <src>/labels/<图片名>.txt    YOLO 格式（每行：类别 cx cy w h，均归一化）
    <src>/previews/<图片名>.jpg  画好框的预览图，方便快速翻看
    <src>/prelabels.json         统计信息

之后用 tools/label_server.py 打开网页逐张校对：
    python tools/label_server.py --dir D:\\photos
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COLORS = {
    "biodegradable": (67, 160, 71),
    "cardboard": (30, 136, 229),
    "glass": (21, 101, 192),
    "metal": (106, 27, 154),
    "paper": (239, 108, 0),
    "plastic": (0, 131, 143),
}


def cjk_font(size: int = 16):
    for name in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(name).is_file():
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    return ImageFont.load_default()


def main() -> int:
    ap = argparse.ArgumentParser(description="批量预标注")
    ap.add_argument("--src", required=True, help="图片文件夹")
    ap.add_argument("--weights", default=str(ROOT / "models" / "trash_best.pt"))
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--conf", type=float, default=0.20, help="预标注阈值，比正式推理低一些，宁可多框")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的标签")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        print(f"目录不存在：{src}")
        return 2
    images = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if not images:
        print(f"{src} 里没有图片")
        return 2

    from ultralytics import YOLO

    model = YOLO(args.weights)
    names = model.names
    labels_dir = src / "labels"
    previews_dir = src / "previews"
    labels_dir.mkdir(exist_ok=True)
    previews_dir.mkdir(exist_ok=True)
    font = cjk_font(16)

    done = skipped = empty = 0
    total_boxes = 0
    t0 = time.time()
    for i, path in enumerate(images, 1):
        label_path = labels_dir / (path.stem + ".txt")
        if label_path.exists() and not args.overwrite:
            skipped += 1
            continue
        res = model.predict(source=str(path), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        w, h = Image.open(path).size
        lines = []
        for box in res.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        total_boxes += len(lines)
        done += 1
        if not lines:
            empty += 1

        # 预览图
        img = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(img)
        for box, line in zip(res.boxes, lines):
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            cls_name = names[int(box.cls[0])]
            color = COLORS.get(cls_name, (120, 120, 120))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tag = f"{cls_name} {float(box.conf[0]) * 100:.0f}%"
            tw = int(draw.textlength(tag, font=font))
            draw.rectangle([x1, max(0, y1 - 20), x1 + tw + 6, y1], fill=color)
            draw.text((x1 + 3, max(0, y1 - 19)), tag, fill="white", font=font)
        img.thumbnail((900, 900))
        img.save(previews_dir / (path.stem + ".jpg"), quality=85)

        if i % 20 == 0 or i == len(images):
            print(f"  {i}/{len(images)}  框 {total_boxes}  用时 {time.time() - t0:.0f}s")

    report = {
        "images": len(images),
        "annotated": done,
        "skipped": skipped,
        "empty": empty,
        "boxes": total_boxes,
        "avg_boxes": round(total_boxes / done, 2) if done else 0,
        "conf": args.conf,
        "seconds": round(time.time() - t0, 1),
    }
    (src / "prelabels.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n下一步：python tools/label_server.py --dir \"{src}\"  然后浏览器打开 http://127.0.0.1:8100")
    return 0


if __name__ == "__main__":
    sys.exit(main())
