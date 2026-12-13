"""Evaluate the detector as a function of how many objects are in the image.

Answers the practical question: "does it still work when a photo contains many
pieces of trash?"  For each test image we match predictions to ground truth at
IoU 0.5 and bucket the results by the number of GT boxes.

Run:  python tools/eval_by_count.py [--imgsz 416] [--limit 400]
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMG_DIR = ROOT / "data" / "dataset" / "images" / "test"
LBL_DIR = ROOT / "data" / "dataset" / "labels" / "test"
WEIGHTS = ROOT / "models" / "trash_best.pt"
BUCKETS = [(1, 1, "1 个"), (2, 4, "2-4 个"), (5, 9, "5-9 个"), (10, 10**9, "10 个以上")]


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


def load_gt(label_path: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    out = []
    if not label_path.is_file():
        return out
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        out.append((c, [cx * w - bw * w / 2, cy * h - bh * h / 2, cx * w + bw * w / 2, cy * h + bh * h / 2]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--weights", default=str(WEIGHTS))
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    files = sorted(IMG_DIR.glob("*.jpg"))
    random.Random(0).shuffle(files)
    files = files[: args.limit]

    stats = defaultdict(lambda: {"images": 0, "gt": 0, "tp": 0, "pred": 0})

    for path in files:
        from PIL import Image

        w, h = Image.open(path).size
        gt = load_gt(LBL_DIR / (path.stem + ".txt"), w, h)
        res = model.predict(source=str(path), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        preds = [
            (int(b.cls[0]), [float(v) for v in b.xyxy[0]])
            for b in res.boxes
        ]
        n = len(gt)
        bucket = next(name for lo, hi, name in BUCKETS if lo <= n <= hi)
        st = stats[bucket]
        st["images"] += 1
        st["gt"] += n
        st["pred"] += len(preds)

        used = set()
        for cls, box in gt:
            best, best_j = 0.0, -1
            for j, (pcls, pbox) in enumerate(preds):
                if j in used or pcls != cls:
                    continue
                v = iou(box, pbox)
                if v > best:
                    best, best_j = v, j
            if best >= 0.5:
                st["tp"] += 1
                used.add(best_j)

    print(f"\nweights={Path(args.weights).name}  imgsz={args.imgsz}  conf={args.conf}  images={len(files)}")
    print(f"{'每图物体数':<10}{'图片':>6}{'标注框':>8}{'检出框':>8}{'召回率':>9}{'精确率':>9}{'平均每图检出':>12}")
    for _, _, name in BUCKETS:
        st = stats[name]
        if not st["images"]:
            continue
        recall = st["tp"] / st["gt"] if st["gt"] else 0
        precision = st["tp"] / st["pred"] if st["pred"] else 0
        print(
            f"{name:<10}{st['images']:>6}{st['gt']:>8}{st['pred']:>8}"
            f"{recall:>9.1%}{precision:>9.1%}{st['pred'] / st['images']:>12.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
