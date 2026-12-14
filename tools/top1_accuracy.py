"""按「用户实际体验」统计：最高分那个框的类别对不对。

mAP 是学术指标，用户看到的其实是"第一个结果对不对"。这个脚本统计：
  - top1 类别准确率：置信度最高的框，类别与 GT 一致的比例
  - top1 定位+类别都对的比率（IoU 0.5）
  - 按每图物体数分层
"""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMG_DIR = ROOT / "data" / "dataset" / "images" / "test"
LBL_DIR = ROOT / "data" / "dataset" / "labels" / "test"

BUCKETS = [(1, 1, "1 个"), (2, 4, "2-4 个"), (5, 9, "5-9 个"), (10, 10**9, "10 个以上")]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / (ua + 1e-9)


def load_gt(p: Path, w, h):
    out = []
    if not p.is_file():
        return out
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        out.append((c, [cx * w - bw * w / 2, cy * h - bh * h / 2, cx * w + bw * w / 2, cy * h + bh * h / 2]))
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "trash_best.pt"))
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=400)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    files = sorted(IMG_DIR.glob("*.jpg"))
    random.Random(0).shuffle(files)
    files = files[: args.limit]

    stats = defaultdict(lambda: {"n": 0, "cls_ok": 0, "loc_ok": 0, "empty": 0})
    for path in files:
        w, h = Image.open(path).size
        gt = load_gt(LBL_DIR / (path.stem + ".txt"), w, h)
        res = model.predict(source=str(path), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        n = len(gt)
        bucket = next(name for lo, hi, name in BUCKETS if lo <= n <= hi)
        st = stats[bucket]
        st["n"] += 1
        if not len(res.boxes):
            st["empty"] += 1
            continue
        order = (-res.boxes.conf.cpu().numpy()).argsort()
        i = int(order[0])
        cls = int(res.boxes.cls[i])
        box = [float(v) for v in res.boxes.xyxy[i]]
        best_iou = max((iou(box, gb) for gc, gb in gt if gc == cls), default=0.0)
        if any(gc == cls for gc, _ in gt):
            st["cls_ok"] += 1
        if best_iou >= 0.5:
            st["loc_ok"] += 1

    print(f"\nweights={Path(args.weights).name} imgsz={args.imgsz} conf={args.conf} images={len(files)}")
    print(f"{'每图物体数':<10}{'图片':>6}{'top1类别对':>11}{'类别+定位都对':>14}{'无检出':>8}")
    for _, _, name in BUCKETS:
        st = stats[name]
        if not st["n"]:
            continue
        print(
            f"{name:<10}{st['n']:>6}{st['cls_ok'] / st['n']:>10.1%}"
            f"{st['loc_ok'] / st['n']:>13.1%}{st['empty'] / st['n']:>8.1%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
