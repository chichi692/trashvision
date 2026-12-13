"""对比评测：整图推理 vs 切片（SAHI 风格）推理。

切片推理不重新训练模型：把图切成带重叠的 N×N 小块，每块单独放大到 416 检测，
再把框映射回原图、做一次按类别的 NMS 合并。目的是让小物体在每一块里“变大”。

用法:
    python tools/eval_tiled.py --grid 2 --overlap 0.2 --limit 400
    python tools/eval_tiled.py --grid 1                 # 整图基线
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMG_DIR = ROOT / "data" / "dataset" / "images" / "test"
LBL_DIR = ROOT / "data" / "dataset" / "labels" / "test"
BUCKETS = [(1, 1, "1 个"), (2, 4, "2-4 个"), (5, 9, "5-9 个"), (10, 10**9, "10 个以上")]


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / (ua + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float = 0.5,
        agnostic: bool = False) -> np.ndarray:
    keep: list[int] = []
    groups = [np.arange(len(boxes))] if agnostic else [np.where(classes == cls)[0] for cls in np.unique(classes)]
    for idx in groups:
        order = idx[np.argsort(-scores[idx])]
        while len(order):
            i = order[0]
            keep.append(int(i))
            rest = order[1:]
            if not len(rest):
                break
            ious = np.array([iou(boxes[i], boxes[j]) for j in rest])
            order = rest[ious <= iou_thr]
    return np.array(sorted(keep), dtype=int)


def tile_origins(w: int, h: int, grid: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Return (x0, y0, x1, y1) crops covering the image with the given grid/overlap."""
    tile_w = w / (grid - (grid - 1) * overlap)
    tile_h = h / (grid - (grid - 1) * overlap)
    step_x = tile_w * (1 - overlap)
    step_y = tile_h * (1 - overlap)
    out = []
    for gy in range(grid):
        for gx in range(grid):
            x0, y0 = int(round(gx * step_x)), int(round(gy * step_y))
            x1, y1 = int(round(x0 + tile_w)), int(round(y0 + tile_h))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 - x0 > 16 and y1 - y0 > 16:
                out.append((x0, y0, x1, y1))
    return out


def load_gt(label_path: Path, w: int, h: int):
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


def predict_image(model, img: np.ndarray, grid: int, overlap: float, imgsz: int, conf: float,
                  nms_iou: float = 0.5, agnostic: bool = False, full_pass: bool = True,
                  recover: bool = False, recover_iou: float = 0.35):
    """Detect with optional tiling. Returns (boxes, scores, classes) in original coords."""
    h, w = img.shape[:2]
    crops = [(0, 0, w, h)] if grid <= 1 else tile_origins(w, h, grid, overlap)
    if grid > 1 and full_pass:
        crops.append((0, 0, w, h))
    arrays = [img[y0:y1, x0:x1] for x0, y0, x1, y1 in crops]
    results = model.predict(source=arrays, imgsz=imgsz, conf=conf, verbose=False)

    boxes, scores, classes = [], [], []
    source_ids = []
    for si, ((x0, y0, _, _), res) in enumerate(zip(crops, results)):
        if res.boxes is None or not len(res.boxes):
            continue
        for box, sc, cl in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            boxes.append([box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0])
            scores.append(float(sc))
            classes.append(int(cl))
            source_ids.append(si)
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    boxes = np.array(boxes, dtype=np.float32)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    scores = np.array(scores, dtype=np.float32)
    classes = np.array(classes, dtype=int)
    source_ids = np.array(source_ids, dtype=int)

    if recover:
        # 整图这一路的结果作为基准，切片只补充“整图没覆盖到”的物体
        full_idx = source_ids == len(crops) - 1
        acc = list(np.where(full_idx)[0])
        for i in np.where(~full_idx)[0]:
            if acc and max(iou(boxes[i], boxes[j]) for j in acc) > recover_iou:
                continue
            acc.append(int(i))
        keep = np.array(sorted(acc), dtype=int)
    else:
        keep = nms(boxes, scores, classes, iou_thr=nms_iou, agnostic=agnostic)
    return boxes[keep], scores[keep], classes[keep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=2, help="1 = 整图基线")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.5, help="合并切片结果时的 NMS IoU 阈值")
    ap.add_argument("--agnostic", action="store_true", help="跨类别合并重复框")
    ap.add_argument("--no-full", action="store_true", help="不加整图这一路")
    ap.add_argument("--recover", action="store_true", help="整图结果为基准，切片只补充新物体")
    ap.add_argument("--recover-iou", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--upscale", type=int, default=1,
                    help="先把图片放大 N 倍（模拟手机高分辨率照片），GT 同步放大")
    ap.add_argument("--weights", default=str(ROOT / "models" / "trash_best.pt"))
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    files = sorted(IMG_DIR.glob("*.jpg"))
    random.Random(0).shuffle(files)
    files = files[: args.limit]

    stats = defaultdict(lambda: {"images": 0, "gt": 0, "tp": 0, "pred": 0})
    t_total = 0.0
    for path in files:
        img = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
        h, w = img.shape[:2]
        gt = load_gt(LBL_DIR / (path.stem + ".txt"), w, h)
        if args.upscale > 1:
            img = np.ascontiguousarray(np.kron(img, np.ones((args.upscale, args.upscale, 1), dtype=img.dtype)))
            h, w = img.shape[:2]
            gt = [(c, [b[0] * args.upscale, b[1] * args.upscale, b[2] * args.upscale, b[3] * args.upscale]) for c, b in gt]
        t0 = time.perf_counter()
        boxes, scores, classes = predict_image(
            model, img, args.grid, args.overlap, args.imgsz, args.conf,
            nms_iou=args.nms_iou, agnostic=args.agnostic, full_pass=not args.no_full,
            recover=args.recover, recover_iou=args.recover_iou,
        )
        t_total += time.perf_counter() - t0

        n = len(gt)
        bucket = next(name for lo, hi, name in BUCKETS if lo <= n <= hi)
        st = stats[bucket]
        st["images"] += 1
        st["gt"] += n
        st["pred"] += len(boxes)

        used = set()
        for cls, gt_box in gt:
            best, best_j = 0.0, -1
            for j, (pcls, pbox) in enumerate(zip(classes, boxes)):
                if j in used or pcls != cls:
                    continue
                v = iou(gt_box, pbox)
                if v > best:
                    best, best_j = v, j
            if best >= 0.5:
                st["tp"] += 1
                used.add(best_j)

    label = "整图基线" if args.grid <= 1 else f"{args.grid}×{args.grid} 切片(overlap={args.overlap})"
    merged = f"nms={args.nms_iou}{' agnostic' if args.agnostic else ''}{' no-full' if args.no_full else ''}"
    print(f"\n{label}  {merged}  imgsz={args.imgsz} conf={args.conf} images={len(files)} 平均 {t_total / len(files) * 1000:.0f} ms/张")
    print(f"{'每图物体数':<10}{'图片':>6}{'标注框':>8}{'检出框':>8}{'召回率':>9}{'精确率':>9}")
    for _, _, name in BUCKETS:
        st = stats[name]
        if not st["images"]:
            continue
        recall = st["tp"] / st["gt"] if st["gt"] else 0
        precision = st["tp"] / st["pred"] if st["pred"] else 0
        print(f"{name:<10}{st['images']:>6}{st['gt']:>8}{st['pred']:>8}{recall:>9.1%}{precision:>9.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
