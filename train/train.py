"""Train the trash detector with Ultralytics YOLO.

Usage:
    python train/train.py                        # default: yolo11s, 512px, 60 epochs
    python train/train.py --epochs 30 --model yolo11n.pt
    python train/train.py --quick                # 2 epochs smoke test

The best checkpoint is copied to models/trash_best.pt, which the web app loads.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dataset" / "data.yaml"
MODELS = ROOT / "models"

sys.path.insert(0, str(ROOT))
import compat_serialpool  # noqa: E402  (must run before ultralytics is imported)

compat_serialpool.install()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练垃圾检测模型")
    p.add_argument("--model", default="yolo11s.pt", help="预训练权重（自动下载）")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="", help="留空自动选择，0 表示第一块 GPU")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--mosaic", type=float, default=0.7)
    p.add_argument("--cache", default="disk", choices=["disk", "ram", "none"])
    p.add_argument("--name", default="trash_detector")
    p.add_argument("--out", default="", help="权重输出路径，默认 models/trash_best.pt")
    p.add_argument("--lr0", type=float, default=0.0,
                   help="初始学习率；>0 时强制用 AdamW，适合在已收敛模型上小步微调")
    p.add_argument("--warmup", type=float, default=3.0, help="warmup 轮数")
    p.add_argument("--quick", action="store_true", help="2 个 epoch 的冒烟测试")
    p.add_argument("--resume", action="store_true", help="从 --model 指定的 last.pt 续训")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"缺少 {data_path}，请先运行 python train/prepare_dataset.py", file=sys.stderr)
        return 2

    import torch
    from ultralytics import YOLO

    if args.quick:
        args.epochs = 2
        args.batch = 8

    device = args.device
    if device == "":
        device = "0" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | cuda={torch.cuda.is_available()} | device={device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = YOLO(args.model)
    if args.resume:
        # Ultralytics restores epochs / optimizer / LR schedule from the checkpoint.
        print(f"续训：{args.model}")
        model.train(resume=True)
    else:
        # optimizer=auto 会忽略 lr0，所以指定学习率时强制用 AdamW
        tuned = args.lr0 > 0
        results = model.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=args.workers,
            patience=args.patience,
            project=str(ROOT / "runs"),
            name=args.name,
            exist_ok=True,
            pretrained=True,
            optimizer="AdamW" if tuned else "auto",
            lr0=args.lr0 if tuned else 0.01,
            warmup_epochs=args.warmup,
            cos_lr=True,
            close_mosaic=10 if args.epochs > 10 else 0,
            mosaic=args.mosaic,
            cache=False if args.cache == "none" else args.cache,
            seed=0,
            plots=True,
            val=True,
            verbose=True,
        )

    best = Path(model.trainer.best)
    MODELS.mkdir(parents=True, exist_ok=True)
    if args.out:
        target = Path(args.out)
    elif args.quick:
        target = MODELS / "trash_smoke.pt"
    else:
        target = MODELS / "trash_best.pt"
    shutil.copy2(best, target)
    print(f"\n最佳权重: {best}\n已复制到 : {target}")

    # Final numbers on the held-out test split.
    metrics = YOLO(str(target)).val(data=str(data_path), split="test", imgsz=args.imgsz, device=device)
    try:
        print(f"test mAP50-95 = {metrics.box.map:.4f} | mAP50 = {metrics.box.map50:.4f}")
    except Exception:  # pragma: no cover - cosmetic only
        print(metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
