"""Micro-benchmark of the training data pipeline (CPU-side cost per sample)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import compat_serialpool  # noqa: E402

compat_serialpool.install()

import torch  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data.build import build_yolo_dataset  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402


def bench(imgsz: int, mosaic: float, n: int = 40) -> float:
    cfg = get_cfg(overrides=dict(imgsz=imgsz, mosaic=mosaic, task="detect", mode="train"))
    data = check_det_dataset(str(ROOT / "data" / "dataset" / "data.yaml"))
    ds = build_yolo_dataset(cfg, data["train"], batch=16, data=data, mode="train", rect=False)
    for i in range(5):
        ds[i]
    t0 = time.perf_counter()
    for i in range(n):
        ds[i]
    return n / (time.perf_counter() - t0)


if __name__ == "__main__":
    torch.set_num_threads(8)
    print("cpu threads:", torch.get_num_threads())
    for mosaic in (1.0, 0.0):
        for imgsz in (416, 512):
            try:
                rate = bench(imgsz, mosaic)
                print(f"mosaic={mosaic} imgsz={imgsz}: {rate:6.1f} samples/s")
            except Exception as exc:  # pragma: no cover
                print(f"mosaic={mosaic} imgsz={imgsz}: FAIL {exc}")
