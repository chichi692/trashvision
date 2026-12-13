"""Measure pure GPU throughput of the detector's forward+backward pass."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def flatten_sum(obj) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj.float().sum()
    if isinstance(obj, dict):
        return sum((flatten_sum(v) for v in obj.values()), start=torch.zeros((), device="cuda"))
    if isinstance(obj, (list, tuple)):
        return sum((flatten_sum(v) for v in obj), start=torch.zeros((), device="cuda"))
    return torch.zeros((), device="cuda")


def main() -> None:
    model = YOLO(str(ROOT / "models" / "yolo11s.pt")).model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for bs, size in ((16, 512), (32, 512), (32, 416)):
        x = torch.randn(bs, 3, size, size, device="cuda", requires_grad=True)
        for _ in range(3):
            loss = flatten_sum(model(x))
            loss.backward()
            opt.step()
            opt.zero_grad()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            loss = flatten_sum(model(x))
            loss.backward()
            opt.step()
            opt.zero_grad()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 5
        print(f"batch={bs} size={size}: {dt * 1000:.0f} ms/iter -> {bs / dt:.0f} img/s")


if __name__ == "__main__":
    main()
