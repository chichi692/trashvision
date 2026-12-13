"""YOLO wrapper: image in, structured detections out."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from taxonomy import CATEGORIES, CATEGORY_ORDER, CLASS_MAP, MODEL_CLASSES


class DetectorUnavailable(RuntimeError):
    """Raised when the checkpoint is missing or cannot be loaded."""


class TrashDetector:
    """Thread-safe, lazily loaded detection model.

    The model is only imported (torch/ultralytics are heavy) when the first
    request arrives, so the web server starts instantly and the health endpoint
    can report a pointed error instead of crashing at boot.
    """

    def __init__(self, weights: str | Path | None, imgsz: int = 640, device: str | None = None):
        self.weights = Path(weights) if weights else None
        self.imgsz = imgsz
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self._load_error: str | None = None
        self._load_ms: float | None = None

    # ------------------------------------------------------------------ state
    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def info(self) -> dict:
        if self._model is None:
            return {
                "loaded": False,
                "error": self._load_error,
                "weights": str(self.weights) if self.weights else None,
            }
        names = [self._model.names[i] for i in range(len(self._model.names))]
        return {
            "loaded": True,
            "weights": str(self.weights),
            "imgsz": self.imgsz,
            "device": str(next(self._model.model.parameters()).device),
            "load_ms": round(self._load_ms or 0, 1),
            "classes": names,
            "params_m": round(sum(p.numel() for p in self._model.model.parameters()) / 1e6, 2),
        }

    # -------------------------------------------------------------------- load
    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if self.weights is None or not Path(self.weights).is_file():
                self._load_error = (
                    f"未找到模型权重 {self.weights}；请先运行训练脚本生成 best.pt"
                )
                raise DetectorUnavailable(self._load_error)
            started = time.perf_counter()
            try:
                import torch
                from ultralytics import YOLO  # imported lazily on purpose

                if not self.device:
                    self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
                model = YOLO(str(self.weights))
                model.to(self.device)
                # Warm up CUDA kernels so the first user request is not slow.
                model.predict(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8),
                              imgsz=self.imgsz, verbose=False, device=self.device)
            except Exception as exc:  # pragma: no cover - environment dependent
                self._load_error = f"模型加载失败：{exc}"
                raise DetectorUnavailable(self._load_error) from exc
            self._load_ms = (time.perf_counter() - started) * 1000
            self._model = model
            self._load_error = None

    # ------------------------------------------------------------------ detect
    def detect(
        self,
        image_bytes: bytes,
        conf: float = 0.25,
        iou: float = 0.5,
        max_items: int = 60,
    ) -> dict:
        self.load()

        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size

        started = time.perf_counter()
        with self._lock:
            result = self._model.predict(
                source=np.asarray(image)[:, :, ::-1],  # RGB -> BGR
                imgsz=self.imgsz,
                conf=conf,
                iou=iou,
                verbose=False,
                device=self.device,
            )[0]
        elapsed_ms = (time.perf_counter() - started) * 1000

        boxes = result.boxes
        names = result.names
        items: list[dict] = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            order = np.argsort(-confs)[:max_items]
            for idx in order:
                key = names[int(clss[idx])]
                meta = CLASS_MAP.get(key)
                if meta is None:
                    continue
                x1, y1, x2, y2 = (float(v) for v in xyxy[idx])
                items.append(
                    {
                        "id": len(items) + 1,
                        "class": key,
                        "class_cn": meta["cn"],
                        "hint": meta["hint"],
                        "category": meta["category"],
                        "category_cn": CATEGORIES[meta["category"]]["cn"],
                        "color": CATEGORIES[meta["category"]]["color"],
                        "conf": round(float(confs[idx]), 4),
                        "box": [
                            round(max(0.0, x1), 1),
                            round(max(0.0, y1), 1),
                            round(min(float(width), x2), 1),
                            round(min(float(height), y2), 1),
                        ],
                    }
                )

        summary = {key: 0 for key in CATEGORY_ORDER}
        for item in items:
            summary[item["category"]] += 1

        return {
            "width": width,
            "height": height,
            "inference_ms": round(elapsed_ms, 1),
            "items": items,
            "summary": summary,
            "count": len(items),
        }
