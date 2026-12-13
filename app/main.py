"""FastAPI backend for the trash recognition demo."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from detector import DetectorUnavailable, TrashDetector
from taxonomy import meta_payload

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_DIR = ROOT / "data" / "samples"

DEFAULT_WEIGHTS = ROOT / "models" / "trash_best.pt"
WEIGHTS = Path(os.environ.get("TRASHVISION_WEIGHTS", DEFAULT_WEIGHTS))
IMG_SIZE = int(os.environ.get("TRASHVISION_IMGSZ", "416"))
DEVICE = os.environ.get("TRASHVISION_DEVICE") or None
MAX_UPLOAD = 15 * 1024 * 1024  # 15 MB
ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

app = FastAPI(title="垃圾识别系统 API", version="1.0.0")
detector = TrashDetector(WEIGHTS, imgsz=IMG_SIZE, device=DEVICE)


@app.on_event("startup")
def warm_up() -> None:
    """Load the checkpoint in the background so the first request is fast."""

    def _load() -> None:
        try:
            detector.load()
        except DetectorUnavailable:
            pass  # surfaced through /api/health instead of crashing the server

    threading.Thread(target=_load, name="model-warmup", daemon=True).start()


@app.get("/api/health")
def health() -> dict:
    info = detector.info()
    return {
        "status": "ok" if info["loaded"] else ("loading" if info["error"] is None else "model-missing"),
        "model": info,
        "weights": str(WEIGHTS),
    }


@app.get("/api/meta")
def meta() -> dict:
    return meta_payload()


@app.get("/api/samples")
def samples() -> dict:
    if not SAMPLE_DIR.is_dir():
        return {"samples": []}
    files = sorted(
        p.name
        for p in SAMPLE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    return {"samples": files}


@app.get("/api/samples/{name}")
def sample(name: str):
    path = (SAMPLE_DIR / name).resolve()
    if SAMPLE_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="样本不存在")
    return FileResponse(path)


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.5),
):
    conf = min(max(conf, 0.01), 0.95)
    iou = min(max(iou, 0.05), 0.95)
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="图片超过 15MB，请压缩后重试")
    if not data:
        raise HTTPException(status_code=400, detail="上传内容为空")
    if file.content_type and file.content_type not in ALLOWED:
        raise HTTPException(status_code=415, detail=f"不支持的图片格式：{file.content_type}")

    try:
        result = detector.detect(data, conf=conf, iou=iou)
    except DetectorUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"识别失败：{exc}") from exc

    result["model"] = detector.info()
    return JSONResponse(result)


# Static site last so /api/* keeps priority.
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
