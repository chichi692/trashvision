"""预标注校对工具：浏览器里逐张改框、改类别、保存成 YOLO 标签。

先跑 tools/prelabel.py 生成初始标签，然后：
    python tools/label_server.py --dir D:\\photos
    浏览器打开 http://127.0.0.1:8100

快捷键：← → 切换图片；Delete 删除选中框；1-6 设置选中框类别；拖拽空白处新建框；Ctrl+S 保存。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from taxonomy import CATEGORIES, MODEL_CLASSES

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UI_FILE = Path(__file__).resolve().parent / "label_ui.html"


def make_app(base: Path) -> FastAPI:
    base = base.resolve()
    labels_dir = base / "labels"
    labels_dir.mkdir(exist_ok=True)
    app = FastAPI(title="预标注校对")

    def safe(name: str) -> Path:
        if "/" in name or "\\" in name or name.startswith("."):
            raise HTTPException(status_code=400, detail="非法文件名")
        path = (base / name).resolve()
        if base not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        return path

    def images() -> list[Path]:
        return sorted(p for p in base.iterdir() if p.suffix.lower() in EXTS and p.is_file())

    def read_boxes(name: str) -> list[dict]:
        label = labels_dir / (Path(name).stem + ".txt")
        if not label.is_file():
            return []
        out = []
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            out.append({"c": int(parts[0]), "cx": float(parts[1]), "cy": float(parts[2]),
                        "w": float(parts[3]), "h": float(parts[4])})
        return out

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return UI_FILE.read_text(encoding="utf-8")

    @app.get("/api/meta")
    def meta() -> dict:
        classes = []
        for i, name in enumerate(MODEL_CLASSES):
            info = __import__("taxonomy").CLASS_MAP[name]
            cat = CATEGORIES[info["category"]]
            classes.append({"id": i, "name": name, "cn": info["cn"],
                            "category_cn": cat["cn"], "color": cat["color"]})
        return {"dir": str(base), "classes": classes, "images": [p.name for p in images()]}

    @app.get("/api/label/{name}")
    def get_label(name: str) -> dict:
        safe(name)
        return {"boxes": read_boxes(name)}

    @app.post("/api/label/{name}")
    def put_label(name: str, payload: dict = Body(...)) -> dict:
        safe(name)
        boxes = payload.get("boxes") or []
        lines = []
        for b in boxes:
            c = int(b["c"])
            if not 0 <= c < len(MODEL_CLASSES):
                continue
            cx = min(max(float(b["cx"]), 0.0), 1.0)
            cy = min(max(float(b["cy"]), 0.0), 1.0)
            w = min(max(float(b["w"]), 0.001), 1.0)
            h = min(max(float(b["h"]), 0.001), 1.0)
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        target = labels_dir / (Path(name).stem + ".txt")
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return {"saved": len(lines)}

    @app.get("/img/{name}")
    def image(name: str):
        return FileResponse(safe(name))

    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="图片目录（会读取/写入其下的 labels/）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()

    base = Path(args.dir)
    if not base.is_dir():
        print(f"目录不存在：{base}")
        return 2

    import uvicorn

    print(f"预标注校对：{base.resolve()}")
    print(f"打开 http://{args.host}:{args.port}")
    uvicorn.run(make_app(base), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
