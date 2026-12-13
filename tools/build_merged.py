"""把 TACO 子集映射成 8 类 YOLO 数据，并与现有数据集合并（硬链接，不复制图片）。

类别：0 biodegradable 1 cardboard 2 glass 3 metal 4 paper 5 plastic 6 battery 7 residual

用法:  python tools/build_merged.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "dataset"          # 现有 6 类数据
TACO = ROOT / "data" / "taco"             # fetch_taco.py 的结果
OUT = ROOT / "data" / "exp_merged"

NAMES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic", "battery", "residual"]

TACO_MAP = {
    "Food waste": "biodegradable",
    "Corrugated carton": "cardboard", "Egg carton": "cardboard", "Other carton": "cardboard",
    "Meal carton": "cardboard", "Pizza box": "cardboard", "Drink carton": "cardboard",
    "Toilet tube": "cardboard", "Carded blister pack": "cardboard",
    "Glass bottle": "glass", "Broken glass": "glass", "Glass cup": "glass", "Glass jar": "glass",
    "Food Can": "metal", "Drink can": "metal", "Aerosol": "metal", "Metal bottle cap": "metal",
    "Metal lid": "metal", "Pop tab": "metal", "Scrap metal": "metal", "Aluminium foil": "metal",
    "Aluminium blister pack": "metal",
    "Normal paper": "paper", "Magazine paper": "paper", "Wrapping paper": "paper",
    "Paper bag": "paper", "Paper cup": "paper", "Paper straw": "paper",
    "Other plastic bottle": "plastic", "Clear plastic bottle": "plastic", "Plastic bottle cap": "plastic",
    "Disposable plastic cup": "plastic", "Other plastic cup": "plastic", "Plastic lid": "plastic",
    "Other plastic": "plastic", "Plastic film": "plastic", "Six pack rings": "plastic",
    "Garbage bag": "plastic", "Other plastic wrapper": "plastic", "Single-use carrier bag": "plastic",
    "Polypropylene bag": "plastic", "Crisp packet": "plastic", "Spread tub": "plastic",
    "Tupperware": "plastic", "Disposable food container": "plastic", "Foam food container": "plastic",
    "Other plastic container": "plastic", "Plastic glooves": "plastic", "Plastic utensils": "plastic",
    "Squeezable tube": "plastic", "Styrofoam piece": "plastic", "Plastified paper bag": "plastic",
    "Shoe": "plastic", "Rope & strings": "plastic",
    "Battery": "battery",
    "Cigarette": "residual", "Tissues": "residual", "Unlabeled litter": "residual",
}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_split(src_split: str, dst_split: str, prefix: str = "") -> int:
    n = 0
    for img in (BASE / "images" / src_split).glob("*.jpg"):
        label = BASE / "labels" / src_split / (img.stem + ".txt")
        if not label.is_file():
            continue
        name = prefix + img.name
        link(img, OUT / "images" / dst_split / name)
        shutil.copy2(label, OUT / "labels" / dst_split / (Path(name).stem + ".txt"))
        n += 1
    return n


def convert_taco(to_split: str, limit: int) -> int:
    coco = json.loads((TACO / "annotations.json").read_text(encoding="utf-8"))
    id2name = {c["id"]: c["name"] for c in coco["categories"]}
    img_dir = TACO / "images"
    kept = 0
    for im in coco["images"][:limit]:
        src = img_dir / f"{im['id']}.jpg"
        if not src.is_file():
            continue
        w, h = im["width"], im["height"]
        lines = []
        for a in coco["annotations"]:
            if a["image_id"] != im["id"]:
                continue
            cls = TACO_MAP.get(id2name[a["category_id"]])
            if cls is None:
                continue
            x, y, bw, bh = a["bbox"]
            if bw <= 2 or bh <= 2:
                continue
            cx = min(max((x + bw / 2) / w, 0), 1)
            cy = min(max((y + bh / 2) / h, 0), 1)
            nw = min(bw / w, 1)
            nh = min(bh / h, 1)
            lines.append(f"{NAMES.index(cls)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        if not lines:
            continue
        name = f"taco_{im['id']}.jpg"
        link(src, OUT / "images" / to_split / name)
        (OUT / "labels" / to_split / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        kept += 1
    return kept


def main() -> int:
    if not (TACO / "annotations.json").is_file():
        print("先运行 tools/fetch_taco.py")
        return 2
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    base_train = copy_split("train", "train")
    base_val = copy_split("val", "val")
    taco_train = convert_taco("train", 450)
    taco_val = convert_taco("val", 50)

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"nc: {len(NAMES)}\nnames: {NAMES}\n",
        encoding="utf-8",
    )
    print(f"base train {base_train} + taco {taco_train} = {base_train + taco_train}")
    print(f"val {base_val} + taco {taco_val}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
