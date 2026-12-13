"""Parallel wheel downloader (multi-connection Range requests).

pip's single-connection download is the bottleneck on this network, so the big
CUDA wheels are fetched here with N connections and then installed from disk.
"""

from __future__ import annotations

import concurrent.futures as cf
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

INDEX = "https://download.pytorch.org/whl/cu128/{name}/"
DEST = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\DSworksapce\wheels")
WORKERS = 2          # the mirror caps total throughput, more sockets do not help
CHUNK = 4 * 1024 * 1024


def pick(name: str, tag: str) -> str:
    html = urllib.request.urlopen(INDEX.format(name=name), timeout=30).read().decode("utf-8", "ignore")
    links = [m for m in re.findall(r'href="([^"]+)"', html) if tag in m]
    if not links:
        raise SystemExit(f"no wheel for {name} {tag}")
    # index lists versions in ascending order; the last entry is the newest
    url = links[-1]
    if not url.startswith("http"):
        url = "https://download.pytorch.org" + url
    return url


def size_of(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url: str, start: int, end: int, path: Path, idx: int) -> int:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    part = path.with_suffix(path.suffix + f".part{idx}")
    got = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as fh:
        while True:
            block = r.read(1024 * 256)
            if not block:
                break
            fh.write(block)
            got += len(block)
    return got


def download(url: str, out: Path) -> None:
    total = size_of(url)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == total:
        print(f"cached {out.name} ({total / 2**20:.0f} MB)")
        return
    print(f"downloading {out.name} ({total / 2**20:.0f} MB) with {WORKERS} connections")
    t0 = time.time()
    step = total // WORKERS + 1
    ranges = [(i * step, min(total - 1, (i + 1) * step - 1)) for i in range(WORKERS)]
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch_range, url, s, e, out, i) for i, (s, e) in enumerate(ranges)]
        done_bytes = 0
        for fut in cf.as_completed(futures):
            done_bytes += fut.result()
            print(f"  {done_bytes / 2**20:7.0f} / {total / 2**20:.0f} MB  ({time.time() - t0:.0f}s)")
    with open(out, "wb") as fh:
        for i in range(WORKERS):
            part = out.with_suffix(out.suffix + f".part{i}")
            with open(part, "rb") as src:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    fh.write(block)
            part.unlink()
    actual = out.stat().st_size
    if actual != total:
        raise SystemExit(f"size mismatch {actual} != {total}")
    print(f"done {out.name} in {time.time() - t0:.0f}s  ({total / 2**20 / (time.time() - t0):.1f} MB/s)")


if __name__ == "__main__":
    tag = "cp313-cp313-win_amd64"
    for name in ("torch", "torchvision"):
        url = pick(name, tag)
        clean = url.split("#")[0]
        download(clean, DEST / clean.split("/")[-1])
