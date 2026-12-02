"""Download ENABL3S subjects from figshare (Hu, Rouse & Hargrove 2018).

Usage:
    uv run python scripts/download_enabl3s.py            # docs + first subject
    uv run python scripts/download_enabl3s.py --all      # docs + all 10 subjects (~6 GB)
    uv run python scripts/download_enabl3s.py AB185 AB186
"""
import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ARTICLE_API = "https://api.figshare.com/v2/articles/5362627"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "enabl3s"


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch(file_info):
    dest = DATA_DIR / file_info["name"]
    if dest.exists() and md5(dest) == file_info["computed_md5"]:
        print(f"ok (cached)  {dest.name}")
        return dest
    print(f"downloading  {dest.name}  ({file_info['size'] / 1e6:.0f} MB) ...")
    # figshare drops long connections, so resume with HTTP Range requests until complete
    for attempt in range(200):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= file_info["size"]:
            break
        req = urllib.request.Request(file_info["download_url"], headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab" if r.status == 206 else "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
        except (ConnectionError, TimeoutError, urllib.error.URLError) as e:
            done = dest.stat().st_size / file_info["size"] if dest.exists() else 0
            wait = min(10 * (attempt + 1), 120)  # back off so a short network outage doesn't use up every retry
            print(f"  connection dropped at {done:.0%} ({e}), retrying in {wait} s ...")
            time.sleep(wait)
    if md5(dest) != file_info["computed_md5"]:
        raise RuntimeError(f"checksum mismatch for {dest.name}; delete it and retry")
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("subjects", nargs="*", help="subject IDs, e.g. AB185")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ARTICLE_API) as r:
        files = json.load(r)["files"]

    docs = [f for f in files if not f["name"].endswith(".zip")]
    zips = sorted((f for f in files if f["name"].endswith(".zip")), key=lambda f: f["name"])
    if args.all:
        wanted = zips
    elif args.subjects:
        wanted = [f for f in zips if f["name"].removesuffix(".zip") in args.subjects]
    else:
        wanted = zips[:1]

    for f in docs + wanted:
        path = fetch(f)
        if path.suffix == ".zip" and not (DATA_DIR / path.stem).exists():
            print(f"extracting   {path.name}")
            with zipfile.ZipFile(path) as z:
                z.extractall(DATA_DIR)

    print("available subjects:", ", ".join(f["name"].removesuffix(".zip") for f in zips))


if __name__ == "__main__":
    main()
