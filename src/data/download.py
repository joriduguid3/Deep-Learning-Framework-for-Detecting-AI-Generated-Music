"""Download the raw datasets into data/raw/.

Human music:  FMA small (8,000 tracks of 30 s MP3, about 7.2 GB).
AI music:     FakeMusicCaps (10 s clips from several text-to-music models), from Zenodo.

Usage:
    python -m src.data.download --config configs/data.yaml
    python -m src.data.download --config configs/data.yaml --only fma
"""
import argparse
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from src.utils import load_config

ZENODO_API = "https://zenodo.org/api/records/{record}"


def download_file(url, dest):
    """Stream `url` to `dest` with a progress bar. Skips the download if the file exists."""
    dest = Path(dest)
    if dest.exists():
        print(f"Already downloaded: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)
    return dest


def extract_zip(archive, out_dir):
    """Unzip `archive` into `out_dir`, leaving a marker file so it only happens once."""
    marker = Path(out_dir) / f".{Path(archive).stem}.extracted"
    if marker.exists():
        print(f"Already extracted: {Path(archive).name}")
        return
    print(f"Extracting {Path(archive).name} ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)
    marker.touch()


def download_fma(cfg):
    raw = cfg["paths"]["raw_dir"]
    archive = download_file(cfg["sources"]["fma_small_url"], raw / "fma_small.zip")
    extract_zip(archive, raw)


def download_fakemusiccaps(cfg):
    """Ask the Zenodo API which files the record holds, then fetch each zip."""
    raw = cfg["paths"]["raw_dir"] / "fakemusiccaps"
    record = cfg["sources"]["fakemusiccaps_zenodo_record"]
    meta = requests.get(ZENODO_API.format(record=record), timeout=60).json()
    for f in meta["files"]:
        name = f["key"]
        if not name.endswith(".zip"):
            continue
        archive = download_file(f["links"]["self"], raw / name)
        extract_zip(archive, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--only", choices=["fma", "fakemusiccaps"], help="download just one dataset")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.only in (None, "fma"):
        download_fma(cfg)
    if args.only in (None, "fakemusiccaps"):
        download_fakemusiccaps(cfg)


if __name__ == "__main__":
    main()
