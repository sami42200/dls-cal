"""
Download Cricsheet ODI and T20I YAML files.

Usage:
    python src/download_data.py --out data/raw/
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path


URLS = {
    "odis": "https://cricsheet.org/downloads/odis_yaml.zip",
    "t20s": "https://cricsheet.org/downloads/t20s_yaml.zip",
}


def download_and_extract(name: str, url: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{name}.zip"
    if not zip_path.exists():
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
    target = out_dir / name
    target.mkdir(exist_ok=True)
    print(f"Extracting to {target} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target)
    n_yaml = len(list(target.glob("*.yaml")))
    print(f"  {n_yaml:,} YAML files in {target}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    args = p.parse_args()
    for name, url in URLS.items():
        download_and_extract(name, url, args.out)
    print("\nDone. Next step:")
    print(f"  python src/parse_cricsheet.py --odi-dir {args.out}/odis "
          f"--t20-dir {args.out}/t20s --out data/parsed/")


if __name__ == "__main__":
    main()
