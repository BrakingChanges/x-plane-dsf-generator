#!/usr/bin/env python3
"""
Download SRTMGL1.003 HGT files from NASA Earthdata using a Bearer token,
then extract them into an `extracted_hgt` folder.
"""

import os
import sys
import zipfile
import argparse

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = "extracted_hgt"
DOWNLOAD_DIR = "downloads"

URLS = [
    "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S16E054.SRTMGL1.hgt/S16E054.SRTMGL1.hgt.zip",
    "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S17E059.SRTMGL1.hgt/S17E059.SRTMGL1.hgt.zip",
    "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S22E055.SRTMGL1.hgt/S22E055.SRTMGL1.hgt.zip",
    "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S21E057.SRTMGL1.hgt/S21E057.SRTMGL1.hgt.zip",
    "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S20E057.SRTMGL1.hgt/S20E057.SRTMGL1.hgt.zip",
    "https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S21E055.SRTMGL1.hgt/S21E055.SRTMGL1.hgt.zip",
]


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_file(session, url, dest_path):
    """Download a single URL to dest_path using an authenticated session."""
    filename = os.path.basename(url.split("?")[0])
    print(f"Downloading {filename} ...")

    with session.get(url, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    print(f"  -> saved to {dest_path}")


# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------
def extract_zip(zip_path, output_dir):
    """Extract a zip archive into output_dir."""
    print(f"Extracting {os.path.basename(zip_path)} -> {output_dir}/")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(output_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Download SRTM HGT tiles via Earthdata Bearer token")
    parser.add_argument(
        "--token",
        default=os.environ.get("EARTHDATA_TOKEN"),
        help="Earthdata Bearer token (or set EARTHDATA_TOKEN env var)",
    )
    args = parser.parse_args()

    if not args.token:
        print("ERROR: No bearer token provided. Use --token or set EARTHDATA_TOKEN.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {args.token}",
        "User-Agent": "python-requests/earthdata-downloader",
        "Accept": "*/*",
    })

    downloaded = []
    for url in URLS:
        filename = os.path.basename(url.split("?")[0])
        dest_path = os.path.join(DOWNLOAD_DIR, filename)
        try:
            download_file(session, url, dest_path)
            downloaded.append(dest_path)
        except requests.HTTPError as e:
            print(f"ERROR downloading {url}: {e}", file=sys.stderr)
            if e.response is not None and e.response.status_code in (401, 403):
                print("Token may be expired or invalid. Check your Earthdata token.", file=sys.stderr)
            sys.exit(1)

    for zip_path in downloaded:
        try:
            extract_zip(zip_path, OUTPUT_DIR)
        except zipfile.BadZipFile:
            print(f"ERROR: {zip_path} is not a valid zip file", file=sys.stderr)
            sys.exit(1)

    print(f"\nDone. Extracted files are in '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()