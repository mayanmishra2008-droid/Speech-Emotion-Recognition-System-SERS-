import os
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAVDESS_DIR = BASE_DIR / "data" / "raw" / "ravdess"
RAVDESS_DIR.mkdir(parents=True, exist_ok=True)

ZIP_PATH = BASE_DIR / "data" / "raw" / "ravdess.zip"
URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"

def download_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100.0, downloaded * 100 / total_size)
        mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        print(f"\rDownloading RAVDESS: {percent:.1f}% ({mb:.1f} MB / {total_mb:.1f} MB)", end="")

if not any(RAVDESS_DIR.glob("**/*.wav")):
    print(f"[*] Downloading RAVDESS Speech dataset from Zenodo (~200MB)...")
    try:
        urllib.request.urlretrieve(URL, ZIP_PATH, reporthook=download_progress)
        print("\n[*] Download complete! Extracting files...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(RAVDESS_DIR)
        ZIP_PATH.unlink()
        print(f"[✓] RAVDESS extracted successfully into: {RAVDESS_DIR}")
    except Exception as e:
        print(f"\n[!] Download error: {e}")
        print("Alternative: Download Audio_Speech_Actors_01-24.zip manually from Zenodo and unzip into data/raw/ravdess/")
else:
    print(f"[✓] RAVDESS dataset already present in: {RAVDESS_DIR}")
