import random
import soundfile as sf
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
RAVDESS_DIR = BASE_DIR / "data" / "raw" / "ravdess"
CREMA_DIR = BASE_DIR / "data" / "raw" / "crema_d"
LIVE_DIR = BASE_DIR / "data" / "raw" / "live_raw"

PROCESSED_WAV_DIR = BASE_DIR / "data" / "processed" / "wav_16k"
METADATA_PATH = BASE_DIR / "data" / "processed" / "metadata.csv"
PROCESSED_WAV_DIR.mkdir(parents=True, exist_ok=True)

TARGET_EMOTIONS = {"neutral", "happy", "sad", "angry"}
RAVDESS_MAP = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry"}
CREMA_MAP = {"NEU": "neutral", "HAP": "happy", "SAD": "sad", "ANG": "angry"}

records = []

# 1. Parse RAVDESS
for f in RAVDESS_DIR.glob("**/*.wav"):
    parts = f.stem.split("-")
    if len(parts) == 7 and parts[0] == "03" and parts[1] == "01" and parts[2] in RAVDESS_MAP:
        records.append({
            "raw_path": str(f.resolve()),
            "clean_path": str((PROCESSED_WAV_DIR / f"ravdess_{f.name}").resolve()),
            "label": RAVDESS_MAP[parts[2]],
            "speaker": f"ravdess_actor_{parts[6]}",
            "source": "ravdess",
            "verified": 1
        })

# 2. Parse CREMA-D (if present)
for f in CREMA_DIR.glob("*.wav"):
    parts = f.stem.split("_")
    if len(parts) == 4 and parts[2] in CREMA_MAP:
        records.append({
            "raw_path": str(f.resolve()),
            "clean_path": str((PROCESSED_WAV_DIR / f"crema_{f.name}").resolve()),
            "label": CREMA_MAP[parts[2]],
            "speaker": f"crema_{parts[0]}",
            "source": "crema",
            "verified": 1
        })

# 3. Parse Live Audio
for f in [p for p in LIVE_DIR.iterdir() if p.suffix.lower() in {".wav", ".m4a", ".mp3", ".aac"}]:
    parts = f.stem.lower().split("_")
    if len(parts) >= 3 and parts[2] in TARGET_EMOTIONS:
        records.append({
            "raw_path": str(f.resolve()),
            "clean_path": str((PROCESSED_WAV_DIR / f"{f.stem}.wav").resolve()),
            "label": parts[2],
            "speaker": f"{parts[0]}_{parts[1]}",
            "source": "live",
            "verified": 1
        })

df = pd.DataFrame(records)
print(f"[*] Found {len(df)} candidate audio files across datasets.")

if len(df) == 0:
    print("[!] No audio found! Please run 'python scripts/1_download_data.py' first.")
    exit(1)

def standardize_clip(row):
    target = Path(row["clean_path"])
    if target.exists():
        return True
    try:
        y, sr = librosa.load(row["raw_path"], sr=16000, mono=True)
        y_trim, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trim) / 16000 < 1.0:
            return False
        peak = np.max(np.abs(y_trim))
        if peak > 0:
            y_norm = (y_trim / peak) * 0.95
            sf.write(str(target), y_norm, 16000, subtype="PCM_16")
            return True
        return False
    except Exception:
        return False

print("[*] Standardizing audio clips (16kHz mono, silence trimmed, peak normalized)...")
valid_mask = [standardize_clip(row) for _, row in tqdm(df.iterrows(), total=len(df))]
df = df[valid_mask].copy()

# Deterministic Speaker-Wise Split
np.random.seed(42)
random.seed(42)
df["split"] = "unassigned"

rav_spks = sorted(df[df["source"] == "ravdess"]["speaker"].unique())
rav_test = [s for s in rav_spks if int(s.split("_")[-1]) >= 19]
rav_train_val = [s for s in rav_spks if s not in rav_test]
random.shuffle(rav_train_val)
rav_val = rav_train_val[:4]
rav_train = rav_train_val[4:]

crema_spks = sorted(df[df["source"] == "crema"]["speaker"].unique())
random.shuffle(crema_spks)
n_test, n_val = int(0.20 * len(crema_spks)), int(0.15 * len(crema_spks))
crema_test = crema_spks[:n_test]
crema_val = crema_spks[n_test:n_test + n_val]
crema_train = crema_spks[n_test + n_val:]

live_spks = sorted(df[df["source"] == "live"]["speaker"].unique())

df.loc[df["speaker"].isin(rav_train + crema_train), "split"] = "train"
df.loc[df["speaker"].isin(rav_val + crema_val), "split"] = "val"
df.loc[df["speaker"].isin(rav_test + crema_test), "split"] = "test_db"
df.loc[df["speaker"].isin(live_spks), "split"] = "test_live"

final_df = df[["clean_path", "label", "speaker", "source", "split", "verified"]].rename(columns={"clean_path": "path"})
final_df.to_csv(METADATA_PATH, index=False)
print(f"\n[✓] metadata.csv generated with {len(final_df)} clips across {final_df['speaker'].nunique()} unique speakers.")
print(final_df.groupby(["split", "label"]).size().unstack(fill_value=0))
