from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "hubert_classifier.joblib"
BASELINE_PATH = BASE_DIR / "models" / "baseline_svm.joblib"

TARGET_SAMPLING_RATE = 16000
MIN_DURATION_SECONDS = 1.0
SILENCE_TOP_DB = 25

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
