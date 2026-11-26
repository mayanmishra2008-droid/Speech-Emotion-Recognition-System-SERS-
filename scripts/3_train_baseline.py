import joblib
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_PATH = BASE_DIR / "data" / "processed" / "metadata.csv"
MFCC_CACHE = BASE_DIR / "features" / "mfcc_features.npz"
MODEL_OUT = BASE_DIR / "models" / "baseline_svm.joblib"

if not METADATA_PATH.exists():
    print("[!] metadata.csv not found! Run scripts/2_prepare_data.py first.")
    exit(1)

df = pd.read_csv(METADATA_PATH)

if not MFCC_CACHE.exists():
    print("[*] Extracting 40 MFCCs (mean + std = 80-D features)...")
    feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="MFCC Extraction"):
        y, sr = sf.read(row["path"])
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        feats.append(np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]))
    X_all = np.array(feats, dtype=np.float32)
    np.savez_compressed(MFCC_CACHE, X=X_all)
else:
    print(f"[*] Loading pre-extracted MFCCs from {MFCC_CACHE}...")
    X_all = np.load(MFCC_CACHE, allow_pickle=True)["X"]

splits = df["split"].values
le = LabelEncoder()
y_all = le.fit_transform(df["label"].values)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_all[splits == "train"])
y_train = y_all[splits == "train"]

X_val = scaler.transform(X_all[splits == "val"])
y_val = y_all[splits == "val"]

X_test_db = scaler.transform(X_all[splits == "test_db"])
y_test_db = y_all[splits == "test_db"]

print("[*] Tuning SVM on validation split...")
best_f1, best_c, best_svm = -1.0, 1.0, None
for c in [0.1, 1.0, 5.0, 10.0]:
    clf = SVC(C=c, kernel="rbf", probability=True, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    val_f1 = f1_score(y_val, clf.predict(X_val), average="macro")
    if val_f1 > best_f1:
        best_f1, best_c, best_svm = val_f1, c, clf

pred_db = best_svm.predict(X_test_db)
print("\n" + "="*55)
print(f"BASELINE SVM (C={best_c}) ON UNSEEN DATABASE SPEAKERS")
print("="*55)
print(f"Accuracy: {accuracy_score(y_test_db, pred_db)*100:.2f}% | Macro-F1: {f1_score(y_test_db, pred_db, average='macro')*100:.2f}%\n")
print(classification_report(y_test_db, pred_db, target_names=le.classes_))

joblib.dump({
    "model": best_svm,
    "scaler": scaler,
    "label_encoder": le,
    "classes": le.classes_.tolist()
}, MODEL_OUT)
print(f"[✓] Saved baseline bundle to: {MODEL_OUT}")
