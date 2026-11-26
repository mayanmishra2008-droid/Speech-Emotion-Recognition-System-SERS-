import torch
import joblib
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_PATH = BASE_DIR / "data" / "processed" / "metadata.csv"
MODEL_PATH = BASE_DIR / "models" / "hubert_classifier.joblib"
BASELINE_PATH = BASE_DIR / "models" / "baseline_svm.joblib"
REPORTS_DIR = BASE_DIR / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    print("[!] Model bundle not found! Run scripts/4_train_hubert.py first.")
    exit(1)

bundle = joblib.load(MODEL_PATH)
clf_hubert = bundle["classifier"]
scaler_hubert = bundle["scaler"]
le = bundle["label_encoder"]

baseline_bundle = joblib.load(BASELINE_PATH)
clf_svm = baseline_bundle["model"]
scaler_svm = baseline_bundle["scaler"]

df = pd.read_csv(METADATA_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Compute Device: {device} ({'GPU' if device.type == 'cuda' else 'CPU'})")

feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
encoder = AutoModel.from_pretrained("facebook/hubert-base-ls960").to(device).eval()

# ==============================================================================
# EXPERIMENT 1: NOISE ROBUSTNESS ANALYSIS (HuBERT vs. Baseline MFCC+SVM)
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 1: NOISE ROBUSTNESS DEGRADATION CURVE (HuBERT vs. MFCC+SVM)")
print("="*70)

test_clips = df[df["split"] == "test_db"].sample(n=min(50, len(df[df["split"] == "test_db"])), random_state=42)
snrs = [None, 30, 20, 10, 5, 0] # None = Clean audio
snr_labels = ["Clean", "30 dB", "20 dB", "10 dB", "5 dB", "0 dB"]

hubert_accs = []
mfcc_accs = []

for snr, label_str in zip(snrs, snr_labels):
    hubert_embs = []
    mfcc_feats = []
    y_true = []
    
    for _, row in test_clips.iterrows():
        aud, sr = sf.read(row["path"])
        
        # Additive white Gaussian noise at target SNR
        if snr is not None:
            p_sig = np.mean(aud**2)
            if p_sig > 0:
                p_noise = p_sig / (10 ** (snr / 10.0))
                aud = aud + np.random.normal(0, np.sqrt(p_noise), size=len(aud))
                
        # 1. Extract HuBERT embedding
        inp = feature_extractor(aud, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = encoder(inp.input_values.to(device))
            emb = torch.mean(out.last_hidden_state, dim=1).squeeze().cpu().numpy()
        hubert_embs.append(emb)
        
        # 2. Extract MFCC features (80-D)
        mfcc = librosa.feature.mfcc(y=aud, sr=sr, n_mfcc=40)
        mfcc_feats.append(np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]))
        
        y_true.append(row["label"])
        
    y_encoded = le.transform(y_true)
    
    # Evaluate HuBERT
    preds_h = clf_hubert.predict(scaler_hubert.transform(np.array(hubert_embs)))
    acc_h = accuracy_score(y_encoded, preds_h) * 100
    hubert_accs.append(acc_h)
    
    # Evaluate MFCC+SVM
    preds_m = clf_svm.predict(scaler_svm.transform(np.array(mfcc_feats)))
    acc_m = accuracy_score(y_encoded, preds_m) * 100
    mfcc_accs.append(acc_m)
    
    print(f"SNR: {label_str:<7} | HuBERT Accuracy: {acc_h:5.1f}% | MFCC+SVM Accuracy: {acc_m:5.1f}%")

# Plot Noise Degradation Curve
plt.figure(figsize=(8, 4.5))
plt.plot(snr_labels, hubert_accs, marker="o", linewidth=2.5, color="#2563eb", label="HuBERT-base (Proposed)")
plt.plot(snr_labels, mfcc_accs, marker="s", linestyle="--", linewidth=2.0, color="#ef4444", label="MFCC + SVM (Baseline)")
plt.title("Noise Robustness: HuBERT vs. Classical MFCC under Additive Noise", fontsize=12, weight="bold")
plt.xlabel("Signal-to-Noise Ratio (SNR)", fontsize=10)
plt.ylabel("Classification Accuracy (%)", fontsize=10)
plt.ylim(0, 105)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(frameon=True, loc="lower left")

for i, (h, m) in enumerate(zip(hubert_accs, mfcc_accs)):
    plt.annotate(f"{h:.1f}%", (i, h), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#2563eb")
    plt.annotate(f"{m:.1f}%", (i, m), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8, color="#ef4444")

plt.tight_layout()
fig_noise = REPORTS_DIR / "phase5_noise_robustness_comparison.png"
plt.savefig(fig_noise, dpi=300)
plt.close()
print(f"[OK] Saved noise comparison plot to: {fig_noise}")

# ==============================================================================
# EXPERIMENT 2: CROSS-GENDER ACOUSTIC DOMAIN SHIFT
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 2: CROSS-GENDER DOMAIN SHIFT (MALE vs. FEMALE INVARIANCE)")
print("="*70)

# In RAVDESS: odd actor ID = Male, even actor ID = Female
df["gender"] = df["speaker"].apply(lambda s: "male" if int(s.split("_")[-1]) % 2 != 0 else "female")

X_hubert_all = np.load(BASE_DIR / "features" / "hubert_embeddings.npz", allow_pickle=True)["X"]
y_all = le.transform(df["label"].values)

male_mask = (df["gender"] == "male").values
female_mask = (df["gender"] == "female").values

def eval_cross_gender(X_tr, y_tr, X_te, y_te, title):
    sc = StandardScaler()
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(sc.fit_transform(X_tr), y_tr)
    preds = clf.predict(sc.transform(X_te))
    acc = accuracy_score(y_te, preds) * 100
    f1 = f1_score(y_te, preds, average="macro") * 100
    print(f"  {title:<45} -> Accuracy: {acc:5.2f}% | Macro-F1: {f1:5.2f}%")
    return acc, f1

acc_m2f, f1_m2f = eval_cross_gender(X_hubert_all[male_mask], y_all[male_mask],
                                    X_hubert_all[female_mask], y_all[female_mask],
                                    "Train: Male Actors   -> Test: Female Actors")

acc_f2m, f1_f2m = eval_cross_gender(X_hubert_all[female_mask], y_all[female_mask],
                                    X_hubert_all[male_mask], y_all[male_mask],
                                    "Train: Female Actors -> Test: Male Actors")

# Plot Cross-Gender Shift
plt.figure(figsize=(6, 4))
gender_sc = [acc_m2f, acc_f2m]
gender_lbls = ["Male -> Female\n(Acoustic Pitch Shift)", "Female -> Male\n(Acoustic Pitch Shift)"]
bars = plt.bar(gender_lbls, gender_sc, color=["#3b82f6", "#8b5cf6"], width=0.45)
plt.ylabel("Transfer Accuracy (%)")
plt.title("Cross-Gender Emotion Generalization (HuBERT)", fontsize=11, weight="bold")
plt.ylim(0, 105)
plt.grid(axis="y", linestyle="--", alpha=0.5)

for b in bars:
    h = b.get_height()
    plt.annotate(f"{h:.1f}%", (b.get_x() + b.get_width()/2., h),
                 ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")

plt.tight_layout()
fig_gender = REPORTS_DIR / "phase5_cross_gender_domain_shift.png"
plt.savefig(fig_gender, dpi=300)
plt.close()
print(f"[OK] Saved cross-gender plot to: {fig_gender}")

# ==============================================================================
# EXPERIMENT 3: CONTINUOUS SPEECH EMOTION TIMELINE
# ==============================================================================
print("\n" + "="*70)
print("EXPERIMENT 3: CONTINUOUS SLIDING-WINDOW EMOTION TIMELINE")
print("="*70)

# Concatenate 4 distinct emotional utterances from the same actor to simulate shifting emotion
actor1_clips = df[df["speaker"] == "ravdess_actor_01"]
neutral_clip = actor1_clips[actor1_clips["label"] == "neutral"].iloc[0]["path"]
happy_clip = actor1_clips[actor1_clips["label"] == "happy"].iloc[0]["path"]
sad_clip = actor1_clips[actor1_clips["label"] == "sad"].iloc[0]["path"]
angry_clip = actor1_clips[actor1_clips["label"] == "angry"].iloc[0]["path"]

audios = [sf.read(p)[0] for p in [neutral_clip, happy_clip, sad_clip, angry_clip]]
concatenated_audio = np.concatenate(audios)
concat_path = BASE_DIR / "data" / "processed" / "multi_emotion_transition.wav"
sf.write(str(concat_path), concatenated_audio, 16000, subtype="PCM_16")

# Sliding window: 3.0s window with 1.0s hop
sr = 16000
win_samples = int(3.0 * sr)
hop_samples = int(1.0 * sr)

timeline_records = []
for start in range(0, len(concatenated_audio) - win_samples + 1, hop_samples):
    chunk = concatenated_audio[start:start + win_samples]
    mid_sec = (start + win_samples / 2) / sr
    
    inp = feature_extractor(chunk, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = encoder(inp.input_values.to(device))
        emb = torch.mean(out.last_hidden_state, dim=1).squeeze().cpu().numpy()
        
    probs = clf_hubert.predict_proba(scaler_hubert.transform(emb.reshape(1, -1)))[0]
    rec = {"timestamp": round(mid_sec, 2)}
    for cls_name, p in zip(le.classes_, probs):
        rec[cls_name] = round(float(p) * 100, 2)
    timeline_records.append(rec)

timeline_df = pd.DataFrame(timeline_records)

# Plot Timeline Trajectory
plt.figure(figsize=(10, 4.5))
colors = {"angry": "#ef4444", "happy": "#10b981", "neutral": "#64748b", "sad": "#f59e0b"}

for emo in le.classes_:
    plt.plot(timeline_df["timestamp"], timeline_df[emo], label=emo.capitalize(),
             color=colors.get(emo, "gray"), linewidth=2.5)

plt.title("Continuous Speech Emotion Timeline (Simulated Neutral -> Happy -> Sad -> Angry Transition)", fontsize=11, weight="bold")
plt.xlabel("Audio Timeline (Seconds)", fontsize=10)
plt.ylabel("Predicted Probability (%)", fontsize=10)
plt.ylim(0, 105)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(frameon=True, loc="upper right")
plt.tight_layout()

fig_timeline = REPORTS_DIR / "phase5_emotion_timeline_trajectory.png"
plt.savefig(fig_timeline, dpi=300)
plt.close()
print(f"[OK] Saved continuous emotion timeline plot to: {fig_timeline}")
print("\n[OK] ALL PHASE 5 DIFFERENTIATING EXPERIMENTS COMPLETED SUCCESSFULLY!")
