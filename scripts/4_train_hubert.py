import torch
import joblib
import soundfile as sf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_PATH = BASE_DIR / "data" / "processed" / "metadata.csv"
FEATURES_DIR = BASE_DIR / "features"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(METADATA_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Compute Device: {device} ({'GPU Acceleration' if device.type == 'cuda' else 'CPU Mode'})")

def extract_embeddings(model_id, cache_filename):
    cache_path = FEATURES_DIR / cache_filename
    if cache_path.exists():
        print(f"[OK] Loading pre-extracted embeddings from {cache_path}...")
        return np.load(cache_path, allow_pickle=True)["X"]
        
    print(f"\n[*] Extracting 768-D embeddings using {model_id}...")
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()
    
    embs = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{model_id.split('/')[-1]}"):
        audio, sr = sf.read(row["path"])
        inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(inputs.input_values.to(device))
            # Temporal mean-pooling over time frames
            mean_pooled = torch.mean(outputs.last_hidden_state, dim=1).squeeze().cpu().numpy()
            embs.append(mean_pooled)
            
    X = np.array(embs, dtype=np.float32)
    np.savez_compressed(cache_path, X=X)
    print(f"[OK] Cached {model_id} embeddings shape {X.shape} to: {cache_path}")
    return X

# 1. Extract Self-Supervised Embeddings
X_hubert = extract_embeddings("facebook/hubert-base-ls960", "hubert_embeddings.npz")
X_w2v2 = extract_embeddings("facebook/wav2vec2-base-960h", "wav2vec2_embeddings.npz")

splits = df["split"].values
le = LabelEncoder()
y_all = le.fit_transform(df["label"].values)

def train_ssl_classifier(X_features, model_name):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_features[splits == "train"])
    y_train = y_all[splits == "train"]
    
    X_val = scaler.transform(X_features[splits == "val"])
    y_val = y_all[splits == "val"]
    
    X_test_db = scaler.transform(X_features[splits == "test_db"])
    y_test_db = y_all[splits == "test_db"]
    
    # Tune regularization parameter C
    best_f1, best_c, best_clf = -1.0, 1.0, None
    for c in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
        clf = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_train, y_train)
        val_f1 = f1_score(y_val, clf.predict(X_val), average="macro")
        if val_f1 > best_f1:
            best_f1, best_c, best_clf = val_f1, c, clf
            
    preds_db = best_clf.predict(X_test_db)
    acc_db = accuracy_score(y_test_db, preds_db) * 100
    f1_db = f1_score(y_test_db, preds_db, average="macro") * 100
    
    acc_live, f1_live, preds_live = 0.0, 0.0, []
    if np.any(splits == "test_live"):
        X_live = scaler.transform(X_features[splits == "test_live"])
        y_live = y_all[splits == "test_live"]
        preds_live = best_clf.predict(X_live)
        acc_live = accuracy_score(y_live, preds_live) * 100
        f1_live = f1_score(y_live, preds_live, average="macro") * 100
        
    return {
        "clf": best_clf,
        "scaler": scaler,
        "best_C": best_c,
        "acc_db": acc_db,
        "f1_db": f1_db,
        "acc_live": acc_live,
        "f1_live": f1_live,
        "preds_db": preds_db,
        "y_test_db": y_test_db
    }

# 2. Train Classifiers
hubert_res = train_ssl_classifier(X_hubert, "HuBERT-base")
w2v2_res = train_ssl_classifier(X_w2v2, "Wav2Vec2-base")

# 3. Load Baseline Metrics for Comparison
baseline_bundle = joblib.load(MODELS_DIR / "baseline_svm.joblib")
baseline_scaler = baseline_bundle["scaler"]
baseline_svm = baseline_bundle["model"]
X_mfcc = np.load(FEATURES_DIR / "mfcc_features.npz", allow_pickle=True)["X"]
preds_mfcc_db = baseline_svm.predict(baseline_scaler.transform(X_mfcc[splits == "test_db"]))
acc_mfcc_db = accuracy_score(y_all[splits == "test_db"], preds_mfcc_db) * 100
f1_mfcc_db = f1_score(y_all[splits == "test_db"], preds_mfcc_db, average="macro") * 100

acc_mfcc_live, f1_mfcc_live = 0.0, 0.0
if np.any(splits == "test_live"):
    preds_mfcc_live = baseline_svm.predict(baseline_scaler.transform(X_mfcc[splits == "test_live"]))
    acc_mfcc_live = accuracy_score(y_all[splits == "test_live"], preds_mfcc_live) * 100
    f1_mfcc_live = f1_score(y_all[splits == "test_live"], preds_mfcc_live, average="macro") * 100

# 4. Comparative Benchmark Summary Table
results_data = [
    {
        "System Architecture": "Baseline: MFCC + SVM",
        "Feature Representation": "Handcrafted (40 MFCC mean+std)",
        "Dim": 80,
        "DB Test Acc (%)": round(acc_mfcc_db, 2),
        "DB Test F1 (%)": round(f1_mfcc_db, 2),
        "Live Test Acc (%)": round(acc_mfcc_live, 2),
        "Live Test F1 (%)": round(f1_mfcc_live, 2)
    },
    {
        "System Architecture": "SSL: Wav2Vec2-base + Linear",
        "Feature Representation": "Learned (Contrastive)",
        "Dim": 768,
        "DB Test Acc (%)": round(w2v2_res["acc_db"], 2),
        "DB Test F1 (%)": round(w2v2_res["f1_db"], 2),
        "Live Test Acc (%)": round(w2v2_res["acc_live"], 2),
        "Live Test F1 (%)": round(w2v2_res["f1_live"], 2)
    },
    {
        "System Architecture": "SSL: HuBERT-base + Linear (Main)",
        "Feature Representation": "Learned (Masked Unit Pred.)",
        "Dim": 768,
        "DB Test Acc (%)": round(hubert_res["acc_db"], 2),
        "DB Test F1 (%)": round(hubert_res["f1_db"], 2),
        "Live Test Acc (%)": round(hubert_res["acc_live"], 2),
        "Live Test F1 (%)": round(hubert_res["f1_live"], 2)
    }
]

res_df = pd.DataFrame(results_data)
print("\n" + "="*85)
print("PHASE 4: COMPARATIVE BENCHMARK PERFORMANCE TABLE")
print("="*85)
print(res_df.to_string(index=False))

# 5. Save HuBERT Production Artifact
joblib.dump({
    "model_name": "facebook/hubert-base-ls960",
    "classifier": hubert_res["clf"],
    "scaler": hubert_res["scaler"],
    "label_encoder": le,
    "classes": le.classes_.tolist(),
    "feature_dim": 768
}, MODELS_DIR / "hubert_classifier.joblib")
print(f"\n[OK] Saved production HuBERT bundle to: {MODELS_DIR / 'hubert_classifier.joblib'}")

# 6. Generate Figures: Comparison Bar Chart & HuBERT Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Plot A: Comparison Bar Chart
x = np.arange(len(res_df))
width = 0.35
axes[0].bar(x - width/2, res_df["DB Test Acc (%)"], width, label="Database Test Accuracy", color="#3b82f6")
axes[0].bar(x + width/2, res_df["DB Test F1 (%)"], width, label="Database Test Macro-F1", color="#60a5fa")
axes[0].set_ylabel("Score (%)")
axes[0].set_title("Architecture Comparison: Classical vs. SSL", weight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(res_df["System Architecture"], rotation=15, ha="right")
axes[0].set_ylim(0, 105)
axes[0].legend(loc="upper left")
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

for p in axes[0].patches:
    h = p.get_height()
    if h > 0:
        axes[0].annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2., h),
                         ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")

# Plot B: HuBERT Confusion Matrix
cm = confusion_matrix(hubert_res["y_test_db"], hubert_res["preds_db"], normalize="true") * 100
sns.heatmap(cm, annot=True, fmt=".1f", cmap="Greens", cbar=False,
            xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[1])
axes[1].set_title(f"HuBERT-base Confusion Matrix (Unseen Database Speakers)\nAcc: {hubert_res['acc_db']:.1f}% | Macro-F1: {hubert_res['f1_db']:.1f}%", weight="bold")
axes[1].set_xlabel("Predicted Emotion")
axes[1].set_ylabel("True Emotion")

plt.tight_layout()
benchmark_fig = REPORTS_DIR / "phase4_model_comparison_benchmark.png"
plt.savefig(benchmark_fig, dpi=300)
print(f"[OK] Saved benchmark plot and confusion matrix to: {benchmark_fig}")
