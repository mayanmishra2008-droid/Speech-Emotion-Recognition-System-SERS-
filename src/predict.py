import torch
import joblib
import numpy as np
from pathlib import Path
from transformers import AutoFeatureExtractor, AutoModel
import src.config as config

class EmotionPredictor:
    def __init__(self, model_path: Path = config.MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {model_path}. "
                "Ensure hubert_classifier.joblib is placed in the models/ folder."
            )
        self.bundle = joblib.load(model_path)
        self.clf = self.bundle["classifier"]
        self.scaler = self.bundle["scaler"]
        self.classes = self.bundle["classes"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[*] Loading HuBERT backbone on: {self.device}")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
        self.encoder = AutoModel.from_pretrained("facebook/hubert-base-ls960").to(self.device).eval()

    def _extract_embedding(self, audio_16k: np.ndarray) -> np.ndarray:
        inputs = self.feature_extractor(audio_16k, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = self.encoder(inputs.input_values.to(self.device))
            return torch.mean(outputs.last_hidden_state, dim=1).squeeze().cpu().numpy()

    def predict_clip(self, audio_16k: np.ndarray, duration: float) -> dict:
        emb = self._extract_embedding(audio_16k)
        probs = self.clf.predict_proba(self.scaler.transform(emb.reshape(1, -1)))[0]
        top_idx = int(np.argmax(probs))
        return {
            "predicted_emotion": self.classes[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            "audio_duration_seconds": round(duration, 2)
        }

    def predict_timeline(self, audio_16k: np.ndarray, duration: float, window_sec: float = 3.0, hop_sec: float = 1.0) -> dict:
        sr = 16000
        win_samples = int(window_sec * sr)
        hop_samples = int(hop_sec * sr)
        windows = []
        for start_idx in range(0, max(1, len(audio_16k) - win_samples + 1), hop_samples):
            chunk = audio_16k[start_idx:start_idx + win_samples]
            if len(chunk) < win_samples:
                chunk = np.pad(chunk, (0, win_samples - len(chunk)))
            emb = self._extract_embedding(chunk)
            probs = self.clf.predict_proba(self.scaler.transform(emb.reshape(1, -1)))[0]
            top_idx = int(np.argmax(probs))
            windows.append({
                "timestamp": round((start_idx + win_samples / 2) / sr, 2),
                "predicted_emotion": self.classes[top_idx],
                "confidence": round(float(probs[top_idx]), 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)}
            })
        return {
            "total_duration_seconds": round(duration, 2),
            "window_size_seconds": window_sec,
            "hop_size_seconds": hop_sec,
            "timeline": windows
        }
