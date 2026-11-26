# Tonewise – Speech Emotion Recognition

End-to-end Speech Emotion Recognition (SER) web application powered by **HuBERT-base** (`facebook/hubert-base-ls960`) embeddings, a Logistic Regression classifier, a FastAPI backend, and a vanilla HTML/CSS/JS frontend.

## Supported Emotions

The model classifies speech into 4 emotion categories:
- **Angry**
- **Happy**
- **Neutral**
- **Sad**

## Prerequisites

- Python 3.10+
- Microphone access (optional, for live browser recording)

---

## Setup & Installation

### Windows (PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt
```

### macOS / Linux (bash / zsh)

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt
```

---

## Model Artifact (`models/hubert_classifier.joblib`)

If `models/hubert_classifier.joblib` is missing, open `Speech_Emotion_Recognition_Backend.ipynb` and run **Steps 1–5** once to download RAVDESS, preprocess the audio, extract HuBERT embeddings, and train and save `models/hubert_classifier.joblib`.

---

## Run the Application

With the virtual environment activated, start the FastAPI server:

```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

Then open in your browser:

- **Tonewise Web App**: http://127.0.0.1:8000/
- **Swagger API Docs**: http://127.0.0.1:8000/docs
- **Health Check**: http://127.0.0.1:8000/health
# Speech-Emotion-Recognition-System-SERS-
