from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from src.audio_utils import validate_and_preprocess_audio
from src.predict import EmotionPredictor
import src.config as config
from pathlib import Path

app = FastAPI(
    title="Speech Emotion Recognition System API",
    description="Backend microservice for real-time speech emotion recognition using HuBERT embeddings.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = None

def get_predictor():
    """Lazily loads the predictor if not already initialized."""
    global predictor
    if predictor is None:
        try:
            predictor = EmotionPredictor()
        except Exception as e:
            print(f"[!] Warning: Could not initialize model: {e}")
    return predictor

@app.on_event("startup")
def load_model():
    get_predictor()

@app.get("/", tags=["UI"])
def serve_dashboard():
    html_file = Path(__file__).resolve().parent / "frontend.html"
    if html_file.exists():
        return FileResponse(html_file)
    return {"message": "Visit /docs for API documentation"}

@app.get("/health", tags=["System"])
def health_check():
    p = get_predictor()
    return {
        "status": "healthy",
        "model_loaded": p is not None,
        "classes": p.classes if p else []
    }

@app.post("/predict", tags=["Inference"])
async def predict_emotion(file: UploadFile = File(..., description="Upload speech audio (.wav, .mp3, .m4a)")):
    p = get_predictor()
    if p is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Train Phase 4 or place hubert_classifier.joblib in models/.")
    try:
        content = await file.read()
        audio_norm, duration = validate_and_preprocess_audio(
            file_bytes=content,
            filename=file.filename,
            target_sr=config.TARGET_SAMPLING_RATE,
            min_duration=config.MIN_DURATION_SECONDS,
            top_db=config.SILENCE_TOP_DB
        )
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio processing error: {str(e)}")

    result = p.predict_clip(audio_norm, duration)
    return {"status": "success", "filename": file.filename, "result": result}

@app.post("/timeline", tags=["Inference"])
async def predict_timeline(
    file: UploadFile = File(..., description="Upload speech audio for timeline analysis"),
    window_sec: float = Query(3.0, ge=1.5, le=10.0),
    hop_sec: float = Query(1.0, ge=0.5, le=5.0)
):
    p = get_predictor()
    if p is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    try:
        content = await file.read()
        audio_norm, duration = validate_and_preprocess_audio(
            file_bytes=content,
            filename=file.filename,
            target_sr=config.TARGET_SAMPLING_RATE,
            min_duration=config.MIN_DURATION_SECONDS,
            top_db=config.SILENCE_TOP_DB
        )
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio processing error: {str(e)}")

    timeline_data = p.predict_timeline(audio_norm, duration, window_sec=window_sec, hop_sec=hop_sec)
    return {"status": "success", "filename": file.filename, "result": timeline_data}
