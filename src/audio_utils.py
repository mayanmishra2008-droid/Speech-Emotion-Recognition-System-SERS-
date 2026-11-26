import io
import soundfile as sf
import librosa
import numpy as np

def validate_and_preprocess_audio(file_bytes: bytes, filename: str, target_sr=16000, min_duration=1.0, top_db=25):
    if not file_bytes:
        raise ValueError("Uploaded file is empty (0 bytes received).")
    try:
        audio, sr = sf.read(io.BytesIO(file_bytes))
    except Exception:
        try:
            audio, sr = librosa.load(io.BytesIO(file_bytes), sr=None, mono=True)
        except Exception as e:
            raise ValueError(f"Corrupted or unsupported audio format '{filename}'. Details: {str(e)}")
            
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
        
    audio_trim, _ = librosa.effects.trim(audio, top_db=top_db)
    duration = len(audio_trim) / target_sr
    if duration < min_duration:
        raise ValueError(
            f"Audio duration is too short ({duration:.2f}s). "
            f"Speech Emotion Recognition requires at least {min_duration:.1f}s of active speech."
        )
        
    peak = np.max(np.abs(audio_trim))
    if peak <= 1e-5:
        raise ValueError("Audio clip contains complete silence.")
        
    audio_norm = (audio_trim / peak) * 0.95
    return audio_norm.astype(np.float32), duration
