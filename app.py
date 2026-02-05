from fastapi import FastAPI
from pydantic import BaseModel
import base64
import librosa
import numpy as np
import joblib
import os
import soundfile as sf

app = FastAPI()

model = joblib.load("model.pkl")

class AudioRequest(BaseModel):
    audio_base64: str
    language: str

def extract_features(path):
    audio, sr = librosa.load(path, sr=22050)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=60)
    return np.mean(mfcc.T, axis=0)

@app.post("/detect")
def detect(req: AudioRequest):

    try:
        audio_bytes = base64.b64decode(req.audio_base64)

        with open("temp.wav", "wb") as f:
            f.write(audio_bytes)

        features = extract_features("temp.wav")
        features = features.reshape(1, -1)

        prediction = model.predict(features)[0]
        confidence = float(max(model.predict_proba(features)[0]))

        os.remove("temp.wav")

        label = "AI Generated" if prediction == 1 else "Human Voice"

        return {
            "prediction": label,
            "confidence": round(confidence,2),
            "language": req.language
        }

    except Exception as e:
        return {"error": str(e)}