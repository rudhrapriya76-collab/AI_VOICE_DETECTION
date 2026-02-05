import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from extract_features import extract_features


def get_audio_files(folder):
    if not os.path.isdir(folder):
        return []
    return [f for f in os.listdir(folder) if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg'))]


def main():
    X = []
    y = []

    human_path = "dataset/human"
    ai_path = "dataset/ai"

    for file in get_audio_files(human_path):
        path = os.path.join(human_path, file)
        features = extract_features(path)
        X.append(features)
        y.append(0)

    for file in get_audio_files(ai_path):
        path = os.path.join(ai_path, file)
        features = extract_features(path)
        X.append(features)
        y.append(1)

    if len(X) == 0:
        print("No audio files found for training.")
        return

    X = np.array(X)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, "model.pkl")
    print("Model Trained & Saved")


if __name__ == "__main__":
    main()