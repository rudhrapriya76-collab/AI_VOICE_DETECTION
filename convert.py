import librosa
import soundfile as sf
import os

input_folder = "dataset/human"
output_folder = "dataset/human_wav"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if "mp3" in file:
        input_path = os.path.join(input_folder, file)
        audio, sr = librosa.load(input_path, sr=None)
        output_name = file.rsplit(".", 2)[0] + ".wav" if file.endswith(".mp3") else file.replace(".mp3", ".wav")
        output_path = os.path.join(output_folder, output_name)
        sf.write(output_path, audio, sr)
        print(f"Converted: {file} -> {output_name}")

print("Conversion Completed")