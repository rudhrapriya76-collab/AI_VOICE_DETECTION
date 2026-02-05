import base64

with open("dataset/human_wav/h1.wav", "rb") as f:
    encoded = base64.b64encode(f.read()).decode()

print(encoded)