"""Hosted version of the classifier: the same trained weights, run with ONNX Runtime.

PyTorch is too large for a serverless function, so `prepare.py` exports the .pth to ONNX.
"""
import io
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = [
    "burger", "butter_naan", "chai", "chapati", "chole_bhature", "dal_makhani", "dhokla",
    "fried_rice", "idli", "jalebi", "kaathi_rolls", "kadai_paneer", "kulfi", "masala_dosa",
    "momos", "paani_puri", "pakode", "pav_bhaji", "pizza", "samosa",
]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

app = FastAPI(title="Indian Food Classifier API")
session = ort.InferenceSession(os.path.join(HERE, "model.onnx"), providers=["CPUExecutionProvider"])


def preprocess(image: Image.Image) -> np.ndarray:
    """Match the training transform: resize to 224x224, scale to [0, 1], ImageNet normalise."""
    pixels = np.asarray(image.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32)
    return ((pixels / 255 - MEAN) / STD).transpose(2, 0, 1)[None]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read()))
        batch = preprocess(image)
    except (UnidentifiedImageError, OSError):
        return JSONResponse({"error": "That file is not a readable image."}, status_code=400)
    logits = session.run(None, {"image": batch})[0][0]
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    best = int(scores.argmax())
    return {"predicted_class": CLASS_NAMES[best], "confidence": round(float(scores[best]), 4)}


# Mounted last so it does not shadow /predict/.
app.mount("/", StaticFiles(directory=os.path.join(HERE, "static"), html=True), name="static")
