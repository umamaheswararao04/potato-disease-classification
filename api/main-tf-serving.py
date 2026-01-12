from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from io import BytesIO
from PIL import Image
import requests

app = FastAPI(title="Potato Disease Classification (TF Serving)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TF_SERVING_ENDPOINT = "http://localhost:8501/v1/models/potatoes_model:predict"

CLASS_NAMES = [
    "Potato__Early_blight",
    "Potato__Late_blight",
    "Potato__healthy"
]

IMAGE_SIZE = 256


@app.get("/ping")
def ping():
    return {"status": "TF Serving API is alive"}


def read_file_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data)).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    image = np.array(image, dtype=np.float32) / 255.0
    return image


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, axis=0).astype(np.float32)

    payload = {
        "instances": img_batch.tolist()
    }

    try:
        response = requests.post(TF_SERVING_ENDPOINT, json=payload)
        response.raise_for_status()
    except Exception as e:
        return {
            "error": "TensorFlow Serving request failed",
            "details": str(e),
            "tf_response": response.text if "response" in locals() else None
        }

    predictions = np.array(response.json()["predictions"][0])

    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = float(np.max(predictions))

    return {
        "class": predicted_class,
        "confidence": round(confidence * 100, 2)
    }
