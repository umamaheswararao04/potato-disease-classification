from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf

# Create app
app = FastAPI(title="Potato Disease Classification API")

# CORS (optional but good)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ LOAD MODEL (absolute path + .keras)
MODEL_PATH = r"D:\potato_diseases\models\potato_disease_model.keras"
MODEL = tf.keras.models.load_model(MODEL_PATH)

# ✅ CLASS NAMES (must match training order)
CLASS_NAMES = [
    "Potato__Early_blight",
    "Potato__Late_blight",
    "Potato__healthy"
]

IMAGE_SIZE = 224


def read_file_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data)).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    image = np.array(image) / 255.0
    return image


@app.get("/ping")
def ping():
    return {"status": "API is alive"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, axis=0)

    predictions = MODEL.predict(img_batch)

    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = float(np.max(predictions[0]))

    return {
        "class": predicted_class,
        "confidence": round(confidence * 100, 2)
    }
