# 🥔 Potato Disease Classification using Deep Learning

An end-to-end deep learning project to classify potato leaf diseases using Convolutional Neural Networks (CNN).  
The system supports model training, inference using TensorFlow Serving, and a REST API built with FastAPI.

---

## 🚀 Project Overview

Potato crops are highly affected by diseases such as Early Blight and Late Blight.  
This project uses a CNN-based image classification model to detect potato leaf diseases from images with high accuracy.

---

## 🧠 Model Details

- Architecture: Convolutional Neural Network (CNN)
- Framework: TensorFlow / Keras
- Input: Potato leaf images (256×256)
- Output Classes:
  - Potato___Early_blight
  - Potato___Late_blight
  - Potato___healthy
- Accuracy: ~99%

---

## 🏗️ Project Structure

potato_diseases/
│
├── api/ # FastAPI backend
│ ├── main.py
│ ├── main-tf-serving.py
│ └── requirements.txt
│
├── frontend/ # React frontend (optional)
│
├── saved_models/ # TensorFlow SavedModel (TF Serving)
│
├── training/ # Model training
│ ├── training.ipynb
│ ├── models/
│ │ └── potato_disease_v1.h5
│ └── PlantVillage/
│
├── .gitignore
└── README.md

## ⚙️ Tech Stack

- Python
- TensorFlow / Keras
- FastAPI
- TensorFlow Serving (Docker)
- React (optional frontend)
- Jupyter Notebook

---

## ▶️ How to Run the Project

### 1️⃣ Run TensorFlow Serving (Docker)

```bash
docker run -p 8501:8501 \
-v D:/potato_diseases/saved_models:/models \
-e MODEL_NAME=potatoes_model \
tensorflow/serving

2️⃣ Run FastAPI Backend
cd api
uvicorn main-tf-serving:app --host 0.0.0.0 --port 8000 --reload


Open API Docs:

http://localhost:8000/docs

📸 Sample Prediction Output

Predicted Class: Potato___Early_blight

Confidence: 99.9%

🎯 Use Cases

Smart farming

Crop disease monitoring

AI-based agriculture systems

📌 Future Improvements

Mobile app integration

Real-time camera input

Cloud deployment (AWS/GCP)


👨‍💻 Author

Uma Maheswara Rao
Aspiring AI / ML Engineer


---

## ✅ STEP 2: Save the file

Press  


Ctrl + S


---

## ✅ STEP 3: Commit README to GitHub

In VS Code terminal (root folder):

```bash
git status
git add README.md
git commit -m "Improve README with project overview and setup instructions"
git push
