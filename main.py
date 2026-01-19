from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
import firebase_admin
from firebase_admin import credentials, firestore
from predict import predict_tumor
from datetime import datetime

app = FastAPI()


# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Firebase setup
cred = credentials.Certificate("firebase_key.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = predict_tumor(file_path)

    db.collection("tumor_results").add({
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "risk": result["risk"],
        "recommendation": result["recommendation"],
        "timestamp": datetime.now()
    })

    return result
