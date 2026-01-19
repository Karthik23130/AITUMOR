import torch
import torch.nn as nn
import cv2
import numpy as np
from model import TumorCNN

# Load model
model = TumorCNN()
model.load_state_dict(torch.load("tumor_model.pth"))
model.eval()

def predict_tumor(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (64,64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # batch dim
    img = np.expand_dims(img, axis=0)  # channel dim
    img_tensor = torch.tensor(img, dtype=torch.float32)

    with torch.no_grad():
        confidence = float(model(img_tensor).item())

    if confidence >= 0.5:
        prediction = "Tumor Detected"
    else:
        prediction = "No Tumor Detected"

    # Risk level
    if confidence < 0.4:
        risk = "Low"
    elif confidence < 0.7:
        risk = "Medium"
    else:
        risk = "High"

    # Recommendation
    if prediction == "Tumor Detected":
        recommendation = "Consult a neurologist and consider further scans"
    else:
        recommendation = "No abnormality detected. Regular checkups advised"

    return {
        "prediction": prediction,
        "confidence": round(confidence*100,2),
        "risk": risk,
        "recommendation": recommendation
    }
