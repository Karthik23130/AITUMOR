import firebase_admin
from firebase_admin import credentials, firestore
from datetime import datetime

if not firebase_admin._apps:
    cred = credentials.Certificate("firebase_key.json")
    firebase_admin.initialize_app(cred)

db = firestore.client()

def save_scan_result(scan_id, tumor_type, tumor_size):
    db.collection("brain_scans").document(scan_id).set({
        "tumor_type": tumor_type,
        "tumor_size": tumor_size,
        "timestamp": datetime.utcnow()
    })
