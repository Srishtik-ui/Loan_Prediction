from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import pickle
import os

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Load Pipeline Model
# -----------------------------
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
if not os.path.exists(MODEL_PATH):
    fallback_path = os.path.join(BASE_DIR, "model (1).pkl")
    if os.path.exists(fallback_path):
        MODEL_PATH = fallback_path
    else:
        raise FileNotFoundError("model.pkl not found in project folder")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# -----------------------------
# Input Schema (All 11 Features)
# -----------------------------
class LoanInput(BaseModel):
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Property_Area: str

# -----------------------------
# Serve Frontend
# -----------------------------
@app.get("/")
def home():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))

# -----------------------------
# Prediction Endpoint
# -----------------------------
@app.post("/predict")
def predict(data: LoanInput):

    try:
        # Convert to DataFrame
        payload = data.model_dump() if hasattr(data, "model_dump") else data.dict()
        df = pd.DataFrame([payload])

        # Use pipeline directly (NO manual encoding)
        prediction = model.predict(df)[0]
        is_approved = prediction == "Y" or prediction == 1

        confidence = None
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(df)[0]
                confidence = round(float(max(probs)) * 100, 1)
            except Exception:
                confidence = None

        # Convert result
        result = "Loan Approved ✅" if is_approved else "Loan Rejected ❌"

        return {
            "prediction": result,
            "approved": bool(is_approved),
            "confidence": confidence,
        }

    except Exception as e:
        return {"error": str(e)}