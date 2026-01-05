from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os

# -------------------- APP --------------------
app = FastAPI(title="CardioCare API")

# -------------------- CORS --------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- LOAD MODEL --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cardio_model_knn.pkl")

model = joblib.load(MODEL_PATH)

# -------------------- INPUT SCHEMA --------------------
class CardioInput(BaseModel):
    age: int
    gender: int
    height: float
    weight: float
    ap_hi: int
    ap_lo: int
    cholesterol: int
    gluc: int
    smoke: int
    alco: int
    active: int

# -------------------- ROUTES --------------------
@app.get("/")
def health():
    return {"status": "CardioCare API running"}

@app.post("/predict")
def predict(data: CardioInput):
    """
    Feature order MUST match training:
    [age, gender, height, weight, ap_hi, ap_lo,
     cholesterol, gluc, smoke, alco, active, bmi]
    """

    # ---- FEATURE ENGINEERING (CRITICAL) ----
    height_m = data.height / 100
    bmi = data.weight / (height_m ** 2)

    features = [[
        data.age,
        data.gender,
        data.height,
        data.weight,
        data.ap_hi,
        data.ap_lo,
        data.cholesterol,
        data.gluc,
        data.smoke,
        data.alco,
        data.active,
        bmi
    ]]

    prediction = int(model.predict(features)[0])

    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(features)[0][1])

    return {
        "risk": prediction,
        "probability": probability
    }
