from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="ML Prediction API")

model = joblib.load("model.pkl")

class InputData(BaseModel):
    med_inc: float
    house_age: float
    ave_rooms: float

@app.get("/")
def home():
    return {"status": "API is live! Go to /docs to test /predict"}

@app.post("/predict")
def predict(data: InputData):
    features = np.array([[data.med_inc, data.house_age, data.ave_rooms]])
    prediction = model.predict(features)[0]
    return {
        "predicted_house_value": round(float(prediction), 3)
    }
