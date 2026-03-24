from fastapi import FastAPI
import joblib
import numpy as np
import json
from pydantic import BaseModel, Field
from typing import List

app = FastAPI(title="Credit Card Fraud Detection API")


# Load model and feature names

model = joblib.load("fraud_model.pkl")

with open("features.json") as f:
    features = json.load(f)


# Request Schema

class Transaction(BaseModel):

    data: List[float] = Field(
        ...,
        example=[
            0.12, -1.45, 0.33, 0.78, -0.55,
            1.23, -0.44, 0.67, -0.91, 0.10,
            0.45, -0.32, 0.89, -1.12, 0.56,
            0.77, -0.21, 0.43, 0.65, -0.76,
            0.14, 0.23, -0.56, 0.88, -0.91,
            0.11, 0.34, -0.22, 150.75,
            0.45, -0.66
        ]
    )


# Home Endpoint

@app.get("/")
def home():
    return {
        "message": "Fraud Detection API Running",
        "expected_features": model.n_features_in_
    }

# Model Information

@app.get("/model-info")
def model_info():
    return {
        "total_features": model.n_features_in_,
        "feature_names": features
    }


# Example Input

@app.get("/example")
def example():
    return {
        "data": [0] * model.n_features_in_
    }


# Prediction Endpoint

@app.post("/predict")
def predict(transaction: Transaction):

    values = np.array(transaction.data).reshape(1, -1)

    # Validate feature length
    if values.shape[1] != model.n_features_in_:
        return {
            "error": f"Model expects {model.n_features_in_} features but received {values.shape[1]}"
        }

    # Model prediction
    prediction = model.predict(values)[0]

    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(values)[0][1])

    # Feature importance
    importance = None
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_.tolist()
    elif hasattr(model, "coef_"):
        importance = model.coef_[0].tolist()

    return {
        "prediction": int(prediction),
        "fraud_probability": probability,
        "feature_importance": importance,
        "features": features
    }