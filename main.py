from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# تحميل النموذج والمشفّر
model = joblib.load("lightgbm_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

app = FastAPI()

class PlanetData(BaseModel):
    koi_period: float
    koi_duration: float
    koi_depth: float
    koi_prad: float | None = None

@app.post("/predict")
def predict(data: PlanetData):
    features = ['koi_period', 'koi_duration', 'koi_prad', 'koi_depth']
    input_df = pd.DataFrame([[data.koi_period, data.koi_duration, data.koi_prad, data.koi_depth]],
                            columns=features)
    probs = model.predict_proba(input_df)[0]
    result = {
        label_encoder.classes_[i]: float(probs[i]) for i in range(len(probs))
    }
    predicted_class = label_encoder.inverse_transform([probs.argmax()])[0]
    
    return {
        "prediction": predicted_class,
        "probabilities": result
    }
