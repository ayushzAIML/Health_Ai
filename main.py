import joblib
import json
import pandas as pd

# 1️⃣ Load saved pipeline (preprocessing + XGBoost together)
model = joblib.load("diabetes_model.pkl")

# 2️⃣ Load threshold and class mapping
with open("threshold.json") as f:
    threshold = json.load(f)["decision_threshold"]

with open("class_mapping.json") as f:
    class_mapping = json.load(f)

# 3️⃣ New patient data (RAW input — strings allowed ✅)
patient = {
    "gender": 0,
    "age": 45,
    "hypertension": 0,
    "heart_disease": 0,
    "bmi": 26.5,
    "HbA1c_level": 6.2,
    "blood_glucose_level": 150
}

# 4️⃣ Convert to DataFrame (NO manual encoding needed)
X = pd.DataFrame([patient])

# 5️⃣ Predict probability
prob_diabetes = model.predict_proba(X)[0][1]

# 6️⃣ Apply tuned threshold
prediction = int(prob_diabetes >= threshold)

# 7️⃣ Final readable output
result = {
    "prediction": class_mapping[str(prediction)],
    "risk_score": round(prob_diabetes, 3)
}

print(result)