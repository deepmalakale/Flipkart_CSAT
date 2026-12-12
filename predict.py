import os
import json
import joblib
import numpy as np
import pandas as pd
from faker import Faker
from preprocessing import preprocess_and_split

MODEL_DIR = "models"
fake = Faker()

def load_model():
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Train the project first using: python main.py")
    model = joblib.load(model_path)
    name_path = os.path.join(MODEL_DIR, "best_model_name.txt")
    name = open(name_path, encoding="utf-8").read().strip()
    return model, name

def generate_fake_input(X_train):
    values = {}
    for col in X_train.columns:
        series = X_train[col].dropna()
        if series.empty:
            values[col] = np.nan
        elif pd.api.types.is_numeric_dtype(series):
            low, high = float(series.min()), float(series.max())
            values[col] = low if low == high else float(np.random.uniform(low, high))
        else:
            values[col] = np.random.choice(series.unique())
    return pd.DataFrame([values], columns=X_train.columns)

def predict_csat(model, model_name, fake_input):
    prediction = int(model.predict(fake_input)[0])
    if model_name.lower() == "xgboost":
        encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
        prediction = int(encoder.inverse_transform([prediction])[0])
    return prediction

def main():
    X_train, _, _, _, _ = preprocess_and_split()
    model, model_name = load_model()
    fake_input = generate_fake_input(X_train)
    score = predict_csat(model, model_name, fake_input)

    labels = {
        1: "Very Dissatisfied",
        2: "Dissatisfied",
        3: "Neutral",
        4: "Satisfied",
        5: "Very Satisfied"
    }
    print("\nGenerated sample customer:", fake.name())
    print(fake_input.to_string(index=False))
    print("\nModel:", model_name)
    print("Predicted CSAT:", score, "-", labels.get(score, "Unknown"))

if __name__ == "__main__":
    main()
