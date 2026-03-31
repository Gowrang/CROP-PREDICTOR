"""
Utility Functions for Crop Prediction
"""

import os
import joblib
import numpy as np
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')


def quick_predict(n, p, k, ph=6.5, temperature=25.0, humidity=50.0, rainfall=100.0, model_name='Random Forest'):
    """
    Quick prediction function for command-line use.
    
    Args:
        n: Nitrogen content (0-200)
        p: Phosphorus content (0-150)
        k: Potassium content (0-300)
        ph: Soil pH (3.0-10.0)
        temperature: Temperature in Celsius
        humidity: Relative humidity percentage
        rainfall: Annual rainfall in mm
        model_name: Name of model to use
    
    Returns:
        Predicted crop name
    """
    
    # Load model and artifacts
    model_file = model_name.lower().replace(' ', '_') + '.joblib'
    model = joblib.load(os.path.join(MODELS_DIR, model_file))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
    label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.joblib'))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, 'feature_cols.joblib'))
    
    # Prepare input
    input_values = [n, p, k, ph, temperature, humidity, rainfall]
    input_df = pd.DataFrame([input_values], columns=feature_cols)
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    crop_name = label_encoder.inverse_transform([prediction])[0]
    
    return crop_name


def get_all_crop_names():
    """Return list of all crop names the model can predict."""
    label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.joblib'))
    return list(label_encoder.classes_)


def get_model_names():
    """Return list of available model names."""
    return [
        'Random Forest', 'Decision Tree', 'Logistic Regression',
        'SVM', 'KNN', 'Gradient Boosting'
    ]


if __name__ == "__main__":
    # Test quick prediction
    crop = quick_predict(n=90, p=42, k=43, ph=6.5, temperature=20.9, humidity=82.0, rainfall=203.0)
    print(f"Predicted crop: {crop}")
    
    print(f"\nAvailable crops: {get_all_crop_names()}")
