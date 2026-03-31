# 🌾 Crop Prediction System

A high-accuracy machine learning crop recommendation system that predicts suitable crops based on soil nutrients and environmental conditions.

## 🎯 Model Performance (Test Set - 20% Holdout)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** | **99.77%** | **99.78%** | **99.77%** | **99.77%** |
| Naive Bayes | 99.55% | 99.59% | 99.55% | 99.54% |
| Extra Trees | 99.32% | 99.37% | 99.32% | 99.32% |
| SVM | 99.09% | 99.15% | 99.09% | 99.09% |
| Gradient Boosting | 98.41% | 98.52% | 98.41% | 98.41% |
| Decision Tree | 98.41% | 98.48% | 98.41% | 98.39% |
| KNN | 98.18% | 98.24% | 98.18% | 98.18% |
| Logistic Regression | 97.95% | 98.16% | 97.95% | 97.94% |
| Neural Network | 96.36% | 96.48% | 96.36% | 96.37% |

**All 9 models achieve >96% accuracy!**

## Features

- **9 High-Accuracy ML Models** (all >90% accuracy threshold)
- **Flask Web Interface** with model selector dropdown
- **REST API** for programmatic access
- **22 Crop Classes** with balanced training data
- **60-20-20 Data Split** (training/validation/test)

## Installation

```bash
cd "CROP PREDICTION"
pip3 install -r requirements.txt
```

## Usage

### Web Interface

```bash
python3 app.py
```

Then open **http://localhost:5001** in your browser.

### REST API

**Predict with specific model:**
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"model":"Random Forest","n":90,"p":42,"k":43,"temperature":21,"humidity":80,"ph":6.5,"rainfall":200}'
```

**Compare all models:**
```bash
curl -X POST http://localhost:5001/predict_all \
  -H "Content-Type: application/json" \
  -d '{"n":90,"p":42,"k":43,"temperature":21,"humidity":80,"ph":6.5,"rainfall":200}'
```

**Get available models:**
```bash
curl http://localhost:5001/models
```

### Python API

```python
from src.utils import quick_predict

crop = quick_predict(
    n=90, p=42, k=43,
    ph=6.5, temperature=21,
    humidity=80, rainfall=200,
    model_name='Random Forest'
)
print(f"Recommended: {crop}")  # Output: rice
```

## Project Structure

```
CROP PREDICTION/
├── dataset/                    # Training dataset
│   └── Crop_recommendation.csv # 2200 samples, 22 crops
├── src/
│   ├── data_preprocessing.py   # Data loading and splitting
│   ├── model_training.py       # ML model training (9 models)
│   ├── evaluation.py           # Metrics and visualization
│   └── utils.py                # Helper functions
├── models/                     # 9 trained models (.joblib)
├── templates/                  # Flask HTML templates
│   └── index.html
├── plots/                      # Evaluation plots
├── app.py                      # Flask web application
├── requirements.txt
└── README.md
```

## Input Features

| Feature | Description | Range |
|---------|-------------|-------|
| N | Nitrogen content | 0-200 kg/ha |
| P | Phosphorus content | 0-150 kg/ha |
| K | Potassium content | 0-300 kg/ha |
| pH | Soil acidity | 3.0-10.0 |
| Temperature | Average temp | 0-50 °C |
| Humidity | Relative humidity | 0-100% |
| Rainfall | Annual rainfall | 0-500 mm |

## Supported Crops (22)

Apple, Banana, Blackgram, Chickpea, Coconut, Coffee, Cotton, Grapes, Jute, Kidneybeans, Lentil, Maize, Mango, Mothbeans, Mungbean, Muskmelon, Orange, Papaya, Pigeonpeas, Pomegranate, Rice, Watermelon

## Retraining Models

```bash
python3 -m src.model_training  # Train all models
python3 -m src.evaluation      # Generate evaluation report
```

## Dependencies

- pandas, numpy, scikit-learn
- flask
- matplotlib, seaborn
- joblib

## License

MIT License
