"""
Flask Web Application for Crop Prediction
REST API + Web Interface with Model Selector
"""

from flask import Flask, render_template, request, jsonify
import os
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Global variables for loaded models
models = {}
label_encoder = None
scaler = None
feature_cols = None
eval_results = None


def load_models():
    """Load all trained models and artifacts."""
    global models, label_encoder, scaler, feature_cols, eval_results
    
    # Load model names
    model_names = joblib.load(os.path.join(MODELS_DIR, 'model_names.joblib'))
    
    # Load each model
    for name in model_names:
        filename = name.lower().replace(' ', '_') + '.joblib'
        filepath = os.path.join(MODELS_DIR, filename)
        if os.path.exists(filepath):
            models[name] = joblib.load(filepath)
    
    # Load preprocessing artifacts
    label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.joblib'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, 'feature_cols.joblib'))
    
    # Load evaluation results
    eval_path = os.path.join(MODELS_DIR, 'evaluation_results.csv')
    if os.path.exists(eval_path):
        eval_results = pd.read_csv(eval_path)
    
    return models, label_encoder, scaler, feature_cols, eval_results


def predict_crop(model_name, n, p, k, temperature, humidity, ph, rainfall):
    """Make crop prediction using specified model."""
    
    model = models.get(model_name)
    if model is None:
        return None, None, None
    
    # Prepare input
    input_values = [n, p, k, temperature, humidity, ph, rainfall]
    input_df = pd.DataFrame([input_values], columns=feature_cols)
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    crop_name = label_encoder.inverse_transform([prediction])[0]
    
    # Get probabilities if available
    confidence = 1.0
    top_predictions = []
    
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(input_scaled)[0]
        top_indices = np.argsort(probabilities)[-5:][::-1]
        confidence = probabilities[top_indices[0]]
        top_predictions = [
            {'crop': label_encoder.inverse_transform([i])[0].title(), 
             'probability': float(probabilities[i])}
            for i in top_indices
        ]
    else:
        top_predictions = [{'crop': crop_name.title(), 'probability': 1.0}]
    
    return crop_name.title(), confidence, top_predictions


@app.route('/')
def index():
    """Render main page."""
    model_list = sorted(models.keys(), 
                       key=lambda x: eval_results[eval_results['Model']==x]['Accuracy'].values[0] 
                       if eval_results is not None else 0, 
                       reverse=True)
    
    # Get model stats
    model_stats = {}
    if eval_results is not None:
        for _, row in eval_results.iterrows():
            model_stats[row['Model']] = {
                'accuracy': f"{row['Accuracy']*100:.2f}%",
                'precision': f"{row['Precision']*100:.2f}%",
                'recall': f"{row['Recall']*100:.2f}%",
                'f1': f"{row['F1-Score']*100:.2f}%"
            }
    
    return render_template('index.html', 
                          models=model_list, 
                          model_stats=model_stats,
                          crops=sorted(label_encoder.classes_))


@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for crop prediction."""
    try:
        data = request.get_json() if request.is_json else request.form
        
        model_name = data.get('model', 'Random Forest')
        n = float(data.get('n', 0))
        p = float(data.get('p', 0))
        k = float(data.get('k', 0))
        temperature = float(data.get('temperature', 25))
        humidity = float(data.get('humidity', 50))
        ph = float(data.get('ph', 6.5))
        rainfall = float(data.get('rainfall', 100))
        
        crop, confidence, top_predictions = predict_crop(
            model_name, n, p, k, temperature, humidity, ph, rainfall
        )
        
        if crop is None:
            return jsonify({'error': f'Model "{model_name}" not found'}), 400
        
        return jsonify({
            'success': True,
            'model': model_name,
            'prediction': crop,
            'confidence': f"{confidence*100:.2f}%",
            'top_predictions': top_predictions,
            'input': {
                'n': n, 'p': p, 'k': k,
                'temperature': temperature, 'humidity': humidity,
                'ph': ph, 'rainfall': rainfall
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_all', methods=['POST'])
def predict_all():
    """Predict with all models for comparison."""
    try:
        data = request.get_json() if request.is_json else request.form
        
        n = float(data.get('n', 0))
        p = float(data.get('p', 0))
        k = float(data.get('k', 0))
        temperature = float(data.get('temperature', 25))
        humidity = float(data.get('humidity', 50))
        ph = float(data.get('ph', 6.5))
        rainfall = float(data.get('rainfall', 100))
        
        results = []
        for model_name in models.keys():
            crop, confidence, _ = predict_crop(
                model_name, n, p, k, temperature, humidity, ph, rainfall
            )
            
            # Get model accuracy from eval results
            accuracy = "N/A"
            if eval_results is not None:
                acc_row = eval_results[eval_results['Model'] == model_name]
                if len(acc_row) > 0:
                    accuracy = f"{acc_row['Accuracy'].values[0]*100:.2f}%"
            
            results.append({
                'model': model_name,
                'prediction': crop,
                'confidence': f"{confidence*100:.2f}%",
                'model_accuracy': accuracy
            })
        
        # Sort by model accuracy
        results.sort(key=lambda x: float(x['model_accuracy'].replace('%', '')) 
                    if x['model_accuracy'] != 'N/A' else 0, reverse=True)
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/models')
def get_models():
    """Get list of available models with their stats."""
    model_list = []
    for name in models.keys():
        stats = {'name': name}
        if eval_results is not None:
            row = eval_results[eval_results['Model'] == name]
            if len(row) > 0:
                stats['accuracy'] = float(row['Accuracy'].values[0])
                stats['precision'] = float(row['Precision'].values[0])
                stats['recall'] = float(row['Recall'].values[0])
                stats['f1_score'] = float(row['F1-Score'].values[0])
        model_list.append(stats)
    
    model_list.sort(key=lambda x: x.get('accuracy', 0), reverse=True)
    return jsonify({'models': model_list})


@app.route('/crops')
def get_crops():
    """Get list of all crops the model can predict."""
    return jsonify({'crops': sorted([c.title() for c in label_encoder.classes_])})


# Initialize models on startup
with app.app_context():
    models, label_encoder, scaler, feature_cols, eval_results = load_models()
    print(f"Loaded {len(models)} models: {list(models.keys())}")


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
