"""
Model Training Module for Crop Prediction
Trains and compares ML algorithms - keeps only high accuracy models (>90%)
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Import data preprocessing
from src.data_preprocessing import get_prepared_data

# Model save directory
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

# Minimum accuracy threshold for models to be kept
MIN_ACCURACY_THRESHOLD = 0.90


def get_models_with_params():
    """
    Define ML models with optimized hyperparameter grids.
    """
    
    models = {
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42, n_jobs=-1),
            'params': {
                'n_estimators': [100, 200, 300],
                'max_depth': [15, 20, 25, None],
                'min_samples_split': [2, 3, 5],
                'min_samples_leaf': [1, 2],
                'max_features': ['sqrt', 'log2']
            }
        },
        'Extra Trees': {
            'model': ExtraTreesClassifier(random_state=42, n_jobs=-1),
            'params': {
                'n_estimators': [100, 200, 300],
                'max_depth': [15, 20, None],
                'min_samples_split': [2, 5],
                'max_features': ['sqrt', 'log2']
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 150, 200],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [5, 7, 10],
                'min_samples_split': [2, 5]
            }
        },
        'SVM': {
            'model': SVC(random_state=42, probability=True),
            'params': {
                'C': [1, 10, 100],
                'kernel': ['rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.1]
            }
        },
        'KNN': {
            'model': KNeighborsClassifier(n_jobs=-1),
            'params': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan', 'minkowski']
            }
        },
        'Decision Tree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {
                'max_depth': [10, 15, 20, 25, None],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy'],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'Naive Bayes': {
            'model': GaussianNB(),
            'params': {
                'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
            }
        },
        'Logistic Regression': {
            'model': LogisticRegression(random_state=42, max_iter=2000, n_jobs=-1),
            'params': {
                'C': [0.1, 1, 10, 100],
                'solver': ['lbfgs', 'saga']
            }
        },
        'Neural Network': {
            'model': MLPClassifier(random_state=42, max_iter=1000, early_stopping=True),
            'params': {
                'hidden_layer_sizes': [(100,), (100, 50), (150, 100, 50)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }
    }
    
    return models


def train_single_model(name, model_config, X_train, y_train, X_val, y_val):
    """
    Train a single model with hyperparameter tuning using GridSearchCV.
    Uses cross-validation for better generalization.
    
    Returns:
        best_model: Trained model with best hyperparameters
        best_params: Best hyperparameters found
        val_score: Validation accuracy
        cv_score: Cross-validation score
    """
    
    print(f"\n{'='*50}")
    print(f"Training: {name}")
    print(f"{'='*50}")
    
    # GridSearchCV for hyperparameter tuning with cross-validation
    grid_search = GridSearchCV(
        model_config['model'],
        model_config['params'],
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0,
        refit=True
    )
    
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    cv_score = grid_search.best_score_
    
    # Evaluate on validation set
    val_score = best_model.score(X_val, y_val)
    
    print(f"Best parameters: {best_params}")
    print(f"Cross-validation accuracy: {cv_score:.4f}")
    print(f"Validation accuracy: {val_score:.4f}")
    
    return best_model, best_params, val_score, cv_score


def train_all_models(data=None):
    """
    Train all models and keep only those with accuracy >= 90%.
    
    Args:
        data: Optional preprocessed data dict. If None, will load fresh.
    
    Returns:
        trained_models: Dict with model name -> trained model (only high accuracy)
        results: Dict with training results (params, val_score, cv_score)
    """
    
    # Load data if not provided
    if data is None:
        data = get_prepared_data()
    
    X_train = data['X_train'].values
    X_val = data['X_val'].values
    y_train = data['y_train']
    y_val = data['y_val']
    
    # Get model configs
    models_config = get_models_with_params()
    
    # Train each model
    trained_models = {}
    results = {}
    
    for name, config in models_config.items():
        model, params, val_score, cv_score = train_single_model(
            name, config, X_train, y_train, X_val, y_val
        )
        
        # Only keep models with >= 90% accuracy
        if val_score >= MIN_ACCURACY_THRESHOLD:
            trained_models[name] = model
            results[name] = {
                'best_params': params,
                'val_accuracy': val_score,
                'cv_accuracy': cv_score
            }
            print(f"✓ {name} ACCEPTED (accuracy >= {MIN_ACCURACY_THRESHOLD*100:.0f}%)")
        else:
            print(f"✗ {name} REJECTED (accuracy {val_score:.2%} < {MIN_ACCURACY_THRESHOLD*100:.0f}%)")
    
    # Print summary
    print("\n" + "="*70)
    print(f"TRAINING SUMMARY - Models with Accuracy >= {MIN_ACCURACY_THRESHOLD*100:.0f}%")
    print("="*70)
    print(f"{'Model':<25} {'Val Accuracy':>15} {'CV Accuracy':>15}")
    print("-"*70)
    
    for name, res in sorted(results.items(), key=lambda x: x[1]['val_accuracy'], reverse=True):
        print(f"{name:<25} {res['val_accuracy']:>15.4f} {res['cv_accuracy']:>15.4f}")
    
    print(f"\nTotal models accepted: {len(trained_models)} / {len(models_config)}")
    
    return trained_models, results, data


def save_models(trained_models, data):
    """
    Save all trained models, label encoder, and scaler.
    Only saves models that passed the accuracy threshold.
    """
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Clear old models
    for f in os.listdir(MODELS_DIR):
        if f.endswith('.joblib'):
            os.remove(os.path.join(MODELS_DIR, f))
    
    # Save each accepted model
    for name, model in trained_models.items():
        filename = name.lower().replace(' ', '_') + '.joblib'
        filepath = os.path.join(MODELS_DIR, filename)
        joblib.dump(model, filepath)
        print(f"Saved: {filepath}")
    
    # Save label encoder and scaler
    joblib.dump(data['label_encoder'], os.path.join(MODELS_DIR, 'label_encoder.joblib'))
    joblib.dump(data['scaler'], os.path.join(MODELS_DIR, 'scaler.joblib'))
    joblib.dump(data['feature_cols'], os.path.join(MODELS_DIR, 'feature_cols.joblib'))
    
    # Save list of accepted model names
    model_names = list(trained_models.keys())
    joblib.dump(model_names, os.path.join(MODELS_DIR, 'model_names.joblib'))
    
    print(f"\n{len(trained_models)} high-accuracy models saved to: {MODELS_DIR}")


def load_model(model_name):
    """
    Load a single trained model by name.
    """
    filename = model_name.lower().replace(' ', '_') + '.joblib'
    filepath = os.path.join(MODELS_DIR, filename)
    return joblib.load(filepath)


def load_all_models():
    """
    Load all trained models, label encoder, and scaler.
    
    Returns:
        models: Dict with model name -> model
        label_encoder: Fitted LabelEncoder
        scaler: Fitted StandardScaler
        feature_cols: List of feature column names
    """
    
    # Load list of saved model names
    model_names_path = os.path.join(MODELS_DIR, 'model_names.joblib')
    if os.path.exists(model_names_path):
        model_names = joblib.load(model_names_path)
    else:
        # Fallback to detecting from files
        model_names = []
        for f in os.listdir(MODELS_DIR):
            if f.endswith('.joblib') and f not in ['label_encoder.joblib', 'scaler.joblib', 'feature_cols.joblib', 'model_names.joblib']:
                name = f.replace('.joblib', '').replace('_', ' ').title()
                model_names.append(name)
    
    models = {}
    for name in model_names:
        models[name] = load_model(name)
    
    label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.joblib'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, 'feature_cols.joblib'))
    
    return models, label_encoder, scaler, feature_cols


if __name__ == "__main__":
    # Train all models
    print("Starting model training...")
    trained_models, results, data = train_all_models()
    
    # Save models
    save_models(trained_models, data)
    
    print("\nTraining complete!")
