"""
Evaluation Module for Crop Prediction
Comprehensive metrics on test set: accuracy, precision, recall, F1, confusion matrix, feature importance
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib

# Import other modules
from src.data_preprocessing import get_prepared_data
from src.model_training import load_all_models, MODELS_DIR


def evaluate_single_model(model, X_test, y_test, model_name, label_encoder):
    """
    Evaluate a single model on the test set.
    
    Returns:
        dict with accuracy, precision, recall, f1, predictions
    """
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics (weighted average for multi-class)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'y_pred': y_pred
    }


def evaluate_all_models(models, X_test, y_test, label_encoder):
    """
    Evaluate all models on the test set.
    
    Returns:
        DataFrame with all metrics for comparison
    """
    
    results = []
    predictions = {}
    
    for name, model in models.items():
        result = evaluate_single_model(model, X_test, y_test, name, label_encoder)
        predictions[name] = result['y_pred']
        results.append({
            'Model': name,
            'Accuracy': result['accuracy'],
            'Precision': result['precision'],
            'Recall': result['recall'],
            'F1-Score': result['f1_score']
        })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Accuracy', ascending=False).reset_index(drop=True)
    
    return results_df, predictions


def plot_confusion_matrix(y_test, y_pred, label_encoder, model_name, save_path=None):
    """
    Generate and optionally save confusion matrix plot.
    """
    
    cm = confusion_matrix(y_test, y_pred)
    
    # For readability, show only top 15 most frequent classes
    class_counts = np.bincount(y_test, minlength=len(label_encoder.classes_))
    top_indices = np.argsort(class_counts)[-15:]
    
    cm_subset = cm[np.ix_(top_indices, top_indices)]
    labels_subset = label_encoder.classes_[top_indices]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_subset, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels_subset, yticklabels=labels_subset, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix - {model_name} (Top 15 Classes)')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return fig


def get_feature_importance(model, feature_cols, model_name):
    """
    Extract feature importance from a model (if available).
    
    Returns:
        DataFrame with feature names and importance scores, or None if not available
    """
    
    importance = None
    
    # Tree-based models have feature_importances_
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    # Linear models have coef_ (take mean absolute for multi-class)
    elif hasattr(model, 'coef_'):
        importance = np.mean(np.abs(model.coef_), axis=0)
    
    if importance is not None:
        df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        return df
    
    return None


def plot_feature_importance(model, feature_cols, model_name, save_path=None):
    """
    Plot feature importance for a model.
    """
    
    importance_df = get_feature_importance(model, feature_cols, model_name)
    
    if importance_df is None:
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(importance_df)))
    bars = ax.barh(importance_df['Feature'], importance_df['Importance'], color=colors)
    ax.set_xlabel('Importance')
    ax.set_ylabel('Feature')
    ax.set_title(f'Feature Importance - {model_name}')
    ax.invert_yaxis()
    
    # Add value labels
    for bar, val in zip(bars, importance_df['Importance']):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{val:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return fig


def plot_model_comparison(results_df, save_path=None):
    """
    Create a bar chart comparing all models across metrics.
    """
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(results_df))
    width = 0.2
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c']
    
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, results_df[metric], width, label=metric, color=color)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison - Test Set Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return fig


def generate_evaluation_report(save_plots=True):
    """
    Generate comprehensive evaluation report on test set.
    
    Returns:
        results_df: DataFrame with all metrics
        best_model_name: Name of the best performing model
    """
    
    # Load data and models
    print("Loading data and models...")
    data = get_prepared_data()
    models, label_encoder, scaler, feature_cols = load_all_models()
    
    X_test = data['X_test'].values
    y_test = data['y_test']
    
    print(f"\nTest set size: {len(X_test)} samples")
    print(f"Number of classes: {len(label_encoder.classes_)}")
    
    # Evaluate all models
    print("\n" + "="*70)
    print("EVALUATION RESULTS - TEST SET (20% Holdout)")
    print("="*70)
    
    results_df, predictions = evaluate_all_models(models, X_test, y_test, label_encoder)
    
    # Print results table
    print("\n" + results_df.to_string(index=False, float_format='%.4f'))
    
    # Best model
    best_model_name = results_df.iloc[0]['Model']
    best_accuracy = results_df.iloc[0]['Accuracy']
    
    print(f"\n{'='*70}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"Test Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    print(f"{'='*70}")
    
    # Generate plots
    if save_plots:
        plots_dir = os.path.join(os.path.dirname(MODELS_DIR), 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        # Model comparison plot
        plot_model_comparison(results_df, os.path.join(plots_dir, 'model_comparison.png'))
        print(f"\nSaved: {plots_dir}/model_comparison.png")
        
        # Feature importance for each model
        for name, model in models.items():
            safe_name = name.lower().replace(' ', '_')
            plot_feature_importance(model, feature_cols, name, 
                                   os.path.join(plots_dir, f'feature_importance_{safe_name}.png'))
        print(f"Saved: feature importance plots for all models")
        
        # Confusion matrix for best model
        plot_confusion_matrix(y_test, predictions[best_model_name], label_encoder, 
                            best_model_name, os.path.join(plots_dir, f'confusion_matrix_best.png'))
        print(f"Saved: confusion matrix for {best_model_name}")
    
    # Detailed classification report for best model
    print(f"\n{'='*70}")
    print(f"CLASSIFICATION REPORT - {best_model_name}")
    print("="*70)
    print(classification_report(y_test, predictions[best_model_name], 
                               target_names=label_encoder.classes_, zero_division=0))
    
    # Save results to CSV
    results_path = os.path.join(MODELS_DIR, 'evaluation_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")
    
    return results_df, best_model_name


if __name__ == "__main__":
    results_df, best_model = generate_evaluation_report(save_plots=True)
