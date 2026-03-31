"""
Data Preprocessing Module for Crop Prediction
High-accuracy strategy: Use Crop_recommendation.csv with complete features
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

# Dataset paths
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dataset')


def load_primary_dataset():
    """
    Load Crop_recommendation.csv - the best structured dataset with:
    - Complete features (no missing values)
    - 2200 samples, 22 crops
    - 100 balanced samples per crop
    """
    df = pd.read_csv(os.path.join(DATASET_DIR, 'Crop_recommendation.csv'))
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={'label': 'crop'})
    return df


def preprocess_and_merge():
    """
    Use high-quality Crop_recommendation.csv for accurate predictions.
    This dataset has complete features and balanced classes.
    """
    
    df = load_primary_dataset()
    
    # Standardize crop names
    df['crop'] = df['crop'].str.lower().str.strip()
    
    print(f"Dataset shape: {df.shape}")
    print(f"Unique crops: {df['crop'].nunique()}")
    print(f"Features: {[c for c in df.columns if c != 'crop']}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"\nCrop distribution:\n{df['crop'].value_counts()}")
    
    return df


def prepare_features_and_target(df):
    """
    Prepare features (X) and target (y) for model training.
    Encodes categorical target and scales numeric features.
    """
    
    # Feature columns (exclude 'crop')
    feature_cols = [c for c in df.columns if c != 'crop']
    
    X = df[feature_cols].copy()
    y = df['crop'].copy()
    
    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
    
    return X_scaled, y_encoded, label_encoder, scaler, feature_cols


def split_data(X, y, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=42):
    """
    Split data into train, validation, and test sets (60-20-20 by default).
    
    Args:
        X: Features DataFrame
        y: Target array (encoded)
        train_ratio: Proportion for training (default 0.6)
        val_ratio: Proportion for validation (default 0.2)
        test_ratio: Proportion for testing (default 0.2)
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, "Ratios must sum to 1"
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_state, stratify=y
    )
    
    # Second split: separate validation from training
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio_adjusted, random_state=random_state, stratify=y_temp
    )
    
    print(f"Data split (60-20-20):")
    print(f"  Training set:   {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Validation set: {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
    print(f"  Test set:       {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_prepared_data():
    """
    Main function to get fully prepared data ready for model training.
    
    Returns:
        dict with keys: X_train, X_val, X_test, y_train, y_val, y_test,
                       label_encoder, scaler, feature_cols, crop_names
    """
    
    # Load and merge datasets
    merged_df = preprocess_and_merge()
    
    # Prepare features and target
    X, y, label_encoder, scaler, feature_cols = prepare_features_and_target(merged_df)
    
    # Split data 60-20-20
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'label_encoder': label_encoder,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'crop_names': label_encoder.classes_
    }


if __name__ == "__main__":
    # Test the preprocessing pipeline
    data = get_prepared_data()
    print(f"\nFeature columns: {data['feature_cols']}")
    print(f"Crop classes: {list(data['crop_names'])}")
