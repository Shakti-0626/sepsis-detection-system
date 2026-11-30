"""
train.py
End-to-end Machine Learning training pipeline for early Sepsis prediction.
Includes clinical feature engineering (qSOFA, SIRS, Shock Index),
missing-value imputation, class imbalance handling, and XGBoost training.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb
import joblib

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from data.generate_sample_data import generate_sepsis_dataset

RAW_FEATURES = [
    'Age', 'ICULOS', 'HR', 'O2Sat', 'Temp', 
    'SBP', 'DBP', 'MAP', 'Resp', 'WBC', 
    'Platelets', 'Creatinine', 'Lactate', 'Bilirubin', 'Glucose'
]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes clinically validated derived metrics:
    - Shock Index (HR / SBP)
    - Pulse Pressure (SBP - DBP)
    - qSOFA Score (Quick Sequential Organ Failure Assessment)
    - SIRS Criteria Score (Systemic Inflammatory Response Syndrome)
    - Hypotension Flag (MAP < 65 mmHg)
    """
    data = df.copy()
    
    # Shock Index = HR / SBP (normal 0.5 - 0.7; shock threshold > 0.9)
    safe_sbp = np.where(data['SBP'] <= 10, 10, data['SBP'])
    data['Shock_Index'] = (data['HR'] / safe_sbp).round(3)
    
    # Pulse Pressure
    data['Pulse_Pressure'] = (data['SBP'] - data['DBP']).round(1)
    
    # Hypotension indicator (MAP < 65 mm Hg is standard sepsis target)
    data['Hypotension'] = (data['MAP'] < 65).astype(int)
    
    # qSOFA: 1 pt for Resp >= 22, 1 pt for SBP <= 100, 1 pt for MAP < 65
    qsofa = (
        (data['Resp'] >= 22).astype(int) +
        (data['SBP'] <= 100).astype(int) +
        (data['MAP'] < 65).astype(int)
    )
    data['qSOFA_Score'] = qsofa
    
    # SIRS: 1 pt for Temp (>38.3 or <36), 1 pt HR > 90, 1 pt Resp > 20, 1 pt WBC (>12 or <4)
    temp_sirs = ((data['Temp'] > 38.3) | (data['Temp'] < 36.0)).fillna(False).astype(int)
    hr_sirs = (data['HR'] > 90).astype(int)
    resp_sirs = (data['Resp'] > 20).astype(int)
    wbc_sirs = ((data['WBC'] > 12.0) | (data['WBC'] < 4.0)).fillna(False).astype(int)
    data['SIRS_Score'] = temp_sirs + hr_sirs + resp_sirs + wbc_sirs
    
    return data

def train_pipeline(data_path: str = None, model_save_path: str = None):
    project_dir = Path(__file__).resolve().parent.parent
    if data_path is None:
        data_path = project_dir / 'data' / 'sepsis_data.csv'
    else:
        data_path = Path(data_path)
        
    if model_save_path is None:
        model_save_path = project_dir / 'model' / 'sepsis_model.joblib'
    else:
        model_save_path = Path(model_save_path)
        
    # Ensure data exists or generate automatically
    if not data_path.exists():
        print(f"Data file not found at {data_path}. Auto-generating realistic dataset...")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df_gen = generate_sepsis_dataset(n_samples=6000, random_seed=42)
        df_gen.to_csv(data_path, index=False)
        print(f"Generated dataset saved to {data_path}")

    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Separate features and target
    target_col = 'SepsisLabel'
    X_raw = df[RAW_FEATURES]
    y = df[target_col].astype(int)
    
    print(f"Total samples: {len(df)} | Sepsis positive cases: {y.sum()} ({y.mean()*100:.2f}%)")
    
    # Apply feature engineering
    X_engineered = engineer_features(X_raw)
    feature_cols = list(X_engineered.columns)
    
    # Stratified Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_engineered, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Handle missing values via median imputation
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    
    # Calculate scale_pos_weight to balance classes: count(negative) / count(positive)
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / max(1, pos_count)
    print(f"Applying class-imbalance weight: {scale_pos_weight:.2f}")
    
    # Configure XGBoost Classifier
    clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.04,
        scale_pos_weight=scale_pos_weight,
        subsample=0.85,
        colsample_bytree=0.85,
        gamma=1.0,
        eval_metric='logloss',
        random_state=42
    )
    
    print("Training XGBoost Classifier...")
    clf.fit(X_train_scaled, y_train)
    
    # Evaluation on holdout test set
    y_pred = clf.predict(X_test_scaled)
    y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*50)
    print("           MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}  (Critical for clinical safety)")
    print(f"F1-Score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Sepsis', 'Sepsis']))
    
    # Feature importances
    importances = clf.feature_importances_
    feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    print("\nTop 10 Clinical Risk Factor Importances:")
    for feat, imp in feat_imp[:10]:
        print(f"  {feat:<18}: {imp*100:.2f}%")
        
    # Serialize complete bundle
    model_bundle = {
        'model': clf,
        'imputer': imputer,
        'scaler': scaler,
        'raw_features': RAW_FEATURES,
        'feature_cols': feature_cols,
        'feature_importances': dict(feat_imp),
        'metrics': {
            'accuracy': round(float(acc), 4),
            'precision': round(float(prec), 4),
            'recall': round(float(rec), 4),
            'f1_score': round(float(f1), 4),
            'roc_auc': round(float(roc_auc), 4),
            'confusion_matrix': cm.tolist()
        }
    }
    
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, model_save_path)
    print(f"\nTrained model bundle successfully saved to {model_save_path}")
    return model_bundle

if __name__ == '__main__':
    train_pipeline()
