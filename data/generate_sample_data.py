"""
generate_sample_data.py
Synthesizes a clinically realistic dataset for Sepsis Disease Detection based on
vital signs and laboratory measurements matching PhysioNet Challenge 2019 distributions
and Sepsis-3 (qSOFA / SIRS) criteria.
"""

import numpy as np
import pandas as pd
from pathlib import Path

def generate_sepsis_dataset(n_samples: int = 5000, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    
    # Base prevalence: ~12% sepsis incidence (standard ICU clinical prevalence)
    is_septic = np.random.binomial(1, 0.12, n_samples)
    
    # 1. Demographics
    age = np.random.normal(loc=58, scale=16, size=n_samples).clip(18, 92).round(0)
    # ICU length of stay (hours)
    iculos = np.random.exponential(scale=36, size=n_samples).clip(2, 240).round(1)
    
    # 2. Vital Signs (correlating with sepsis status)
    # Heart Rate (HR): normal ~78, sepsis ~108 (tachycardia)
    hr = np.where(
        is_septic == 1,
        np.random.normal(108, 18, n_samples),
        np.random.normal(78, 12, n_samples)
    ).clip(45, 175).round(1)
    
    # Oxygen Saturation (O2Sat): normal ~98, sepsis ~92 (hypoxemia)
    o2sat = np.where(
        is_septic == 1,
        np.random.normal(92, 4.5, n_samples),
        np.random.normal(97.5, 1.8, n_samples)
    ).clip(75, 100).round(1)
    
    # Body Temperature (°C): normal ~36.9, sepsis bimodal (fever >38.5 or hypothermia <36)
    temp_noise = np.random.choice([1.8, -1.2], size=n_samples, p=[0.75, 0.25])
    temp = np.where(
        is_septic == 1,
        np.random.normal(37.0, 0.5, n_samples) + temp_noise,
        np.random.normal(36.8, 0.4, n_samples)
    ).clip(34.5, 41.5).round(2)
    
    # Systolic Blood Pressure (SBP): normal ~122, sepsis ~92 (hypotension)
    sbp = np.where(
        is_septic == 1,
        np.random.normal(92, 16, n_samples),
        np.random.normal(122, 14, n_samples)
    ).clip(55, 195).round(1)
    
    # Diastolic Blood Pressure (DBP): normal ~75, sepsis ~54
    dbp = np.where(
        is_septic == 1,
        np.random.normal(54, 11, n_samples),
        np.random.normal(75, 10, n_samples)
    ).clip(35, 115).round(1)
    
    # Mean Arterial Pressure (MAP) = (SBP + 2*DBP)/3 + small noise
    map_press = ((sbp + 2 * dbp) / 3.0 + np.random.normal(0, 1.5, n_samples)).clip(40, 140).round(1)
    
    # Respiration Rate (Resp): normal ~16, sepsis ~26 (tachypnea)
    resp = np.where(
        is_septic == 1,
        np.random.normal(26, 5, n_samples),
        np.random.normal(16, 3, n_samples)
    ).clip(8, 48).round(1)
    
    # 3. Laboratory Values
    # White Blood Cell count (WBC, 10^3/uL): normal 4.5-11, sepsis >15 or <3.5
    wbc_septic = np.random.choice([17.5, 3.2], size=n_samples, p=[0.85, 0.15]) + np.random.normal(0, 3, n_samples)
    wbc = np.where(
        is_septic == 1,
        wbc_septic,
        np.random.normal(7.5, 1.8, n_samples)
    ).clip(1.0, 45.0).round(1)
    
    # Platelets (10^3/uL): normal ~250, sepsis ~110 (thrombocytopenia)
    platelets = np.where(
        is_septic == 1,
        np.random.normal(110, 45, n_samples),
        np.random.normal(250, 55, n_samples)
    ).clip(15, 600).round(0)
    
    # Creatinine (mg/dL): normal ~0.9, sepsis ~2.4 (kidney injury)
    creatinine = np.where(
        is_septic == 1,
        np.random.exponential(1.5, n_samples) + 0.9,
        np.random.normal(0.95, 0.25, n_samples)
    ).clip(0.4, 9.5).round(2)
    
    # Lactate (mmol/L): normal ~1.1, sepsis ~3.8 (tissue hypoperfusion / anaerobic metabolism)
    lactate = np.where(
        is_septic == 1,
        np.random.exponential(2.2, n_samples) + 1.8,
        np.random.normal(1.15, 0.35, n_samples)
    ).clip(0.4, 15.0).round(2)
    
    # Bilirubin (mg/dL): normal ~0.6, sepsis ~2.1 (liver dysfunction)
    bilirubin = np.where(
        is_septic == 1,
        np.random.exponential(1.2, n_samples) + 0.7,
        np.random.normal(0.65, 0.25, n_samples)
    ).clip(0.1, 12.0).round(2)
    
    # Blood Glucose (mg/dL): normal ~105, sepsis ~165 (stress hyperglycemia)
    glucose = np.where(
        is_septic == 1,
        np.random.normal(165, 45, n_samples),
        np.random.normal(105, 20, n_samples)
    ).clip(45, 450).round(1)
    
    # Simulate realistic missingness (clinical datasets frequently miss lab tests)
    df = pd.DataFrame({
        'Age': age,
        'ICULOS': iculos,
        'HR': hr,
        'O2Sat': o2sat,
        'Temp': temp,
        'SBP': sbp,
        'DBP': dbp,
        'MAP': map_press,
        'Resp': resp,
        'WBC': wbc,
        'Platelets': platelets,
        'Creatinine': creatinine,
        'Lactate': lactate,
        'Bilirubin': bilirubin,
        'Glucose': glucose,
        'SepsisLabel': is_septic
    })
    
    # Inject 5-15% missing values in sporadic lab tests (Lactate, Bilirubin, Platelets)
    for col in ['Lactate', 'Bilirubin', 'Platelets', 'Creatinine']:
        mask = np.random.rand(n_samples) < 0.08
        df.loc[mask, col] = np.nan
        
    return df

if __name__ == '__main__':
    out_dir = Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'sepsis_data.csv'
    
    print(f"Generating synthetic clinical sepsis dataset ({csv_path})...")
    df = generate_sepsis_dataset(n_samples=6000, random_seed=42)
    df.to_csv(csv_path, index=False)
    
    print(f"Dataset successfully created with {len(df)} records.")
    print(f"Sepsis prevalence: {df['SepsisLabel'].mean() * 100:.2f}%")
    print(f"Missing values per column:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
