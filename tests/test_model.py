"""
test_model.py
Unit tests for Sepsis Disease Detection feature engineering,
clinical scoring formulas, and inference pipeline.
"""

import unittest
import numpy as np
import pandas as pd
from model.train import engineer_features, RAW_FEATURES
from app import analyze_vitals, predict_patient

class TestSepsisDetectionModel(unittest.TestCase):
    
    def setUp(self):
        self.sample_normal_patient = {
            'Age': 45.0, 'ICULOS': 8.0, 'HR': 72.0, 'O2Sat': 98.0, 'Temp': 36.8,
            'SBP': 120.0, 'DBP': 80.0, 'MAP': 93.3, 'Resp': 16.0, 'WBC': 6.5,
            'Platelets': 240.0, 'Creatinine': 0.9, 'Lactate': 1.0, 'Bilirubin': 0.6, 'Glucose': 95.0
        }
        
        self.sample_septic_patient = {
            'Age': 74.0, 'ICULOS': 48.0, 'HR': 125.0, 'O2Sat': 88.0, 'Temp': 39.5,
            'SBP': 80.0, 'DBP': 44.0, 'MAP': 56.0, 'Resp': 28.0, 'WBC': 21.0,
            'Platelets': 65.0, 'Creatinine': 3.1, 'Lactate': 4.8, 'Bilirubin': 2.8, 'Glucose': 195.0
        }

    def test_feature_engineering_columns(self):
        df = pd.DataFrame([self.sample_normal_patient])
        eng_df = engineer_features(df)
        
        self.assertIn('Shock_Index', eng_df.columns)
        self.assertIn('Pulse_Pressure', eng_df.columns)
        self.assertIn('Hypotension', eng_df.columns)
        self.assertIn('qSOFA_Score', eng_df.columns)
        self.assertIn('SIRS_Score', eng_df.columns)

    def test_shock_index_calculation(self):
        # Shock index = HR / SBP = 72 / 120 = 0.60
        df = pd.DataFrame([self.sample_normal_patient])
        eng_df = engineer_features(df)
        self.assertAlmostEqual(eng_df['Shock_Index'].iloc[0], 0.60, places=2)
        
        # High shock index in septic case = 125 / 80 = 1.56
        df_septic = pd.DataFrame([self.sample_septic_patient])
        eng_septic = engineer_features(df_septic)
        self.assertGreater(eng_septic['Shock_Index'].iloc[0], 0.90)

    def test_qsofa_score(self):
        # Normal patient: Resp < 22, SBP > 100, MAP >= 65 -> score = 0
        vitals_normal = analyze_vitals(self.sample_normal_patient)
        self.assertEqual(vitals_normal['qsofa_score'], 0)
        
        # Septic patient: Resp >= 22 (1), SBP <= 100 (1), MAP < 65 (1) -> score = 3
        vitals_septic = analyze_vitals(self.sample_septic_patient)
        self.assertEqual(vitals_septic['qsofa_score'], 3)

    def test_sirs_score(self):
        # Normal patient should have low SIRS
        vitals_normal = analyze_vitals(self.sample_normal_patient)
        self.assertLess(vitals_normal['sirs_score'], 2)
        
        # Septic patient should meet SIRS criteria (Temp > 38.3, HR > 90, Resp > 20, WBC > 12)
        vitals_septic = analyze_vitals(self.sample_septic_patient)
        self.assertEqual(vitals_septic['sirs_score'], 4)

    def test_predict_patient_structure(self):
        result = predict_patient(self.sample_normal_patient)
        self.assertIn('probability', result)
        self.assertIn('risk_level', result)
        self.assertIn('recommendation', result)
        self.assertIn('vitals_analysis', result)
        self.assertLess(result['probability'], 50.0)

        result_septic = predict_patient(self.sample_septic_patient)
        self.assertGreater(result_septic['probability'], 50.0)
        self.assertEqual(result_septic['risk_category'], 'danger')

if __name__ == '__main__':
    unittest.main()
