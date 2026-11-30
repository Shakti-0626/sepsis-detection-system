"""
test_app.py
Integration tests for Flask application routes, REST API endpoints,
and batch CSV prediction pipeline.
"""

import unittest
import json
import io
from app import app

class TestSepsisFlaskAPI(unittest.TestCase):

    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_home_page_status(self):
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'SepsisGuard', response.data)
        self.assertIn(b'Patient Clinical Parameters', response.data)

    def test_about_page_status(self):
        response = self.app.get('/about')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Machine Learning & Clinical CDS Architecture', response.data)

    def test_batch_page_status(self):
        response = self.app.get('/batch')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Batch Cohort Evaluation', response.data)

    def test_api_sample_preset(self):
        response = self.app.get('/api/sample/normal')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertIn('HR', data['data'])

    def test_api_predict_endpoint(self):
        payload = {
            'Age': 70,
            'ICULOS': 36,
            'HR': 118,
            'O2Sat': 89.5,
            'Temp': 39.2,
            'SBP': 85,
            'DBP': 50,
            'Resp': 26,
            'WBC': 18.5,
            'Platelets': 85,
            'Creatinine': 2.4,
            'Lactate': 4.2
        }
        response = self.app.post(
            '/api/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertIn('sepsis_probability_pct', data)
        self.assertIn('risk_level', data)
        self.assertIn('clinical_scores', data)
        self.assertEqual(data['risk_category'], 'danger')

    def test_form_predict_route(self):
        form_data = {
            'Age': '50',
            'ICULOS': '12',
            'HR': '76',
            'O2Sat': '98',
            'Temp': '36.9',
            'SBP': '122',
            'DBP': '78',
            'MAP': '92.6',
            'Resp': '16',
            'WBC': '7.0',
            'Platelets': '240',
            'Creatinine': '0.9',
            'Lactate': '1.0',
            'Bilirubin': '0.7',
            'Glucose': '100'
        }
        response = self.app.post('/predict', data=form_data, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Calculated Sepsis Probability', response.data)

if __name__ == '__main__':
    unittest.main()
