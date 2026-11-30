"""
app.py
Sepsis Disease Detection System - Flask Web Backend & REST API
Features:
- Real-time patient risk inference (XGBoost ML Pipeline + Clinical Rule Engine fallback)
- Clinical alerts (qSOFA, SIRS, Shock Index, Hypoperfusion / Lactate flags)
- Contributing feature attribution for clinical explainability
- Batch CSV patient scoring and export
- REST API for health system interoperability
"""

import os
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file, flash

app = Flask(__name__)
app.secret_key = "sepsis-detection-system-clinical-key"

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "model" / "sepsis_model.joblib"

# Global model bundle
MODEL_BUNDLE = None

def load_ml_model():
    """Attempts to load the serialized XGBoost model bundle."""
    global MODEL_BUNDLE
    if MODEL_PATH.exists():
        try:
            import joblib
            MODEL_BUNDLE = joblib.load(MODEL_PATH)
            print("Successfully loaded XGBoost Sepsis Model bundle.")
            return True
        except Exception as e:
            print(f"Warning: Failed to load model bundle ({e}). Running in clinical rules mode.")
            return False
    return False

# Initialize model if available
load_ml_model()

# Clinical thresholds based on international guidelines (Surviving Sepsis Campaign / Sepsis-3)
CLINICAL_THRESHOLDS = {
    'HR': {'name': 'Heart Rate', 'unit': 'bpm', 'low': 60, 'high': 100, 'severe_high': 110},
    'Temp': {'name': 'Temperature', 'unit': '°C', 'low': 36.0, 'high': 38.3, 'severe_high': 39.0},
    'Resp': {'name': 'Respiration Rate', 'unit': 'breaths/min', 'low': 12, 'high': 20, 'severe_high': 24},
    'SBP': {'name': 'Systolic BP', 'unit': 'mmHg', 'low': 90, 'high': 140, 'severe_low': 85},
    'MAP': {'name': 'Mean Arterial Pressure', 'unit': 'mmHg', 'low': 65, 'high': 105, 'severe_low': 60},
    'O2Sat': {'name': 'Oxygen Saturation', 'unit': '%', 'low': 92, 'high': 100, 'severe_low': 88},
    'WBC': {'name': 'White Blood Cells', 'unit': '10³/µL', 'low': 4.0, 'high': 12.0, 'severe_high': 15.0},
    'Platelets': {'name': 'Platelets', 'unit': '10³/µL', 'low': 100, 'high': 450, 'severe_low': 80},
    'Creatinine': {'name': 'Creatinine', 'unit': 'mg/dL', 'low': 0.6, 'high': 1.4, 'severe_high': 2.0},
    'Lactate': {'name': 'Serum Lactate', 'unit': 'mmol/L', 'low': 0.5, 'high': 2.0, 'severe_high': 4.0},
    'Glucose': {'name': 'Blood Glucose', 'unit': 'mg/dL', 'low': 70, 'high': 140, 'severe_high': 200},
}

SAMPLE_PRESETS = {
    'normal': {
        'Age': 45, 'ICULOS': 8, 'HR': 74, 'O2Sat': 98.5, 'Temp': 36.8,
        'SBP': 124, 'DBP': 78, 'MAP': 93, 'Resp': 15, 'WBC': 6.8,
        'Platelets': 240, 'Creatinine': 0.9, 'Lactate': 1.1, 'Bilirubin': 0.6, 'Glucose': 98
    },
    'borderline': {
        'Age': 64, 'ICULOS': 28, 'HR': 94, 'O2Sat': 94.0, 'Temp': 38.1,
        'SBP': 104, 'DBP': 66, 'MAP': 78, 'Resp': 21, 'WBC': 12.8,
        'Platelets': 165, 'Creatinine': 1.5, 'Lactate': 2.1, 'Bilirubin': 1.1, 'Glucose': 145
    },
    'sepsis': {
        'Age': 72, 'ICULOS': 48, 'HR': 122, 'O2Sat': 89.0, 'Temp': 39.4,
        'SBP': 82, 'DBP': 46, 'MAP': 58, 'Resp': 28, 'WBC': 19.5,
        'Platelets': 75, 'Creatinine': 2.9, 'Lactate': 4.6, 'Bilirubin': 2.6, 'Glucose': 192
    }
}

def analyze_vitals(patient: dict):
    """Generates clinical flags and rule-based diagnostic scores."""
    alerts = []
    
    hr = float(patient.get('HR', 80))
    sbp = float(patient.get('SBP', 120))
    dbp = float(patient.get('DBP', 80))
    map_val = float(patient.get('MAP', (sbp + 2 * dbp) / 3))
    resp = float(patient.get('Resp', 16))
    temp = float(patient.get('Temp', 37.0))
    wbc = float(patient.get('WBC', 7.5))
    lactate = float(patient.get('Lactate', 1.0))
    creatinine = float(patient.get('Creatinine', 1.0))
    platelets = float(patient.get('Platelets', 250))
    o2sat = float(patient.get('O2Sat', 98))
    
    # Shock Index
    safe_sbp = max(10.0, sbp)
    shock_index = round(hr / safe_sbp, 2)
    pulse_pressure = round(sbp - dbp, 1)
    
    # qSOFA: Resp >= 22 (1), SBP <= 100 (1), MAP < 65 (1)
    qsofa = int(resp >= 22) + int(sbp <= 100) + int(map_val < 65)
    
    # SIRS: Temp > 38.3 or < 36, HR > 90, Resp > 20, WBC > 12 or < 4
    sirs = int(temp > 38.3 or temp < 36.0) + int(hr > 90) + int(resp > 20) + int(wbc > 12.0 or wbc < 4.0)
    
    # Generate actionable alerts
    if lactate >= 4.0:
        alerts.append({'type': 'danger', 'title': 'Severe Hyperlactatemia', 'msg': f'Lactate is {lactate} mmol/L (>= 4.0), signaling profound cellular hypoxia and septic shock risk.'})
    elif lactate >= 2.0:
        alerts.append({'type': 'warning', 'title': 'Elevated Lactate', 'msg': f'Lactate is {lactate} mmol/L (>= 2.0), indicating potential tissue hypoperfusion.'})
        
    if shock_index >= 0.9:
        alerts.append({'type': 'danger', 'title': 'High Shock Index', 'msg': f'Shock Index is {shock_index} (>= 0.9), highly indicative of circulatory collapse.'})
    elif shock_index >= 0.7:
        alerts.append({'type': 'warning', 'title': 'Borderline Shock Index', 'msg': f'Shock Index is {shock_index} (normal: 0.5-0.7).'})
        
    if map_val < 65:
        alerts.append({'type': 'danger', 'title': 'Refractory Hypotension', 'msg': f'MAP is {map_val} mmHg (< 65 mmHg target), organ perfusion compromised.'})
        
    if qsofa >= 2:
        alerts.append({'type': 'danger', 'title': 'High qSOFA Score', 'msg': f'qSOFA score is {qsofa}/3. Strong warning for sepsis mortality.'})
        
    if sirs >= 2:
        alerts.append({'type': 'warning', 'title': 'SIRS Criteria Met', 'msg': f'SIRS score is {sirs}/4, meeting systemic inflammation criteria.'})
        
    if platelets < 100:
        alerts.append({'type': 'warning', 'title': 'Thrombocytopenia', 'msg': f'Platelet count is {platelets} (10³/µL), possible disseminated intravascular coagulation (DIC).'})

    if creatinine >= 2.0:
        alerts.append({'type': 'danger', 'title': 'Acute Kidney Injury (AKI)', 'msg': f'Creatinine is {creatinine} mg/dL, indicating acute renal impairment.'})

    if o2sat < 90:
        alerts.append({'type': 'danger', 'title': 'Severe Hypoxemia', 'msg': f'SpO2 is {o2sat}%, supplemental oxygen or ventilation may be required.'})

    return {
        'shock_index': shock_index,
        'pulse_pressure': pulse_pressure,
        'qsofa_score': qsofa,
        'sirs_score': sirs,
        'hypotension': int(map_val < 65),
        'alerts': alerts
    }

def predict_patient(patient_dict: dict):
    """Performs inference using trained XGBoost pipeline, or clinical scoring fallback."""
    vitals_analysis = analyze_vitals(patient_dict)
    
    # Clean and cast inputs
    processed_inputs = {}
    for key, val in patient_dict.items():
        try:
            processed_inputs[key] = float(val) if val not in [None, ''] else np.nan
        except (ValueError, TypeError):
            processed_inputs[key] = np.nan
            
    # Calculate MAP if missing
    if np.isnan(processed_inputs.get('MAP', np.nan)) and not np.isnan(processed_inputs.get('SBP', np.nan)) and not np.isnan(processed_inputs.get('DBP', np.nan)):
        processed_inputs['MAP'] = (processed_inputs['SBP'] + 2 * processed_inputs['DBP']) / 3.0

    global MODEL_BUNDLE
    if MODEL_BUNDLE is None:
        load_ml_model()

    probability = 0.0
    model_source = "Clinical Heuristic Engine"
    top_factors = []

    if MODEL_BUNDLE is not None:
        try:
            from model.train import engineer_features, RAW_FEATURES
            input_df = pd.DataFrame([processed_inputs])
            # Ensure all expected raw features exist
            for col in RAW_FEATURES:
                if col not in input_df.columns:
                    input_df[col] = np.nan
            
            engineered_df = engineer_features(input_df[RAW_FEATURES])
            feature_cols = MODEL_BUNDLE['feature_cols']
            
            # Align columns
            X = engineered_df[feature_cols]
            X_imp = MODEL_BUNDLE['imputer'].transform(X)
            X_scaled = MODEL_BUNDLE['scaler'].transform(X_imp)
            
            prob = float(MODEL_BUNDLE['model'].predict_proba(X_scaled)[0, 1])
            probability = prob
            model_source = "XGBoost Classifier (Trained Model)"
            
            # Compute top contributing features
            feat_imps = MODEL_BUNDLE.get('feature_importances', {})
            for feat, weight in list(feat_imps.items())[:5]:
                val = engineered_df.iloc[0].get(feat, 'N/A')
                top_factors.append({
                    'feature': feat,
                    'value': round(float(val), 2) if isinstance(val, (int, float)) else val,
                    'importance': f"{weight*100:.1f}%"
                })
        except Exception as e:
            print(f"Error running ML model inference: {e}")
            probability = None

    # Fallback clinical rule weighting if ML model not available or errored
    if probability is None or MODEL_BUNDLE is None:
        qsofa = vitals_analysis['qsofa_score']
        sirs = vitals_analysis['sirs_score']
        si = vitals_analysis['shock_index']
        lactate = processed_inputs.get('Lactate', 1.0)
        
        # Clinical composite score 0 to 1
        score = (
            (qsofa / 3.0) * 0.35 +
            (sirs / 4.0) * 0.25 +
            (min(1.5, max(0.4, si) - 0.4) / 1.1) * 0.20 +
            (min(5.0, max(0.5, lactate) - 0.5) / 4.5) * 0.20
        )
        probability = round(float(min(0.98, max(0.02, score))), 3)
        model_source = "Clinical Rule Engine (qSOFA / SIRS / Shock Index)"
        top_factors = [
            {'feature': 'qSOFA Score', 'value': qsofa, 'importance': '35%'},
            {'feature': 'SIRS Score', 'value': sirs, 'importance': '25%'},
            {'feature': 'Shock Index', 'value': si, 'importance': '20%'},
            {'feature': 'Serum Lactate', 'value': lactate, 'importance': '20%'}
        ]

    # Clinical Risk Category classification
    if probability >= 0.65:
        risk_level = "High Risk (Critical Sepsis / Septic Shock Alert)"
        risk_category = "danger"
        recommendation = "Immediate clinical intervention: Activate Sepsis Protocol, draw blood cultures, administer broad-spectrum IV antibiotics, fluid resuscitation (30 mL/kg crystalloid), and continuous ICU monitoring."
    elif probability >= 0.35:
        risk_level = "Moderate Risk (Possible Sepsis - High Vigilance)"
        risk_category = "warning"
        recommendation = "Closely monitor patient. Re-evaluate vitals and lab markers (Lactate, WBC, Blood Gases) within 1-2 hours. Evaluate potential infection source."
    else:
        risk_level = "Low Risk (Normal / Hemodynamically Stable)"
        risk_category = "success"
        recommendation = "Patient currently demonstrates low clinical sepsis probability. Continue routine standard-of-care vital checks."

    return {
        'probability': round(probability * 100, 1),
        'probability_raw': probability,
        'risk_level': risk_level,
        'risk_category': risk_category,
        'recommendation': recommendation,
        'vitals_analysis': vitals_analysis,
        'top_factors': top_factors,
        'model_source': model_source,
        'patient_data': processed_inputs
    }

# ----------------- FLASK ROUTES -----------------

@app.route('/', methods=['GET'])
def index():
    model_loaded = (MODEL_BUNDLE is not None)
    metrics = MODEL_BUNDLE.get('metrics', {}) if model_loaded else None
    return render_template(
        'index.html',
        model_loaded=model_loaded,
        metrics=metrics,
        result=None,
        patient=SAMPLE_PRESETS['borderline'],
        presets=SAMPLE_PRESETS,
        thresholds=CLINICAL_THRESHOLDS
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        patient_data = {key: request.form.get(key, '') for key in request.form}
        result = predict_patient(patient_data)
        model_loaded = (MODEL_BUNDLE is not None)
        metrics = MODEL_BUNDLE.get('metrics', {}) if model_loaded else None
        
        return render_template(
            'index.html',
            model_loaded=model_loaded,
            metrics=metrics,
            result=result,
            patient=result['patient_data'],
            presets=SAMPLE_PRESETS,
            thresholds=CLINICAL_THRESHOLDS
        )
    except Exception as e:
        flash(f"Error processing prediction: {str(e)}", "danger")
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for programmatic inference."""
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({'error': 'No input data provided'}), 400
        
        res = predict_patient(data)
        return jsonify({
            'status': 'success',
            'sepsis_probability_pct': res['probability'],
            'risk_level': res['risk_level'],
            'risk_category': res['risk_category'],
            'recommendation': res['recommendation'],
            'clinical_scores': {
                'shock_index': res['vitals_analysis']['shock_index'],
                'pulse_pressure': res['vitals_analysis']['pulse_pressure'],
                'qsofa_score': res['vitals_analysis']['qsofa_score'],
                'sirs_score': res['vitals_analysis']['sirs_score']
            },
            'alerts': res['vitals_analysis']['alerts'],
            'top_risk_factors': res['top_factors'],
            'model_source': res['model_source']
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/sample/<preset_type>', methods=['GET'])
def api_sample(preset_type):
    """Returns sample patient presets."""
    if preset_type in SAMPLE_PRESETS:
        return jsonify({'status': 'success', 'data': SAMPLE_PRESETS[preset_type]})
    return jsonify({'status': 'error', 'message': f'Unknown preset: {preset_type}'}), 404

@app.route('/batch', methods=['GET', 'POST'])
def batch():
    """Batch CSV evaluation page."""
    if request.method == 'GET':
        return render_template('batch.html', results=None)
        
    if 'file' not in request.files:
        flash("No file uploaded.", "warning")
        return redirect(request.url)
        
    file = request.files['file']
    if file.filename == '':
        flash("No file selected.", "warning")
        return redirect(request.url)
        
    try:
        df = pd.read_csv(file)
        results_list = []
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            pred = predict_patient(row_dict)
            res_row = {
                'Age': row_dict.get('Age', '-'),
                'HR': row_dict.get('HR', '-'),
                'Temp': row_dict.get('Temp', '-'),
                'Resp': row_dict.get('Resp', '-'),
                'MAP': row_dict.get('MAP', '-'),
                'Lactate': row_dict.get('Lactate', '-'),
                'WBC': row_dict.get('WBC', '-'),
                'Sepsis_Probability': f"{pred['probability']}%",
                'Risk_Level': pred['risk_level'],
                'Risk_Category': pred['risk_category'],
                'qSOFA': pred['vitals_analysis']['qsofa_score'],
                'Shock_Index': pred['vitals_analysis']['shock_index']
            }
            results_list.append(res_row)
            
        summary = {
            'total_patients': len(results_list),
            'high_risk_count': sum(1 for r in results_list if r['Risk_Category'] == 'danger'),
            'moderate_risk_count': sum(1 for r in results_list if r['Risk_Category'] == 'warning'),
            'low_risk_count': sum(1 for r in results_list if r['Risk_Category'] == 'success')
        }
        
        return render_template('batch.html', results=results_list, summary=summary)
    except Exception as e:
        flash(f"Error parsing batch CSV: {str(e)}", "danger")
        return redirect(request.url)

@app.route('/about', methods=['GET'])
def about():
    model_loaded = (MODEL_BUNDLE is not None)
    metrics = MODEL_BUNDLE.get('metrics', {}) if model_loaded else None
    return render_template('about.html', model_loaded=model_loaded, metrics=metrics)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n=======================================================")
    print(f" Sepsis Disease Detection System - Clinical Dashboard ")
    print(f" Running at http://127.0.0.1:{port}/")
    print(f"=======================================================\n")
    app.run(host='0.0.0.0', port=port, debug=True)
