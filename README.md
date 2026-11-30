# Sepsis Disease Detection System 🏥⚡
> **AI-Powered Clinical Decision Support for Early Sepsis Detection and Patient Triage**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![Flask](https://img.shields.io/badge/Framework-Flask-black.svg)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-yellowgreen.svg)
![Status](https://img.shields.io/badge/Deployment-Ready-success.svg)

---

## 📌 Project Overview
Sepsis is a medical emergency caused by a dysregulated systemic host response to infection, rapidly leading to tissue damage, multi-organ failure, and septic shock. Every hour of delayed antibiotic intervention is associated with an **~7.6% increase in mortality**.

The **Sepsis Disease Detection System** is an end-to-end Machine Learning healthcare platform that analyzes patient physiological vital signs and laboratory biomarkers to identify early sepsis risk. It provides bedside clinical risk scoring, automated **qSOFA / SIRS / Shock Index** calculations, actionable care bundle recommendations (Surviving Sepsis Campaign), and a REST API for EHR interoperability.

---

## 🛠️ Tech Stack
- **Programming Language:** Python 3.9+
- **Data Preprocessing & Analysis:** Pandas, NumPy
- **Machine Learning & Pipeline:** Scikit-Learn (`SimpleImputer`, `StandardScaler`, `train_test_split`), XGBoost (`XGBClassifier`)
- **Backend & Web Framework:** Flask, Jinja2 Templates, Joblib
- **Frontend & Visualization:** HTML5, CSS3, JavaScript, Bootstrap 5, FontAwesome

---

## 📁 Project Directory Structure
```
sepsis/
├── data/
│   ├── generate_sample_data.py   # Clinical data synthesizer based on PhysioNet CinC 2019 distributions
│   └── sepsis_data.csv           # Generated 6,000-record clinical dataset (auto-generated)
├── model/
│   ├── train.py                  # End-to-end preprocessing, feature engineering & XGBoost training pipeline
│   └── sepsis_model.joblib       # Serialized model pipeline bundle (imputer, scaler, XGBoost, metadata)
├── templates/
│   ├── base.html                 # Main clinical layout with navigation and status badge
│   ├── index.html                # Interactive patient assessment dashboard with 1-click presets
│   ├── batch.html                # Batch patient CSV upload and cohort triage view
│   └── about.html                # Model metrics, architecture breakdown & clinical guideline references
├── static/
│   ├── css/
│   │   └── style.css             # Modern clinical UI theme styling
│   └── js/
│       └── app.js                # Dynamic presets, live Shock Index and MAP calculations
├── app.py                        # Flask server with web routes & /api/predict REST endpoint
├── requirements.txt              # Project Python dependencies
└── README.md                     # Comprehensive project documentation
```

---

## 🔬 Clinical Parameters & Feature Engineering

### 1. Monitored Clinical Parameters
- **Demographics:** Age, ICU Length of Stay (ICULOS in hours)
- **Physiological Vitals:** Heart Rate (HR), Oxygen Saturation (O2Sat), Temperature (Temp), Systolic Blood Pressure (SBP), Diastolic Blood Pressure (DBP), Mean Arterial Pressure (MAP), Respiration Rate (Resp)
- **Laboratory Biomarkers:** White Blood Cells (WBC), Platelets, Creatinine, Serum Lactate, Total Bilirubin, Blood Glucose

### 2. Derived Diagnostic Scores & Features
- **Shock Index ($SI$):** $\text{Shock Index} = \frac{\text{Heart Rate}}{\text{Systolic BP}}$ (Normal: $0.5 - 0.7$; Critical shock threshold: $\ge 0.9$)
- **Quick SOFA ($qSOFA$):** 1 point each for $\text{Resp} \ge 22$, $\text{SBP} \le 100\text{ mmHg}$, and $\text{MAP} < 65\text{ mmHg}$ (Scores $\ge 2$ flag severe sepsis risk)
- **SIRS Criteria:** Systemic Inflammatory Response Syndrome score ($0 - 4$)
- **Mean Arterial Pressure ($MAP$):** $\text{MAP} = \frac{\text{SBP} + 2 \times \text{DBP}}{3}$ (Target $\ge 65\text{ mmHg}$)

---

## 🚀 Getting Started & Execution Guide

### Step 1: Open Terminal in Project Directory
```bash
cd c:\Users\Shakt\OneDrive\Desktop\sepsis
```

### Step 2: Create and Activate Virtual Environment (Recommended)
```bash
# On Windows:
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the XGBoost Machine Learning Model
Run the model training pipeline. If the dataset does not yet exist, it will automatically generate a realistic 6,000-patient clinical dataset (`data/sepsis_data.csv`), execute feature engineering, apply median imputation, balance classes, train XGBoost, and save the model bundle:
```bash
python model/train.py
```
*Expected Output:*
- Stratified holdout evaluation (ROC-AUC ~0.94+, high recall for critical care safety)
- Feature importance ranking (Lactate, Shock Index, qSOFA, Temp, MAP)
- Model saved to `model/sepsis_model.joblib`

### Step 5: Start the Flask Web Dashboard
```bash
python app.py
```
Open your browser and navigate to:
👉 **`http://127.0.0.1:5000/`**

---

## 💻 Web Dashboard & Features

1. **Instant 1-Click Patient Presets:**
   - **Stable (Healthy):** Normal vitals, normal lactate $\rightarrow$ Low Risk (<15%)
   - **Borderline:** Mild tachycardia, elevated temp, borderline lactate $\rightarrow$ Moderate Risk (~45-55%)
   - **Severe Sepsis:** Hypothermic/Fever, tachycardia, hypotension, high lactate ($>4.0\text{ mmol/L}$) $\rightarrow$ High Risk (>85%)
2. **Real-Time Client Calculations:**
   - Auto-computes Mean Arterial Pressure ($MAP$) and Shock Index as you type.
3. **Clinical Action Alerts:**
   - Surviving Sepsis Campaign 1-Hour Care Bundle triggers for high-risk patients (blood cultures, broad-spectrum IV antimicrobials, $30\text{ mL/kg}$ IV crystalloids).
4. **Batch Cohort Evaluation:**
   - Upload CSV spreadsheets of ICU wards to triage entire patient cohorts at once.

---

## 🔌 REST API Usage

You can query the prediction engine programmatically from any client or hospital system.

### Endpoint: `POST /api/predict`
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 68,
    "ICULOS": 24,
    "HR": 118,
    "O2Sat": 90.5,
    "Temp": 39.2,
    "SBP": 84,
    "DBP": 50,
    "Resp": 26,
    "WBC": 18.5,
    "Platelets": 80,
    "Creatinine": 2.4,
    "Lactate": 4.2
  }'
```

### Sample JSON Response:
```json
{
  "status": "success",
  "sepsis_probability_pct": 89.2,
  "risk_level": "High Risk (Critical Sepsis / Septic Shock Alert)",
  "risk_category": "danger",
  "clinical_scores": {
    "shock_index": 1.4,
    "qsofa_score": 3,
    "sirs_score": 4
  },
  "alerts": [
    {
      "type": "danger",
      "title": "Severe Hyperlactatemia",
      "msg": "Lactate is 4.2 mmol/L (>= 4.0), signaling profound cellular hypoxia."
    }
  ],
  "recommendation": "Immediate clinical intervention: Activate Sepsis Protocol, draw blood cultures, administer broad-spectrum IV antibiotics...",
  "model_source": "XGBoost Classifier (Trained Model)"
}
```

---

## 📄 License & Attribution
Developed for educational, research, and clinical decision support demonstration. Built based on guidelines from the **Surviving Sepsis Campaign** and **Sepsis-3 Consensus Definitions**.
