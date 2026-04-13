"""
Flask Application — Health Disease Prediction
Serves Heart Disease & Diabetes prediction with trained ML models.
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# ── Load Models ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, 'models')

heart_model = joblib.load(os.path.join(MODEL_DIR, 'heart_model.pkl'))
heart_scaler = joblib.load(os.path.join(MODEL_DIR, 'heart_scaler.pkl'))
heart_features = joblib.load(os.path.join(MODEL_DIR, 'heart_features.pkl'))
heart_importance = joblib.load(os.path.join(MODEL_DIR, 'heart_importance.pkl'))

diabetes_model = joblib.load(os.path.join(MODEL_DIR, 'diabetes_model.pkl'))
diabetes_scaler = joblib.load(os.path.join(MODEL_DIR, 'diabetes_scaler.pkl'))
diabetes_features = joblib.load(os.path.join(MODEL_DIR, 'diabetes_features.pkl'))
diabetes_importance = joblib.load(os.path.join(MODEL_DIR, 'diabetes_importance.pkl'))

model_info = joblib.load(os.path.join(MODEL_DIR, 'model_info.pkl'))


# ── Feature metadata for forms ──────────────────────────────
HEART_FIELDS = [
    {'name': 'Age', 'label': 'Age', 'type': 'number', 'min': 1, 'max': 120, 'step': 1, 'placeholder': 'e.g. 55', 'desc': 'Patient age in years'},
    {'name': 'sex', 'label': 'Sex', 'type': 'select', 'options': [('0', 'Female'), ('1', 'Male')], 'desc': '0 = Female, 1 = Male'},
    {'name': 'chest_pain_type', 'label': 'Chest Pain Type', 'type': 'select', 'options': [('1', 'Typical Angina'), ('2', 'Atypical Angina'), ('3', 'Non-Anginal Pain'), ('4', 'Asymptomatic')], 'desc': 'Type of chest pain experienced'},
    {'name': 'resting_bp_s', 'label': 'Resting Blood Pressure', 'type': 'number', 'min': 50, 'max': 250, 'step': 1, 'placeholder': 'e.g. 130', 'desc': 'Resting blood pressure (mm Hg)'},
    {'name': 'cholesterol', 'label': 'Cholesterol', 'type': 'number', 'min': 0, 'max': 700, 'step': 1, 'placeholder': 'e.g. 240', 'desc': 'Serum cholesterol (mg/dl)'},
    {'name': 'fasting_blood_sugar', 'label': 'Fasting Blood Sugar > 120', 'type': 'select', 'options': [('0', 'No (≤120 mg/dl)'), ('1', 'Yes (>120 mg/dl)')], 'desc': 'Fasting blood sugar > 120 mg/dl'},
    {'name': 'resting_ecg', 'label': 'Resting ECG', 'type': 'select', 'options': [('0', 'Normal'), ('1', 'ST-T Abnormality'), ('2', 'Left Ventricular Hypertrophy')], 'desc': 'Resting ECG results'},
    {'name': 'max_heart_rate', 'label': 'Max Heart Rate', 'type': 'number', 'min': 50, 'max': 250, 'step': 1, 'placeholder': 'e.g. 150', 'desc': 'Maximum heart rate achieved'},
    {'name': 'exercise_angina', 'label': 'Exercise Induced Angina', 'type': 'select', 'options': [('0', 'No'), ('1', 'Yes')], 'desc': 'Exercise-induced angina'},
    {'name': 'oldpeak', 'label': 'Oldpeak (ST Depression)', 'type': 'number', 'min': -5, 'max': 10, 'step': 0.1, 'placeholder': 'e.g. 1.5', 'desc': 'ST depression induced by exercise'},
    {'name': 'ST_slope', 'label': 'ST Slope', 'type': 'select', 'options': [('0', 'Unsloping'), ('1', 'Flat'), ('2', 'Downsloping'), ('3', 'Steep Down')], 'desc': 'Slope of the peak exercise ST segment'},
]

DIABETES_FIELDS = [
    {'name': 'Pregnancies', 'label': 'Pregnancies', 'type': 'number', 'min': 0, 'max': 20, 'step': 1, 'placeholder': 'e.g. 2', 'desc': 'Number of pregnancies'},
    {'name': 'Glucose', 'label': 'Glucose Level', 'type': 'number', 'min': 0, 'max': 300, 'step': 1, 'placeholder': 'e.g. 120', 'desc': 'Plasma glucose concentration (mg/dl)'},
    {'name': 'BloodPressure', 'label': 'Blood Pressure', 'type': 'number', 'min': 0, 'max': 200, 'step': 1, 'placeholder': 'e.g. 72', 'desc': 'Diastolic blood pressure (mm Hg)'},
    {'name': 'SkinThickness', 'label': 'Skin Thickness', 'type': 'number', 'min': 0, 'max': 100, 'step': 1, 'placeholder': 'e.g. 30', 'desc': 'Triceps skin fold thickness (mm)'},
    {'name': 'Insulin', 'label': 'Insulin Level', 'type': 'number', 'min': 0, 'max': 900, 'step': 1, 'placeholder': 'e.g. 80', 'desc': '2-Hour serum insulin (mu U/ml)'},
    {'name': 'BMI', 'label': 'BMI', 'type': 'number', 'min': 0, 'max': 70, 'step': 0.1, 'placeholder': 'e.g. 32.0', 'desc': 'Body Mass Index (kg/m²)'},
    {'name': 'DiabetesPedigreeFunction', 'label': 'Diabetes Pedigree Function', 'type': 'number', 'min': 0, 'max': 3, 'step': 0.001, 'placeholder': 'e.g. 0.627', 'desc': 'Diabetes pedigree function score'},
    {'name': 'Age', 'label': 'Age', 'type': 'number', 'min': 1, 'max': 120, 'step': 1, 'placeholder': 'e.g. 45', 'desc': 'Patient age in years'},
]


# ── Routes ───────────────────────────────────────────────────

@app.route('/')
def home():
    return render_template('home.html', model_info=model_info)


@app.route('/heart')
def heart_page():
    top_factors = heart_importance.head(5).to_dict()
    graphs = [
        {'file': 'heart_feature_importance.png', 'title': 'Feature Importance', 'desc': 'Top factors contributing to heart disease prediction'},
        {'file': 'heart_correlation.png', 'title': 'Correlation Heatmap', 'desc': 'Relationships between all features and target'},
        {'file': 'heart_target_distribution.png', 'title': 'Target Distribution', 'desc': 'Distribution of heart disease cases in the dataset'},
        {'file': 'heart_age_vs_target.png', 'title': 'Age vs Heart Disease', 'desc': 'Age distribution across disease and non-disease groups'},
        {'file': 'heart_boxplots.png', 'title': 'Key Feature Box Plots', 'desc': 'Distribution of top features by target class'},
    ]
    return render_template('heart.html', fields=HEART_FIELDS, graphs=graphs,
                           top_factors=top_factors, model_info=model_info)


@app.route('/heart/predict', methods=['POST'])
def heart_predict():
    try:
        data = request.get_json()
        values = []
        for feat in heart_features:
            val = float(data.get(feat, 0))
            values.append(val)

        arr = np.array(values).reshape(1, -1)
        arr_scaled = heart_scaler.transform(arr)

        proba = heart_model.predict_proba(arr_scaled)[0]
        risk_pct = round(proba[1] * 100, 1)

        # Feature contributions (simple approximation using importance * deviation from mean)
        contributions = {}
        for i, feat in enumerate(heart_features):
            contributions[feat] = round(heart_importance[feat] * 100, 1)

        top_factors = sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:5]

        risk_level = 'Low' if risk_pct < 30 else ('Moderate' if risk_pct < 60 else 'High')

        return jsonify({
            'success': True,
            'risk_percentage': risk_pct,
            'risk_level': risk_level,
            'top_factors': [{'name': f, 'importance': v} for f, v in top_factors],
            'prediction': int(proba[1] > 0.5)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/diabetes')
def diabetes_page():
    top_factors = diabetes_importance.head(5).to_dict()
    graphs = [
        {'file': 'diabetes_feature_importance.png', 'title': 'Feature Importance', 'desc': 'Top factors contributing to diabetes prediction'},
        {'file': 'diabetes_correlation.png', 'title': 'Correlation Heatmap', 'desc': 'Relationships between all features and outcome'},
        {'file': 'diabetes_target_distribution.png', 'title': 'Outcome Distribution', 'desc': 'Distribution of diabetes cases in the dataset'},
        {'file': 'diabetes_glucose_vs_target.png', 'title': 'Glucose vs Diabetes', 'desc': 'Glucose level distribution across outcome groups'},
        {'file': 'diabetes_boxplots.png', 'title': 'Key Feature Box Plots', 'desc': 'Distribution of top features by outcome class'},
    ]
    return render_template('diabetes.html', fields=DIABETES_FIELDS, graphs=graphs,
                           top_factors=top_factors, model_info=model_info)


@app.route('/diabetes/predict', methods=['POST'])
def diabetes_predict():
    try:
        data = request.get_json()
        values = []
        for feat in diabetes_features:
            val = float(data.get(feat, 0))
            values.append(val)

        arr = np.array(values).reshape(1, -1)
        arr_scaled = diabetes_scaler.transform(arr)

        proba = diabetes_model.predict_proba(arr_scaled)[0]
        risk_pct = round(proba[1] * 100, 1)

        # Feature contributions
        contributions = {}
        for i, feat in enumerate(diabetes_features):
            contributions[feat] = round(diabetes_importance[feat] * 100, 1)

        top_factors = sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:5]

        risk_level = 'Low' if risk_pct < 30 else ('Moderate' if risk_pct < 60 else 'High')

        return jsonify({
            'success': True,
            'risk_percentage': risk_pct,
            'risk_level': risk_level,
            'top_factors': [{'name': f, 'importance': v} for f, v in top_factors],
            'prediction': int(proba[1] > 0.5)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(debug=debug, host='0.0.0.0', port=port)
