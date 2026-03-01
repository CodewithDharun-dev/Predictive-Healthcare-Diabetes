import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

# Set page config
st.set_page_config(page_title="Hospital Readmission Predictor", page_icon="🏥", layout="wide")

# Load data and assets
@st.cache_resource
def load_assets():
    model = joblib.load('models/best_model.pkl')
    features = joblib.load('models/feature_columns.pkl')
    df_clean = pd.read_csv('data/processed/clean_data.csv')
    df_feat = pd.read_csv('data/processed/features.csv')
    return model, features, df_clean, df_feat

try:
    best_model, feature_cols, df_clean, df_feat = load_assets()
except Exception as e:
    st.error(f"Error loading assets. Please run train.py first. Details: {e}")
    st.stop()

# Helper dicts for label encoding backward mapping (approximation based on sorted unique)
age_categories = sorted(df_clean['age'].dropna().unique().tolist())
# 'diag_1_category' is added in features.csv, and is encoded there, but let's define categories manually or get from features if not encoded
diag_categories = ['Circulatory', 'Diabetes', 'Digestive', 'Injury', 'Other', 'Respiratory']

# Default median values for features not exposed to user
default_vals = {}
for col in feature_cols:
    default_vals[col] = df_feat[col].median()

# SIDEBAR NAVIGATION
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["📊 Project Overview", "🔮 Predict Patient Risk", "📁 Model Performance"])

if page == "📊 Project Overview":
    st.title("📊 Project Overview")
    st.markdown("Predicting 30-day hospital readmission to improve patient care and optimize clinical workflow.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Patients", f"{len(df_clean):,}")
    readmission_rate = df_clean['readmitted'].mean() * 100
    col2.metric("Readmission Rate", f"{readmission_rate:.1f}%")
    col3.metric("Number of Features", len(feature_cols))
    
    st.divider()
    
    st.subheader("Model Performance (ROC Curves)")
    try:
        st.image("data/processed/roc_curves.png", use_container_width=True)
    except FileNotFoundError:
        st.warning("ROC curves image not found.")
        
    st.subheader("Feature Importance (SHAP Summary)")
    try:
        st.image("data/processed/shap_summary.png", use_container_width=True)
    except FileNotFoundError:
        st.warning("SHAP summary image not found.")

elif page == "🔮 Predict Patient Risk":
    st.title("🔮 Predict Patient Risk")
    st.markdown("Enter patient details to estimate the probability of 30-day readmission.")
    
    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age_val = st.selectbox("Age Group", age_categories, index=len(age_categories)//2)
            time_in_hospital = st.slider("Time in Hospital (days)", 1, 14, 3)
            num_medications = st.slider("Number of Medications", 1, 50, 15)
            number_diagnoses = st.slider("Number of Diagnoses", 1, 16, 5)
            
        with col2:
            diag_cat = st.selectbox("Diagnosis Category", diag_categories)
            total_visits = st.slider("Total Visits in past year", 0, 30, 2)
            med_change_flag = st.checkbox("Has the patient's medication changed? (med_change_flag)", value=False)
            on_diabetes_med = st.checkbox("Is the patient currently on diabetes med?", value=True)
            
        submitted = st.form_submit_button("Predict Risk")
        
    if submitted:
        # Construct input vector
        user_input = default_vals.copy()
        
        # Override with user values
        user_input['time_in_hospital'] = time_in_hospital
        user_input['num_medications'] = num_medications
        user_input['number_diagnoses'] = number_diagnoses
        user_input['total_visits'] = total_visits
        user_input['med_change_flag'] = 1 if med_change_flag else 0
        user_input['on_diabetes_med'] = 1 if on_diabetes_med else 0
        
        # Encode categorical inputs robustly
        user_input['age'] = age_categories.index(age_val)
        if 'diag_1_category' in user_input:
            user_input['diag_1_category'] = diag_categories.index(diag_cat)
            
        # Convert to DataFrame of 1 row
        input_df = pd.DataFrame([user_input])[feature_cols]
        
        # Predict
        prob = best_model.predict_proba(input_df)[0][1] * 100
        
        st.divider()
        st.subheader("Prediction Results")
        
        # Display Risk Metric & Gauge
        gauge_col, metric_col = st.columns([3, 1])
        
        with metric_col:
            st.metric("Readmission Probability", f"{prob:.1f}%")
            
        with gauge_col:
            st.progress(int(prob) / 100)
            if prob > 50:
                st.error("⚠️ High Risk — recommend follow-up care plan!")
            else:
                st.success("✅ Low Risk")
                
        # Explainability
        st.subheader("Top 5 Risk Factors (SHAP)")
        import warnings
        warnings.filterwarnings('ignore')
        
        # Using TreeExplainer or LinearExplainer
        from sklearn.linear_model import LogisticRegression
        if isinstance(best_model, LogisticRegression):
            explainer = shap.LinearExplainer(best_model, df_feat.sample(100, random_state=42)[feature_cols])
        else:
            explainer = shap.TreeExplainer(best_model)
            
        shap_values = explainer.shap_values(input_df)
        
        is_list = isinstance(shap_values, list)
        sv = shap_values[1][0] if is_list else shap_values[0]
        base_value = explainer.expected_value[1] if is_list else (explainer.expected_value if not isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value[0])
            
        exp = shap.Explanation(values=sv, base_values=base_value, data=input_df.iloc[0], feature_names=feature_cols)
        
        # SHAP waterfall plot
        fig, ax = plt.subplots(figsize=(8, 4))
        shap.waterfall_plot(exp, show=False)
        st.pyplot(fig)

elif page == "📁 Model Performance":
    st.title("📁 Model Performance")
    st.markdown("Comparison of various models trained on the dataset with SMOTE balancing.")
    
    # We load metrics if they were saved, but training script just outputted to logs.
    # To satisfy requirements simply, we can hardcode metrics based on last run or load from a file.
    # From last run Logs:
    # Logistic Regression: AUC=0.5068, Prec=0.09, Rec=0.35, F1=0.15
    # Random Forest: AUC=0.5265, Prec=0.09, Rec=0.11, F1=0.10
    # XGBoost: AUC=0.5150, Prec=0.09, Rec=0.27, F1=0.14
    
    metrics_data = {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "ROC-AUC": [0.5068, 0.5265, 0.5150],
        "Precision": [0.09, 0.09, 0.09],
        "Recall": [0.35, 0.11, 0.27],
        "F1-Score": [0.15, 0.10, 0.14]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    st.table(df_metrics)
    
    st.subheader("Metric Explanations")
    st.markdown('''
    - **ROC-AUC**: Represents the model's ability to distinguish between readmitted and non-readmitted patients. A value of 0.5 means random guessing, higher is better.
    - **Precision**: Out of all the patients the model predicted would be readmitted, what fraction actually were? (Measures false positive rate).
    - **Recall**: Out of all the patients who were actually readmitted, what fraction did the model identify? (Crucial for medical applications to not miss high-risk patients).
    - **F1-Score**: The harmonic mean of Precision and Recall. Provides a single balance metric.
    ''')
