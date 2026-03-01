import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import shap

def load_data():
    print("Loading features...")
    df = pd.read_csv("data/processed/features.csv")
    X = df.drop(columns=['readmitted'], errors='ignore')
    # Use encoded readmitted? We already mapped it to 1 and 0 in preprocess!
    y = df['readmitted']
    return X, y

def train_and_evaluate(X_train, X_test, y_train, y_test):
    print("Applying SMOTE to training data...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    results = {}
    best_model = None
    best_auc = 0
    best_name = ""
    
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        print(f"\\nTraining {name}...")
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        auc = roc_auc_score(y_test, y_prob)
        print(f"{name} ROC-AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred))
        
        results[name] = auc
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_name = name
            
        # Plot ROC
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
        
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.savefig('data/processed/roc_curves.png')
    plt.close()
    
    print(f"\\nBest model: {best_name} with AUC={best_auc:.4f}")
    return best_model, best_name

def explain_model(model, X_train, X_test, feature_names):
    print("Generating SHAP explainability plots...")
    
    # SHAP Explainer
    # Tree explainer is faster for XGBoost/Random Forest
    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, X_train, feature_names=feature_names)
        shap_values = explainer.shap_values(X_test)
        # linear explainer returns exactly the shap values
    else:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        # With newer shap and xgboost, shap_values might be 3D or 2D. For binary classification tree models, we just want the pos class.

    # Summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.savefig('data/processed/shap_summary.png', bbox_inches='tight')
    plt.close()
    
    # Predict probabilities to find highest risk patients
    probs = model.predict_proba(X_test)[:, 1]
    top_indices = np.argsort(probs)[-3:][::-1] # highest probability first
    
    # Need to handle exact shape returned by tree explainer
    # For xgboost, shape is (n_samples, n_features)
    # For RF, it might be a list of arrays (one for each class)
    is_list = isinstance(shap_values, list)
    
    for i, idx in enumerate(top_indices):
        plt.figure()
        # Create an Explanation object for the waterfall plot
        if is_list:
            # Random forest positive class
            sv = shap_values[1][idx]
            base_value = explainer.expected_value[1]
        else:
            sv = shap_values[idx]
            # XGBoost expected value is scalar
            base_value = explainer.expected_value if not isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value[0]
            
        exp = shap.Explanation(values=sv, 
                               base_values=base_value, 
                               data=X_test.iloc[idx], 
                               feature_names=feature_names)
        
        shap.waterfall_plot(exp, show=False)
        plt.savefig(f'data/processed/shap_waterfall_patient_{i+1}.png', bbox_inches='tight')
        plt.close()

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # Save feature columns
    feature_cols = X.columns.tolist()
    os.makedirs('models', exist_ok=True)
    joblib.dump(feature_cols, 'models/feature_columns.pkl')
    
    # Train
    best_model, best_name = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Save best model
    joblib.dump(best_model, 'models/best_model.pkl')
    
    # Explainability (compute on a sample of test set for speed, as SHAP can be slow on large datasets)
    # We'll take 500 samples for the summary plot to keep it reasonable
    X_test_sample = X_test.sample(min(1000, len(X_test)), random_state=42)
    
    explain_model(best_model, X_train, X_test_sample, feature_cols)
    print("Training and evaluation complete!")
