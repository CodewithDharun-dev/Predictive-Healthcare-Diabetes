import pandas as pd
import numpy as np
import sqlite3
import os
from sklearn.preprocessing import LabelEncoder

def load_data_and_sql_wrangle():
    """
    Loads diabetic_data.csv and applies SQL queries to:
    - Keep only the first encounter per patient
    - Exclude deaths and hospice discharges
    - Select relevant columns
    """
    raw_data_path = "data/raw/diabetic_data.csv"
    db_path = "data/processed/hospital.db"
    
    print("Loading raw CSV...")
    df = pd.read_csv(raw_data_path)
    
    # Save to SQLite
    print("Saving to SQLite database...")
    conn = sqlite3.connect(db_path)
    df.to_sql("encounters", conn, if_exists="replace", index=False)
    
    # SQL query to wrangle data
    query = """
    WITH RankedEncounters AS (
        SELECT *,
               ROW_NUMBER() OVER(PARTITION BY patient_nbr ORDER BY encounter_id ASC) as rn
        FROM encounters
    )
    SELECT 
        encounter_id, patient_nbr, age, race, gender, 
        weight, payer_code, medical_specialty, -- Included to drop later as per requirements
        time_in_hospital, num_lab_procedures, num_procedures, num_medications, 
        number_outpatient, number_emergency, number_inpatient, number_diagnoses, 
        diag_1, diag_2, diag_3, max_glu_serum, A1Cresult, change, diabetesMed, 
        readmitted
    FROM RankedEncounters
    WHERE rn = 1
      AND discharge_disposition_id NOT IN (11, 13, 14, 19, 20)
    """
    
    print("Executing SQL query...")
    clean_df = pd.read_sql_query(query, conn)
    conn.close()
    return clean_df

def preprocess_data(df):
    """
    Cleans data: handles missing values, drops high-missing columns,
    and maps the target variable.
    """
    print("Replacing '?' with NaN...")
    df.replace('?', np.nan, inplace=True)
    
    print("Dropping columns with >40% missing values...")
    # These are typically weight, payer_code, medical_specialty
    missing_pct = df.isnull().mean()
    cols_to_drop = missing_pct[missing_pct > 0.4].index.tolist()
    # Ensure we drop weight, payer_code, medical_specialty if they are in the dataset
    for col in ['weight', 'payer_code', 'medical_specialty']:
        if col in df.columns and col not in cols_to_drop:
            cols_to_drop.append(col)
            
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    
    print("Mapping target column 'readmitted'...")
    df['readmitted'] = df['readmitted'].apply(lambda x: 1 if x == '<30' else 0)
    
    # Also drop encounter_id and patient_nbr as they are identifiers
    df.drop(columns=['encounter_id', 'patient_nbr'], inplace=True, errors='ignore')
    
    # Fill remaining NaNs for categorical / numerical
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)
            
    return df

def map_diag(val):
    """Maps diag_1 to specific categories."""
    if pd.isna(val):
        return 'Other'
    
    val_str = str(val).upper()
    if 'V' in val_str or 'E' in val_str:
        return 'Other'
    
    try:
        v = float(val)
        if (390 <= v <= 459) or v == 785:
            return 'Circulatory'
        elif 250 <= v < 251:
            return 'Diabetes'
        elif (460 <= v <= 519) or v == 786:
            return 'Respiratory'
        elif (520 <= v <= 579) or v == 787:
            return 'Digestive'
        elif 800 <= v <= 999:
            return 'Injury'
        else:
            return 'Other'
    except ValueError:
        return 'Other'

def feature_engineering(df):
    """
    Creates new features and encodes categorical columns.
    """
    print("Engineering features...")
    df['total_visits'] = df['number_outpatient'] + df['number_emergency'] + df['number_inpatient']
    df['med_change_flag'] = df['change'].apply(lambda x: 1 if x == 'Ch' else 0)
    df['on_diabetes_med'] = (df['diabetesMed'] == 'Yes').astype(int)
    
    print("Mapping diag_1...")
    df['diag_1_category'] = df['diag_1'].apply(map_diag)
    # the original diag_1, 2, 3 can be dropped to simplify or kept. Let's drop them and only keep the mapped one.
    df.drop(columns=['diag_1', 'diag_2', 'diag_3', 'change', 'diabetesMed'], inplace=True, errors='ignore')
    
    print("Encoding categorical columns...")
    le = LabelEncoder()
    cat_columns = df.select_dtypes(include=['object', 'category']).columns
    for col in cat_columns:
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        
    return df

if __name__ == "__main__":
    # Change context to the project root
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    df = load_data_and_sql_wrangle()
    df = preprocess_data(df)
    
    print("Saving clean_data.csv...")
    df.to_csv("data/processed/clean_data.csv", index=False)
    
    df_features = feature_engineering(df)
    
    print("Saving features.csv...")
    df_features.to_csv("data/processed/features.csv", index=False)
    print("Preprocessing complete!")
