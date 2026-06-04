import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

def preprocess_data(raw_data_path: str, preprocessed_output_path: str):
    """
    Automated preprocessing function matching the steps in the experiment notebook.
    
    Parameters:
    - raw_data_path: Path to the raw CSV file.
    - preprocessed_output_path: Path where the preprocessed CSV will be saved.
    """
    print(f"Reading raw data from: {raw_data_path}")
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f"Raw data file not found at {raw_data_path}")
        
    df = pd.read_csv(raw_data_path)
    print(f"Initial shape: {df.shape}")
    
    # 1. Drop duplicate rows
    print("Dropping duplicates...")
    df_cleaned = df.drop_duplicates().copy()
    print(f"Shape after dropping duplicates: {df_cleaned.shape}")
    
    # 2. Impute missing values with column medians
    print("Imputing missing values with medians...")
    for col in ["Glucose", "BloodPressure", "BMI"]:
        median_val = df_cleaned[col].median()
        # Explicit fillna
        df_cleaned[col] = df_cleaned[col].fillna(median_val)
        
    # Double check missing values
    missing_sum = df_cleaned.isnull().sum().sum()
    if missing_sum > 0:
        print(f"Warning: Still found {missing_sum} missing values. Handling them with global fillna.")
        df_cleaned = df_cleaned.fillna(0)
        
    # 3. Separate features and target
    X = df_cleaned.drop(columns=['Outcome'])
    y = df_cleaned['Outcome'].reset_index(drop=True)
    
    # 4. Standard Scaling
    print("Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 5. Create the preprocessed DataFrame
    df_preprocessed = pd.DataFrame(X_scaled, columns=X.columns)
    df_preprocessed['Outcome'] = y
    
    # Create parent directories if they don't exist
    parent_dir = os.path.dirname(preprocessed_output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
        
    # 6. Save preprocessed data
    df_preprocessed.to_csv(preprocessed_output_path, index=False)
    print(f"Preprocessed data successfully saved to: {preprocessed_output_path}")
    print(f"Preprocessed shape: {df_preprocessed.shape}")
    return df_preprocessed

if __name__ == "__main__":
    import sys
    # Paths relative to execution directory (scratch/SMSML_Luh-Ketut/Eksperimen_SML_Luh-Ketut/preprocessing)
    default_raw = "../diabetes_raw.csv"
    default_out = "./diabetes_preprocessed.csv"
    
    # Allow arguments to override defaults
    raw_path = sys.argv[1] if len(sys.argv) > 1 else default_raw
    out_path = sys.argv[2] if len(sys.argv) > 2 else default_out
    
    try:
        preprocess_data(raw_path, out_path)
    except Exception as e:
        print(f"Error in automation: {e}")
        sys.exit(1)
