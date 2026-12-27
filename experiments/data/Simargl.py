"""SIMARGL-2022: class balancing and the seed-42 split."""
import os

import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RAW_DIR = os.environ.get("IDS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw"))


def data_preprocessing():
    # Load data
    df = pd.read_csv(os.path.join(RAW_DIR, "Simargelpreprocessed_dataset_with_original_labels.csv"))
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Label encoding
    le = LabelEncoder()
    df['ALERT'] = le.fit_transform(df['ALERT'])
    
    # Check class distribution
    print("Original Class Distribution:")
    print(df['ALERT'].value_counts())
    
    # Split into features and target
    X = df.drop(columns=['ALERT'], axis=1)
    y = df['ALERT']
    
    # Apply RandomUnderSampler ONLY to the majority class ("Normal")
    # Strategy: Reduce "Normal" to match the second-largest class
    rus = RandomUnderSampler(sampling_strategy='auto', random_state=42)
    X_resampled, y_resampled = rus.fit_resample(X, y)
    # X_resampled, y_resampled = X.copy(), y.copy()
    # Verify new distribution
    print("\nClass Distribution After Under-Sampling:")
    print(pd.Series(y_resampled).value_counts())
    
    # Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, 
        test_size=0.3, 
        random_state=42, 
        stratify=y_resampled
    )
    
    return le, X_resampled, y_resampled, X_train, X_test, y_train, y_test, df
