"""CICIDS-2017: cleaning, class balancing and the seed-42 split."""
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RAW_DIR = os.environ.get("IDS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw"))


def remove_minority_classes(df, min_samples=1000):
    """
    Remove classes with fewer than `min_samples` instances.
    
    Args:
        df (pd.DataFrame): Input dataframe with a 'Label' column.
        min_samples (int): Minimum number of samples required to keep a class.
    
    Returns:
        pd.DataFrame: Filtered dataframe with minority classes removed.
    """
    # Get class counts
    label_counts = df['Label'].value_counts()
    
    # Identify classes to keep (those with enough samples)
    valid_classes = label_counts[label_counts >= min_samples].index
    
    # Filter the dataframe
    filtered_df = df[df['Label'].isin(valid_classes)]
    
    print(f"Original class distribution:\n{label_counts}\n")
    print(f"After removing minority classes (min_samples={min_samples}):")
    print(filtered_df['Label'].value_counts())
    
    return filtered_df


def balance_dataset_by_downsampling(df, max_class_0=100_000):
    """Downsample class 0 (normal) and retain all other classes."""
    normal_class = df[df['Label'] == 0].sample(n=max_class_0, random_state=42)
    attack_classes = df[df['Label'] != 0]
    
    balanced_df = pd.concat([normal_class, attack_classes])
    print("New class distribution:\n", balanced_df['Label'].value_counts())
    return balanced_df


def data_preprocessing(min_samples=1000):
    """
    Modified preprocessing with class balancing (downsampling class 0).
    
    Args:
        min_samples (int): Minimum samples required to keep a class.
    """
    file_path = os.path.join(RAW_DIR, "CICIDS2017_combined_dataset.csv") 
    df = pd.read_csv(file_path)

    # Clean data
    df['Flow Bytes/s'] = df['Flow Bytes/s'].fillna(df['Flow Bytes/s'].mean())
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df.rename(columns=lambda x: x.strip(), inplace=True)

    # Fix label inconsistencies
    label_mapping = {
        "Web Attack � XSS": "XSS",
        "Web Attack � Sql Injection": "Sql Injection",
        "Web Attack � Brute Force": "Brute Force"
    }
    df["Label"].replace(label_mapping, inplace=True)

    # Remove minority classes
    df = remove_minority_classes(df, min_samples=min_samples)

    # Initialize LabelEncoder before using it
    le = LabelEncoder()
    df["Label"] = le.fit_transform(df["Label"])

    # Balance dataset by downsampling class 0
    df = balance_dataset_by_downsampling(df, max_class_0=100_000)

    print("Balanced class distribution:")
    print(df['Label'].value_counts())

    # Split into features and target
    dropped_cols = ['Flow Packets/s', 'Flow Bytes/s']
    X = df.drop(columns=dropped_cols + ['Label'], axis=1, errors='ignore')
    y = df['Label']

    # Train-test split (stratified to maintain class ratios)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    return le, X, y, X_train, X_test, y_train, y_test, df
