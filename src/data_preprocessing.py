import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)

    # Drop unnecessary ID-like columns
    drop_cols = ['Unnamed: 0', 'KEY']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Explicitly set target column
    target_col = 'LABEL'

    if target_col not in df.columns:
        raise ValueError(f"Expected target column '{target_col}' not found. Available: {list(df.columns)}")

    # Separate features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # Convert string/object columns into categorical one-hot
    X = pd.get_dummies(X)

    # Encode target (0/1)
    le = LabelEncoder()
    y = le.fit_transform(y)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, le
