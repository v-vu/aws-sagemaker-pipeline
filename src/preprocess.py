import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def basic_preprocess(df):
    # Simple impute and one-hot encode
    df = df.copy()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna("missing")
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    df = pd.get_dummies(df, drop_first=True)
    return df

def save_splits(df, label_col, base_dir='/opt/ml/processing'):
    X = df.drop(columns=[label_col])
    y = df[label_col]
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=2/3, random_state=42, stratify=y_tmp)

    os.makedirs(f"{base_dir}/train", exist_ok=True)
    os.makedirs(f"{base_dir}/validation", exist_ok=True)
    os.makedirs(f"{base_dir}/test", exist_ok=True)
    os.makedirs(f"{base_dir}/batch", exist_ok=True)

    # First column = label for XGB convention
    pd.concat([y_train, X_train], axis=1).to_csv(f"{base_dir}/train/train.csv", header=False, index=False)
    pd.concat([y_val, X_val], axis=1).to_csv(f"{base_dir}/validation/validation.csv", header=False, index=False)
    pd.concat([y_test, X_test], axis=1).to_csv(f"{base_dir}/test/test.csv", header=False, index=False)

    # Batch sample: no labels
    X_test.sample(frac=0.2, random_state=42).to_csv(f"{base_dir}/batch/batch.csv", header=False, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-data", type=str, required=False, default="/opt/ml/processing/input/data.csv")
    parser.add_argument("--label-col", type=str, required=False, default="Churn")
    args = parser.parse_args()

    df = pd.read_csv(args.input_data)
    # NOTE: Inline notebook-extracted code omitted for safety.
    df = basic_preprocess(df)

    if args.label_col not in df.columns:
        raise ValueError("Label column not found after preprocessing: %s" % args.label_col)

    save_splits(df, args.label_col)