import os
import pandas as pd


def detect_task_type(csv_path: str) -> str:
    """
    Detect whether the task is regression or classification
    based on the target column (last column).
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError("Dataset not found. Upload CSV first.")

    if os.path.getsize(csv_path) == 0:
        raise ValueError("Uploaded CSV is empty.")

    df = pd.read_csv(csv_path)

    if df.shape[1] < 2:
        raise ValueError("CSV must contain at least 1 feature and 1 target column.")

    target = df.iloc[:, -1]

    # Numeric target → regression
    if pd.api.types.is_numeric_dtype(target):
        return "regression"

    # Otherwise → classification
    return "classification"


def get_feature_count(csv_path: str) -> int:
    """
    Return number of input features (all columns except target).
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError("Dataset not found.")

    if os.path.getsize(csv_path) == 0:
        raise ValueError("Uploaded CSV is empty.")

    df = pd.read_csv(csv_path)

    if df.shape[1] < 2:
        raise ValueError("CSV must contain at least 1 feature and 1 target column.")

    # All columns except last are features
    return df.shape[1] - 1