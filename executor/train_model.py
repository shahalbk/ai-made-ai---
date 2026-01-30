import torch
import pandas as pd
import json
import os
import traceback
import importlib.util

from executor.task_utils import detect_task_type


DATA_PATH = "data/user_uploads/train.csv"
MODEL_PATH = "models/generated_model.py"
WEIGHTS_PATH = "models/weights.pt"
NORM_PATH = "models/normalization.json"


def train_generated_model(epochs: int = 500, lr: float = 0.01):
    try:
        # ----------------------------
        # DEVICE
        # ----------------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ----------------------------
        # LOAD DATA
        # ----------------------------
        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError("Dataset not found. Upload CSV first.")

        df = pd.read_csv(DATA_PATH)

        if df.shape[1] < 2:
            raise ValueError("CSV must contain at least 1 feature and 1 target.")

        X_raw = df.iloc[:, :-1].values.astype("float32")

        # ----------------------------
        # TASK DETECTION
        # ----------------------------
        task = detect_task_type(DATA_PATH)

        # ----------------------------
        # INPUT NORMALIZATION (X)
        # ----------------------------
        x_mean = X_raw.mean(axis=0)
        x_std = X_raw.std(axis=0) + 1e-8

        X_norm = (X_raw - x_mean) / x_std
        X = torch.tensor(X_norm, dtype=torch.float32).to(device)

        # ----------------------------
        # TARGET PROCESSING (y)
        # ----------------------------
        if task == "regression":
            y_raw = df.iloc[:, -1].values.astype("float32")

            y_mean = y_raw.mean()
            y_std = y_raw.std() + 1e-8

            y_norm = (y_raw - y_mean) / y_std
            y = torch.tensor(y_norm, dtype=torch.float32).unsqueeze(1).to(device)

            loss_fn = torch.nn.MSELoss()

        else:  # classification
            y = torch.tensor(
                df.iloc[:, -1].values,
                dtype=torch.long
            ).to(device)

            loss_fn = torch.nn.CrossEntropyLoss()

            y_mean = None
            y_std = None

        # ----------------------------
        # LOAD GENERATED MODEL
        # ----------------------------
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model not generated. Call /generate-model first.")

        spec = importlib.util.spec_from_file_location("generated_model", MODEL_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        model = module.Model().to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # ----------------------------
        # TRAINING LOOP
        # ----------------------------
        model.train()

        for _ in range(epochs):
            optimizer.zero_grad()
            output = model(X)
            loss = loss_fn(output, y)
            loss.backward()
            optimizer.step()

        # ----------------------------
        # SAVE WEIGHTS
        # ----------------------------
        torch.save(model.state_dict(), WEIGHTS_PATH)

        # ----------------------------
        # SAVE NORMALIZATION METADATA
        # ----------------------------
        with open(NORM_PATH, "w") as f:
            json.dump(
                {
                    "task": task,
                    "x_mean": x_mean.tolist(),
                    "x_std": x_std.tolist(),
                    "y_mean": float(y_mean) if y_mean is not None else None,
                    "y_std": float(y_std) if y_std is not None else None
                },
                f
            )

        return {
            "message": "Training completed",
            "task": task,
            "device": str(device),
            "final_loss": float(loss.item()),
            "weights": WEIGHTS_PATH,
            "normalization": NORM_PATH
        }

    except Exception as e:
        return {
            "error": str(e),
            "traceback": traceback.format_exc()
        }