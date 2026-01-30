import importlib.util
import torch
import json
import os
import traceback
from typing import List


MODEL_PATH = "models/generated_model.py"
WEIGHTS_PATH = "models/weights.pt"
NORM_PATH = "models/normalization.json"


def run_generated_model(inputs: List[float]):
    try:
        # ----------------------------
        # VALIDATION
        # ----------------------------
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model not generated. Call /generate-model first.")

        if not os.path.exists(WEIGHTS_PATH):
            raise FileNotFoundError("Model not trained. Call /train-model first.")

        if not os.path.exists(NORM_PATH):
            raise FileNotFoundError("Normalization data missing. Train model again.")

        # ----------------------------
        # DEVICE
        # ----------------------------
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ----------------------------
        # LOAD NORMALIZATION
        # ----------------------------
        with open(NORM_PATH, "r") as f:
            norm = json.load(f)

        task = norm["task"]

        x_mean = torch.tensor(norm["x_mean"], dtype=torch.float32)
        x_std = torch.tensor(norm["x_std"], dtype=torch.float32)

        if len(inputs) != len(x_mean):
            raise ValueError(
                f"Expected {len(x_mean)} input values, got {len(inputs)}"
            )

        # Normalize inputs
        X = (torch.tensor(inputs, dtype=torch.float32) - x_mean) / x_std
        X = X.unsqueeze(0).to(device)

        # ----------------------------
        # LOAD MODEL
        # ----------------------------
        spec = importlib.util.spec_from_file_location("generated_model", MODEL_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        model = module.Model().to(device)
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
        model.eval()

        # ----------------------------
        # INFERENCE
        # ----------------------------
        with torch.no_grad():
            output = model(X)

        # ----------------------------
        # POST-PROCESSING
        # ----------------------------
        if task == "regression":
            y_mean = norm["y_mean"]
            y_std = norm["y_std"]

            if y_mean is None or y_std is None:
                raise ValueError("Regression normalization data missing.")

            prediction = output.item() * y_std + y_mean

            return {
                "task": task,
                "device": str(device),
                "inputs": inputs,
                "predicted_value": float(prediction)
            }

        else:  # classification
            pred_class = output.argmax(dim=1).item()

            return {
                "task": task,
                "device": str(device),
                "inputs": inputs,
                "predicted_class": int(pred_class)
            }

    except Exception as e:
        return {
            "error": str(e),
            "traceback": traceback.format_exc()
        }