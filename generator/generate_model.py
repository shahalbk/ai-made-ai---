from fastapi import APIRouter
from pydantic import BaseModel
import os

from executor.task_utils import detect_task_type, get_feature_count
from generator.code_generator import generate_model_code
from generator.sanitizer import is_safe_code


router = APIRouter()


class ModelPrompt(BaseModel):
    prompt: str


@router.post("/generate-model/")
def generate_model(data: ModelPrompt):
    """
    Generate a PyTorch model using Ollama (Qwen)
    based on the uploaded dataset.
    """

    csv_path = "data/user_uploads/train.csv"
    model_path = "models/generated_model.py"

    # ----------------------------
    # DATASET VALIDATION
    # ----------------------------
    if not os.path.exists(csv_path):
        return {"error": "Dataset not found. Upload CSV first."}

    if os.path.getsize(csv_path) == 0:
        return {"error": "Uploaded CSV is empty."}

    # ----------------------------
    # AUTO-DETECT TASK & FEATURES
    # ----------------------------
    try:
        task = detect_task_type(csv_path)
        input_dim = get_feature_count(csv_path)
    except Exception as e:
        return {"error": str(e)}

    # ----------------------------
    # GENERATE MODEL CODE
    # ----------------------------
    try:
        code = generate_model_code(
            user_prompt=data.prompt,
            input_dim=input_dim,
            task=task
        )
    except Exception as e:
        return {"error": f"Model generation failed: {str(e)}"}

    # ----------------------------
    # SANITIZE GENERATED CODE
    # ----------------------------
    if not is_safe_code(code):
        return {"error": "Generated code failed safety checks."}

    # ----------------------------
    # SAVE MODEL
    # ----------------------------
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(code)

    return {
        "message": "Model code generated successfully",
        "task": task,
        "input_features": input_dim,
        "file": model_path
    }