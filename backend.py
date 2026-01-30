from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Any
import os
import shutil

# -------------------- APP --------------------

app = FastAPI(title="AI Driven AI Backend")

# -------------------- MIDDLEWARE --------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- DIRECTORIES --------------------

UPLOAD_DIR = "data/user_uploads"
MODEL_DIR = "models"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------- ROUTERS --------------------

from generator.generate_model import router as generate_model_router
app.include_router(generate_model_router)

# -------------------- SCHEMAS --------------------

class RunInputs(BaseModel):
    inputs: List[Any]


class TrainConfig(BaseModel):
    epochs: int = 500
    lr: float = 0.01

# -------------------- HEALTH --------------------

@app.get("/")
def health_check():
    return {"status": "backend running"}

# -------------------- UPLOAD CSV --------------------

@app.post("/upload-data/")
def upload_data(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        return {"error": "Only CSV files allowed"}

    tmp_path = os.path.join(UPLOAD_DIR, "train_tmp.csv")
    final_path = os.path.join(UPLOAD_DIR, "train.csv")

    with open(tmp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # atomic replace (prevents empty / half-written file bugs)
    os.replace(tmp_path, final_path)

    return {"message": "Dataset uploaded successfully"}

# -------------------- TRAIN MODEL --------------------

from executor.train_model import train_generated_model

@app.post("/train-model/")
def train_model(config: TrainConfig):
    return train_generated_model(
        epochs=config.epochs,
        lr=config.lr
    )

# -------------------- RUN MODEL --------------------

from executor.run_model import run_generated_model

@app.post("/run-model/")
def run_model(data: RunInputs):
    return run_generated_model(data.inputs)