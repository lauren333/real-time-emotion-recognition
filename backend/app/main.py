# 
# Backend API
# 
# Provides the REST API for the real-time facial emotion recognition. 
# 
# - Loadsthe trained YOLO face detection and EmotionCNN models.
# - Receives and validates webcam images from the frontend.
# - Detects and tracks faces using YOLO and ByteTrack.
# - Classifies facial emotions using EmotionCNN.
# - Applys majority voting to stabilize emotion predictions.
# - Returns face coordinates, emotion scores, and processing time to the React frontend.
#  

import os
import sys
import time
from pathlib import Path
from collections import Counter, deque
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers import process_frame
# import CNN 
from ml.emotion_detection.model.emotion_cnn import EmotionCNN


# --- Configuration --- 
FACE_MODEL_PATH = Path(
    os.getenv(
        "FACE_MODEL_PATH",
        str(
            PROJECT_ROOT
            / "ml/face_detection/runs/detect/train-2/weights/best.pt"
        ),
    )
)
EMOTION_MODEL_PATH = Path(
    os.getenv(
        "EMOTION_MODEL_PATH",
        str(
            PROJECT_ROOT
            / "ml/emotion_detection/checkpoints/"
            "emotion_cnn_raf_affectnet_AdamW_cosine.pth"
        ),
    )
)
# Maps the seven numerical CNN output classes to emotion names
EMOTIONS = {
    0: "Surprise",
    1: "Fear",
    2: "Disgust",
    3: "Happiness",
    4: "Sadness",
    5: "Anger",
    6: "Neutral",
}
# Limits uploaded images to 10 MB.
MAX_IMAGE_BYTES = 10 * 1024 * 1024
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create backend application 
app = FastAPI(title="Real-Time Emotion Recognition API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# EXACT same CNN preprocessing used during training of the CNN.
emotion_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# Five-frame majority vote, separately for each tracked face.
emotion_histories = {}

# --- Load models once at startup ---
@app.on_event("startup")
def load_models():
    global face_model, emotion_model
    if not FACE_MODEL_PATH.is_file():
        raise RuntimeError(f"YOLO weights not found: {FACE_MODEL_PATH}")
    if not EMOTION_MODEL_PATH.is_file():
        raise RuntimeError(f"CNN weights not found: {EMOTION_MODEL_PATH}")

    # Load my fine tuned YOLO face detection model
    face_model = YOLO(str(FACE_MODEL_PATH))

    # Creates instance of my CNN architecture. 
    emotion_model = EmotionCNN()
    # Loads my trained CNN weights into the CNN architecture
    state_dict = torch.load(
        str(EMOTION_MODEL_PATH),
        map_location=DEVICE,
        weights_only=True,
    )
    # Moves the model to the selected device and switches it to evaluation mode
    emotion_model.load_state_dict(state_dict)
    emotion_model.to(DEVICE)
    emotion_model.eval()

# --- Health check endpoint: to confirm backend status and models are ready ---
@app.get("/api/health")
def health_check():
    loaded = (
        "face_model" in globals()
        and "emotion_model" in globals()
    )
    return {
        "status": "ok" if loaded else "starting",
        "models_loaded": loaded,
        "device": str(DEVICE),
    }

# --- Prediction endpoint ---
@app.post("/api/predict")
def predict(file: UploadFile = File(...)):
    # Validate image format
    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp",
    }:
        raise HTTPException(
            status_code=415,
            detail="Please send a JPEG, PNG, or WebP frame.",
        )
    # Read and validate image size
    image_bytes = file.file.read(MAX_IMAGE_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Frame must be 10 MB or smaller.",
        )
    # Decode the image
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode the image frame.",
        )
    
    # Measure processing time
    started = time.perf_counter()

    # Runs the face detection and emotion classification pipeline
    try:
        with torch.inference_mode():
            faces, image_width, image_height = process_frame(
                frame,
                face_model,
                emotion_transform,
                DEVICE,
                emotion_model,
                EMOTIONS,
                emotion_histories,
            )
        # Return JSON back to React
        return {
            "faces": faces,
            "imageWidth": image_width,
            "imageHeight": image_height,
            "processingMs": round(
                (time.perf_counter() - started) * 1000, 1
            ),
        }

    # Handle errors
    except Exception as exc:
        print(f"Prediction error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check backend logs.",
        ) from exc