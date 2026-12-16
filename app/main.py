"""Lightweight Cloud Run FastAPI service for live ONNX patch inference + Grad-CAM."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
WSI_RESULTS_DIR = STATIC_DIR / "wsi_results"
WSI_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(APP_DIR / "models" / "model.onnx")))
INPUT_SIZE = int(os.getenv("INPUT_SIZE", "224"))
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

app = FastAPI(
    title="Histopathologic Cancer Detection & Explainability",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_session: Optional[ort.InferenceSession] = None


def get_session() -> Optional[ort.InferenceSession]:
    global _session
    if _session is None and MODEL_PATH.exists():
        _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session


def preprocess_image(pil_img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return (model_input_nchw, display_rgb_uint8)."""
    rgb = pil_img.convert("RGB")
    resized = rgb.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    display_np = np.array(resized, dtype=np.uint8)

    arr = display_np.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.astype(np.float32), display_np


def render_gradcam_overlay(rgb_img: np.ndarray, cam_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = rgb_img.shape[:2]
    cam_resized = cv2.resize(cam_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_uint8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_img, 1.0 - alpha, heat_rgb, alpha, 0)

    # Center 32x32 out of 96x96 = middle 1/3 box for PCam label-region reference
    x1, x2 = w // 3, (2 * w) // 3
    y1, y2 = h // 3, (2 * h) // 3
    cv2.rectangle(blended, (x1, y1), (x2, y2), (255, 255, 255), thickness=2)
    return blended


def to_base64_png(rgb_img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    sess = get_session()
    return {
        "status": "ok",
        "model_loaded": sess is not None,
        "model_path": str(MODEL_PATH),
    }


@app.get("/api/wsi-gallery")
def list_wsi_gallery() -> dict:
    images = sorted(
        f"/static/wsi_results/{p.name}"
        for p in WSI_RESULTS_DIR.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    return {"images": images}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    input_tensor, display_rgb = preprocess_image(pil_img)
    sess = get_session()

    t0 = time.perf_counter()
    if sess is None:
        # Safe fallback before trained model.onnx is placed in app/models/
        prob = 0.0
        cam_map = np.zeros((7, 7), dtype=np.float32)
        demo_mode = True
    else:
        outputs = sess.run(["prob", "cam"], {"image": input_tensor})
        prob = float(np.asarray(outputs[0]).reshape(-1)[0])
        cam_map = np.asarray(outputs[1])[0]
        demo_mode = False
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    overlay_rgb = render_gradcam_overlay(display_rgb, cam_map)
    return JSONResponse(
        {
            "probability": round(prob, 4),
            "prediction": "Cancer" if prob >= 0.5 else "Non-Cancer",
            "latency_ms": latency_ms,
            "demo_mode": demo_mode,
            "original_image": to_base64_png(display_rgb),
            "gradcam_image": to_base64_png(overlay_rgb),
        }
    )
