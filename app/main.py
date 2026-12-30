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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
WSI_RESULTS_DIR = STATIC_DIR / "wsi_results"
WSI_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(APP_DIR / "models" / "model.onnx")))
INPUT_SIZE = int(os.getenv("INPUT_SIZE", "224"))
AUTO_TILE_THRESHOLD = 256
DEFAULT_TILE_SIZE = 192
MIN_TILE_SIZE = 96
MAX_TILE_SIZE = 512
MAX_TILES = 121
BATCH_CHUNK_SIZE = 16
MAX_DISPLAY_SIDE = 960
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
    """Return (model_input_nchw, display_rgb_uint8) for single-patch mode."""
    rgb = pil_img.convert("RGB")
    resized = rgb.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    display_np = np.array(resized, dtype=np.uint8)

    arr = display_np.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.astype(np.float32), display_np


def _build_tile_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def compute_tile_grid(width: int, height: int, tile_size: int) -> tuple[int, int, list[int], list[int]]:
    """Return (effective_tile_size, stride, xs, ys) covering the entire image."""
    eff_tile = max(1, min(tile_size, width, height))
    stride = max(eff_tile // 2, 1)
    xs = _build_tile_positions(width, eff_tile, stride)
    ys = _build_tile_positions(height, eff_tile, stride)

    while len(xs) * len(ys) > MAX_TILES and stride < eff_tile:
        stride = min(eff_tile, int(stride * 1.2) + 1)
        xs = _build_tile_positions(width, eff_tile, stride)
        ys = _build_tile_positions(height, eff_tile, stride)

    return eff_tile, stride, xs, ys


def _run_onnx_batched(sess: Optional[ort.InferenceSession], batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Run ONNX inference in small CPU-friendly batches."""
    n = batch.shape[0]
    if sess is None:
        return np.zeros((n,), dtype=np.float32), np.zeros((n, 7, 7), dtype=np.float32), True

    probs_list: list[np.ndarray] = []
    cams_list: list[np.ndarray] = []
    for start in range(0, n, BATCH_CHUNK_SIZE):
        chunk = batch[start : start + BATCH_CHUNK_SIZE]
        outputs = sess.run(["prob", "cam"], {"image": chunk})
        probs_list.append(np.asarray(outputs[0], dtype=np.float32).reshape(-1))
        cams_list.append(np.asarray(outputs[1], dtype=np.float32))
    return np.concatenate(probs_list, axis=0), np.concatenate(cams_list, axis=0), False


def _resize_for_display(rgb_img: np.ndarray, max_side: int = MAX_DISPLAY_SIDE) -> np.ndarray:
    h, w = rgb_img.shape[:2]
    largest = max(h, w)
    if largest <= max_side:
        return rgb_img
    scale = max_side / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def render_heatmap_overlay(
    rgb_img: np.ndarray,
    heat_map: np.ndarray,
    alpha: float = 0.48,
    draw_center_box: bool = False,
    min_visible: float = 0.05,
    full_alpha_at: float = 0.35,
) -> tuple[np.ndarray, bool, float]:
    """Overlay a [0, 1] heatmap transparently so zero activation leaves raw tissue clean."""
    h, w = rgb_img.shape[:2]
    heat_resized = cv2.resize(heat_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    heat_resized = np.clip(heat_resized, 0.0, 1.0)
    heat_max = float(heat_resized.max())
    cam_active = heat_max > min_visible

    if cam_active:
        alpha_mask = alpha * np.clip(
            (heat_resized - min_visible) / max(full_alpha_at - min_visible, 1e-6),
            0.0,
            1.0,
        )
        heat_uint8 = np.clip(heat_resized * 255.0, 0, 255).astype(np.uint8)
        heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        blended = (
            rgb_img.astype(np.float32) * (1.0 - alpha_mask[..., None])
            + heat_rgb.astype(np.float32) * alpha_mask[..., None]
        )
        blended = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        blended = rgb_img.copy()

    if draw_center_box:
        # Center 32x32 out of 96x96 = middle 1/3 box for PCam label-region reference
        x1, x2 = w // 3, (2 * w) // 3
        y1, y2 = h // 3, (2 * h) // 3
        cv2.rectangle(blended, (x1, y1), (x2, y2), (255, 255, 255), thickness=2)
    return blended, cam_active, heat_max


def run_tiled_inference(
    pil_img: Image.Image,
    sess: Optional[ort.InferenceSession],
    tile_size: int,
) -> dict:
    """Run overlapping sliding-window inference without squishing large images."""
    rgb_pil = pil_img.convert("RGB")
    orig_w, orig_h = rgb_pil.size
    orig_np = np.array(rgb_pil, dtype=np.uint8)

    eff_tile, stride, xs, ys = compute_tile_grid(orig_w, orig_h, tile_size)
    coords: list[tuple[int, int]] = [(x, y) for y in ys for x in xs]

    tile_tensors: list[np.ndarray] = []
    for x, y in coords:
        crop = rgb_pil.crop((x, y, x + eff_tile, y + eff_tile)).resize(
            (INPUT_SIZE, INPUT_SIZE), Image.BICUBIC
        )
        arr = np.array(crop, dtype=np.float32) / 255.0
        tile_tensors.append(np.transpose(arr, (2, 0, 1)))

    batch = ((np.stack(tile_tensors, axis=0) - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    t0 = time.perf_counter()
    probs, cams, demo_mode = _run_onnx_batched(sess, batch)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Smooth raised-Hann window to blend overlapping tiles without visible seams
    if eff_tile > 1:
        win_1d = np.hanning(eff_tile).astype(np.float32) + 0.02
    else:
        win_1d = np.ones((1,), dtype=np.float32)
    win_2d = np.outer(win_1d, win_1d)

    accum = np.zeros((orig_h, orig_w), dtype=np.float32)
    weight_sum = np.zeros((orig_h, orig_w), dtype=np.float32)

    for (x, y), prob_t, cam_t in zip(coords, probs, cams):
        cam_up = cv2.resize(cam_t.astype(np.float32), (eff_tile, eff_tile), interpolation=cv2.INTER_CUBIC)
        cam_up = np.clip(cam_up, 0.0, 1.0)
        tile_score = float(prob_t) * (0.45 + 0.55 * cam_up)
        accum[y : y + eff_tile, x : x + eff_tile] += tile_score * win_2d
        weight_sum[y : y + eff_tile, x : x + eff_tile] += win_2d

    stitched_map = np.divide(accum, np.maximum(weight_sum, 1e-6))

    display_orig = _resize_for_display(orig_np)
    display_map = cv2.resize(
        stitched_map,
        (display_orig.shape[1], display_orig.shape[0]),
        interpolation=cv2.INTER_AREA if max(orig_w, orig_h) > MAX_DISPLAY_SIDE else cv2.INTER_LINEAR,
    )
    overlay_rgb, cam_active, cam_max = render_heatmap_overlay(
        display_orig, display_map, alpha=0.50, draw_center_box=False
    )

    mean_prob = float(probs.mean())
    max_prob = float(probs.max())
    top_k = min(3, len(probs))
    top_prob = float(np.sort(probs)[-top_k:].mean())
    positive_tiles = int((probs >= 0.5).sum())

    note: Optional[str] = None
    if demo_mode:
        note = "Demo mode: model.onnx is not loaded."
    elif not cam_active:
        note = (
            "No positive cancer activation detected across all tiles (max score < 0.05). "
            "Showing the clean image without a blue wash."
        )

    return {
        "probability": round(top_prob, 4),
        "prediction": "Cancer" if top_prob >= 0.5 else "Non-Cancer",
        "latency_ms": latency_ms,
        "demo_mode": demo_mode,
        "inference_mode": "tile",
        "input_width": orig_w,
        "input_height": orig_h,
        "tile_size": eff_tile,
        "stride": stride,
        "num_tiles": len(coords),
        "positive_tiles": positive_tiles,
        "mean_probability": round(mean_prob, 4),
        "max_probability": round(max_prob, 4),
        "cam_active": cam_active,
        "cam_max": round(cam_max, 4),
        "status_note": note,
        "original_image": to_base64_png(display_orig),
        "gradcam_image": to_base64_png(overlay_rgb),
    }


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
async def predict(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    tile_size: int = Form(DEFAULT_TILE_SIZE),
) -> JSONResponse:
    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    mode_norm = mode.strip().lower()
    if mode_norm not in {"auto", "patch", "tile"}:
        raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'. Use auto, patch, or tile.")

    eff_requested_tile = max(MIN_TILE_SIZE, min(MAX_TILE_SIZE, int(tile_size)))
    orig_w, orig_h = pil_img.size
    use_tiling = mode_norm == "tile" or (
        mode_norm == "auto" and max(orig_w, orig_h) > AUTO_TILE_THRESHOLD
    )

    sess = get_session()
    if use_tiling:
        return JSONResponse(run_tiled_inference(pil_img, sess, eff_requested_tile))

    input_tensor, display_rgb = preprocess_image(pil_img)

    t0 = time.perf_counter()
    probs, cams, demo_mode = _run_onnx_batched(sess, input_tensor)
    prob = float(probs[0])
    cam_map = cams[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    overlay_rgb, cam_active, cam_max = render_heatmap_overlay(
        display_rgb, cam_map, alpha=0.45, draw_center_box=True
    )
    note: Optional[str] = None
    if demo_mode:
        note = "Demo mode: model.onnx is not loaded."
    elif not cam_active:
        note = (
            "No positive cancer activation detected (Grad-CAM max = 0.00). "
            "Positive-class Grad-CAM applies ReLU, so strongly Non-Cancer inputs produce an all-zero map. "
            "Showing the clean image without a misleading blue wash."
        )

    return JSONResponse(
        {
            "probability": round(prob, 4),
            "prediction": "Cancer" if prob >= 0.5 else "Non-Cancer",
            "latency_ms": latency_ms,
            "demo_mode": demo_mode,
            "inference_mode": "patch",
            "input_width": orig_w,
            "input_height": orig_h,
            "tile_size": INPUT_SIZE,
            "stride": None,
            "num_tiles": 1,
            "positive_tiles": 1 if prob >= 0.5 else 0,
            "mean_probability": round(prob, 4),
            "max_probability": round(prob, 4),
            "cam_active": cam_active,
            "cam_max": round(cam_max, 4),
            "status_note": note,
            "original_image": to_base64_png(display_rgb),
            "gradcam_image": to_base64_png(overlay_rgb),
        }
    )
