"""FastAPI inference service with ONNX Runtime loading and XAI endpoint stubs."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.calibration.temperature import softmax
from src.evaluation.metrics import compute_ood_entropy
from src.models.factory import SUPPORTED_BACKBONES, list_backbones

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class PredictResponse(BaseModel):
    predicted_class: int
    label: str
    confidence: float
    ood_entropy: float
    temperature: float
    probabilities: Dict[str, float]


class ExplainResponse(BaseModel):
    predicted_class: int
    label: str
    method: str
    heatmap_shape: List[int]
    heatmap_summary: Dict[str, float]


class ONNXInferenceEngine:
    """Thin wrapper around onnxruntime.InferenceSession for calibrated inference."""

    def __init__(self, model_path: Optional[str] = None, temperature: float = 1.0) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.temperature = float(temperature)
        self.session = None
        self.input_name: Optional[str] = None
        self.class_names: List[str] = [
            c.strip() for c in os.getenv("CLASS_NAMES", "").split(",") if c.strip()
        ]
        if self.model_path and self.model_path.exists():
            self._load()

    def _load(self) -> None:
        import onnxruntime as ort

        assert self.model_path is not None
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    @property
    def is_ready(self) -> bool:
        return self.session is not None and self.input_name is not None

    def preprocess(self, raw_bytes: bytes, size: int = 224) -> np.ndarray:
        from PIL import Image

        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((size, size))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))[None, ...]
        return (chw - IMAGENET_MEAN) / IMAGENET_STD

    def predict_logits(self, tensor: np.ndarray) -> np.ndarray:
        if not self.is_ready:
            raise HTTPException(
                status_code=503,
                detail="No ONNX model loaded. Set MODEL_ONNX_PATH to a valid exported .onnx artifact.",
            )
        assert self.session is not None and self.input_name is not None
        outputs = self.session.run(None, {self.input_name: tensor.astype(np.float32)})
        return np.asarray(outputs[0], dtype=np.float64)


app = FastAPI(
    title="XAI-Vision-Transformer-MedBench API",
    version="0.1.0",
    description="Calibrated ONNX medical image inference and explainability service.",
)

engine = ONNXInferenceEngine(
    model_path=os.getenv("MODEL_ONNX_PATH"),
    temperature=float(os.getenv("CALIBRATION_TEMPERATURE", "1.0")),
)


@app.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": engine.is_ready,
        "model_path": str(engine.model_path) if engine.model_path else None,
        "calibration_temperature": engine.temperature,
    }


@app.get("/backbones")
def backbones() -> Dict[str, object]:
    return {
        "count": len(SUPPORTED_BACKBONES),
        "backbones": list_backbones(),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    raw = await file.read()
    tensor = engine.preprocess(raw)
    logits = engine.predict_logits(tensor)
    probs = softmax(logits / engine.temperature, axis=-1)[0]
    pred_idx = int(np.argmax(probs))
    entropy = float(compute_ood_entropy(probs[None, ...])[0])
    labels = engine.class_names or [f"class_{i}" for i in range(probs.size)]
    label = labels[pred_idx] if pred_idx < len(labels) else f"class_{pred_idx}"

    return PredictResponse(
        predicted_class=pred_idx,
        label=label,
        confidence=float(probs[pred_idx]),
        ood_entropy=entropy,
        temperature=engine.temperature,
        probabilities={
            (labels[i] if i < len(labels) else f"class_{i}"): float(probs[i])
            for i in range(probs.size)
        },
    )


@app.post("/explain", response_model=ExplainResponse)
async def explain(
    file: UploadFile = File(...),
    method: str = "grad_cam",
) -> ExplainResponse:
    if method not in {"grad_cam", "integrated_gradients", "attention_rollout"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported method. Choose from: grad_cam, integrated_gradients, attention_rollout.",
        )

    raw = await file.read()
    tensor = engine.preprocess(raw)
    logits = engine.predict_logits(tensor)
    probs = softmax(logits / engine.temperature, axis=-1)[0]
    pred_idx = int(np.argmax(probs))
    labels = engine.class_names or [f"class_{i}" for i in range(probs.size)]
    label = labels[pred_idx] if pred_idx < len(labels) else f"class_{pred_idx}"

    # Return structured metadata indicating that full gradient/attention attribution
    # requires attaching a PyTorch checkpoint (ONNX graphs omit backward hooks).
    return ExplainResponse(
        predicted_class=pred_idx,
        label=label,
        method=method,
        heatmap_shape=[int(tensor.shape[-2]), int(tensor.shape[-1])],
        heatmap_summary={
            "note_requires_pytorch_checkpoint": 1.0,
            "predicted_confidence": float(probs[pred_idx]),
        },
    )
