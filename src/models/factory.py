"""Unified vision backbone factory wrapping timm plus ONNX export helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class BackboneSpec:
    """Metadata describing a supported CNN or Vision Transformer backbone."""

    name: str
    family: str  # "cnn" | "transformer"
    input_size: Tuple[int, int, int]
    default_target_layer: str
    description: str


SUPPORTED_BACKBONES: Dict[str, BackboneSpec] = {
    "resnet50": BackboneSpec(
        name="resnet50",
        family="cnn",
        input_size=(3, 224, 224),
        default_target_layer="layer4",
        description="Classic residual CNN baseline with strong inductive bias.",
    ),
    "convnext_tiny": BackboneSpec(
        name="convnext_tiny",
        family="cnn",
        input_size=(3, 224, 224),
        default_target_layer="stages.3",
        description="Modernized pure-CNN architecture inspired by Vision Transformers.",
    ),
    "vit_small_patch16_224": BackboneSpec(
        name="vit_small_patch16_224",
        family="transformer",
        input_size=(3, 224, 224),
        default_target_layer="blocks.11.norm1",
        description="Standard isotropic Vision Transformer (16x16 patches).",
    ),
    "swin_tiny_patch4_window7_224": BackboneSpec(
        name="swin_tiny_patch4_window7_224",
        family="transformer",
        input_size=(3, 224, 224),
        default_target_layer="layers.3.blocks.1.norm1",
        description="Hierarchical shifted-window Vision Transformer.",
    ),
}


def list_backbones() -> List[str]:
    """Return all supported timm backbone identifiers."""
    return list(SUPPORTED_BACKBONES.keys())


def get_backbone_spec(name: str) -> BackboneSpec:
    """Fetch metadata for a supported backbone identifier."""
    if name not in SUPPORTED_BACKBONES:
        supported = ", ".join(list_backbones())
        raise ValueError(f"Unsupported backbone '{name}'. Supported: {supported}")
    return SUPPORTED_BACKBONES[name]


def build_backbone(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    in_chans: int = 3,
    drop_rate: float = 0.0,
) -> Any:
    """Instantiate a timm backbone configured for medical image classification.

    Raises:
        ImportError: If PyTorch or timm is not installed in the current environment.
        ValueError: If `name` is not in SUPPORTED_BACKBONES or `num_classes` < 1.
    """
    get_backbone_spec(name)
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")

    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required to build backbones. Install with `pip install timm torch`."
        ) from exc

    return timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=num_classes,
        in_chans=in_chans,
        drop_rate=drop_rate,
    )


def export_to_onnx(
    model: Any,
    output_path: str | Path,
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> Path:
    """Export a PyTorch model to ONNX format with optional dynamic batch axis.

    Args:
        model: Trained PyTorch `nn.Module`.
        output_path: Destination `.onnx` file path.
        input_shape: Dummy input tensor shape `(batch, channels, height, width)`.
        opset_version: ONNX opset version.
        dynamic_batch: If True, mark dimension 0 as dynamic for input and output.

    Returns:
        Resolved `Path` to the written ONNX artifact.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to export models to ONNX. Install with `pip install torch onnx`."
        ) from exc

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_shape, device=device)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        }

    torch.onnx.export(
        model,
        dummy_input,
        str(destination),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
    )
    return destination.resolve()
