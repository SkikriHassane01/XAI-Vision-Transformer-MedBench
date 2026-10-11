"""Explainability utilities: Grad-CAM, Integrated Gradients, and ViT Attention Rollout."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


def _normalize_heatmap(heatmap: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalize an attribution array into [0, 1]."""
    arr = np.asarray(heatmap, dtype=np.float64)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if max_val - min_val < eps:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - min_val) / (max_val - min_val)


def compute_attention_rollout(
    attentions: Sequence[np.ndarray],
    head_fusion: str = "mean",
    discard_ratio: float = 0.0,
    add_residual: bool = True,
) -> np.ndarray:
    """Compute Vision Transformer attention rollout across transformer blocks.

    Implements recursive matrix multiplication of residual-augmented attention
    maps following Abnar & Zuidema (2020), "Quantifying Attention Flow in
    Transformers".

    Args:
        attentions: Sequence of per-layer attention arrays. Each element must
            have shape `(num_heads, num_tokens, num_tokens)` or
            `(num_tokens, num_tokens)`.
        head_fusion: How to aggregate attention heads: `"mean"`, `"max"`, or `"min"`.
        discard_ratio: Fraction in `[0, 1)` of lowest off-diagonal weights to zero
            out per layer before adding the residual connection.
        add_residual: If True, add the identity matrix to model skip connections.

    Returns:
        Normalized joint attention matrix of shape `(num_tokens, num_tokens)`.
    """
    if not attentions:
        raise ValueError("attentions must be a non-empty sequence of arrays.")
    if head_fusion not in {"mean", "max", "min"}:
        raise ValueError(f"Unsupported head_fusion '{head_fusion}'. Use mean, max, or min.")
    if not (0.0 <= discard_ratio < 1.0):
        raise ValueError(f"discard_ratio must be in [0, 1), got {discard_ratio}.")

    rollout: Optional[np.ndarray] = None
    expected_tokens: Optional[int] = None

    for layer_idx, raw_attn in enumerate(attentions):
        attn = np.asarray(raw_attn, dtype=np.float64)
        if attn.ndim == 3:
            if head_fusion == "mean":
                fused = attn.mean(axis=0)
            elif head_fusion == "max":
                fused = attn.max(axis=0)
            else:
                fused = attn.min(axis=0)
        elif attn.ndim == 2:
            fused = attn.copy()
        else:
            raise ValueError(
                f"Layer {layer_idx} attention must be 2D or 3D, got shape {attn.shape}."
            )

        if fused.shape[0] != fused.shape[1]:
            raise ValueError(
                f"Layer {layer_idx} attention must be square, got shape {fused.shape}."
            )

        num_tokens = fused.shape[0]
        if expected_tokens is None:
            expected_tokens = num_tokens
        elif num_tokens != expected_tokens:
            raise ValueError(
                f"Inconsistent token count at layer {layer_idx}: "
                f"expected {expected_tokens}, got {num_tokens}."
            )

        fused = np.maximum(fused, 0.0)

        if discard_ratio > 0.0:
            flat = fused.reshape(-1)
            k = int(flat.size * discard_ratio)
            if k > 0:
                threshold_indices = np.argpartition(flat, k)[:k]
                mask = np.ones_like(flat, dtype=np.float64)
                mask[threshold_indices] = 0.0
                fused = (flat * mask).reshape(num_tokens, num_tokens)

        if add_residual:
            eye = np.eye(num_tokens, dtype=np.float64)
            fused = fused + eye

        row_sums = fused.sum(axis=-1, keepdims=True)
        row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
        fused = fused / row_sums

        rollout = fused if rollout is None else fused @ rollout

    assert rollout is not None
    row_sums = rollout.sum(axis=-1, keepdims=True)
    row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
    return rollout / row_sums


def extract_cls_attention_map(
    rollout_matrix: np.ndarray,
    grid_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Convert a `(N, N)` rollout matrix into a normalized 2D spatial patch map.

    Assumes token index 0 is the `[CLS]` token and tokens `1..N-1` correspond
    to the flattened spatial patch grid.
    """
    mat = np.asarray(rollout_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"Expected square matrix with N >= 2, got shape {mat.shape}.")

    cls_to_patches = mat[0, 1:]
    num_patches = cls_to_patches.shape[0]

    if grid_size is None:
        side = int(math.isqrt(num_patches))
        if side * side != num_patches:
            raise ValueError(
                f"Cannot infer square grid for {num_patches} patches; pass grid_size explicitly."
            )
        grid_size = (side, side)
    else:
        if grid_size[0] * grid_size[1] != num_patches:
            raise ValueError(
                f"grid_size {grid_size} does not match {num_patches} patch tokens."
            )

    return _normalize_heatmap(cls_to_patches.reshape(grid_size))


class GradCAM:
    """Hook-based Grad-CAM attribution generator for PyTorch CNN backbones."""

    def __init__(self, model: Any, target_layer: Any) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for GradCAM. Install with `pip install torch`."
            ) from exc

        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[Any] = None
        self._gradients: Optional[Any] = None
        self._handles: List[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: Any, _inputs: Any, output: Any) -> None:
            self._activations = output.detach()

        def backward_hook(_module: Any, _grad_input: Any, grad_output: Any) -> None:
            self._gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        """Detach registered forward and backward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: Any,
        target_class: Optional[int] = None,
        upsample_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Compute a normalized Grad-CAM heatmap for a single image tensor `(1, C, H, W)`."""
        import torch
        import torch.nn.functional as F

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        score = logits[:, target_class].sum()
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        target_hw = upsample_size or (int(input_tensor.shape[-2]), int(input_tensor.shape[-1]))
        cam = F.interpolate(cam, size=target_hw, mode="bilinear", align_corners=False)
        return _normalize_heatmap(cam.squeeze().cpu().numpy())

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.remove_hooks()


class IntegratedGradientsExplainer:
    """Wrapper around Captum's Integrated Gradients for medical imaging attributions."""

    def __init__(self, model: Any) -> None:
        try:
            from captum.attr import IntegratedGradients
        except ImportError as exc:
            raise ImportError(
                "Captum is required for IntegratedGradientsExplainer. "
                "Install with `pip install captum torch`."
            ) from exc

        self.model = model
        self._ig = IntegratedGradients(model)

    def attribute(
        self,
        input_tensor: Any,
        target_class: int,
        n_steps: int = 32,
        baseline: Optional[Any] = None,
    ) -> np.ndarray:
        """Return a normalized 2D magnitude attribution map for `(1, C, H, W)` input."""
        import torch

        self.model.eval()
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)

        attributions = self._ig.attribute(
            input_tensor,
            baselines=baseline,
            target=target_class,
            n_steps=n_steps,
        )
        # Collapse channel axis via L1 magnitude for clean 2D visualization
        attr_map = attributions.squeeze(0).abs().sum(dim=0).detach().cpu().numpy()
        return _normalize_heatmap(attr_map)
