"""Unit tests for Vision Transformer attention rollout math and backbone specs."""

from __future__ import annotations

import unittest

import numpy as np

from src.models.factory import SUPPORTED_BACKBONES, get_backbone_spec, list_backbones
from src.xai.explain import compute_attention_rollout, extract_cls_attention_map


class TestXAIAndBackbones(unittest.TestCase):
    def test_supported_backbones_present(self) -> None:
        expected = {
            "resnet50",
            "convnext_tiny",
            "vit_small_patch16_224",
            "swin_tiny_patch4_window7_224",
        }
        self.assertEqual(set(list_backbones()), expected)
        self.assertEqual(get_backbone_spec("resnet50").family, "cnn")
        self.assertEqual(get_backbone_spec("vit_small_patch16_224").family, "transformer")
        self.assertIn("swin_tiny_patch4_window7_224", SUPPORTED_BACKBONES)

    def test_attention_rollout_shape_and_row_stochasticity(self) -> None:
        rng = np.random.default_rng(12)
        num_layers, num_heads, num_tokens = 4, 6, 17  # 1 CLS + 4x4 patches
        attentions = []
        for _ in range(num_layers):
            raw = rng.uniform(0.01, 1.0, size=(num_heads, num_tokens, num_tokens))
            raw /= raw.sum(axis=-1, keepdims=True)
            attentions.append(raw)

        for fusion in ("mean", "max", "min"):
            rollout = compute_attention_rollout(
                attentions, head_fusion=fusion, discard_ratio=0.1, add_residual=True
            )
            self.assertEqual(rollout.shape, (num_tokens, num_tokens))
            self.assertTrue(np.all(rollout >= 0.0))
            self.assertTrue(np.allclose(rollout.sum(axis=-1), 1.0, atol=1e-9))

    def test_extract_cls_attention_map_shape_and_bounds(self) -> None:
        num_tokens = 17  # 1 CLS + 16 patches (4x4 grid)
        mat = np.eye(num_tokens, dtype=np.float64)
        mat[0, 1:] = np.linspace(0.0, 1.0, num_tokens - 1)
        mat /= mat.sum(axis=-1, keepdims=True)

        patch_map = extract_cls_attention_map(mat)
        self.assertEqual(patch_map.shape, (4, 4))
        self.assertAlmostEqual(float(patch_map.min()), 0.0, places=6)
        self.assertAlmostEqual(float(patch_map.max()), 1.0, places=6)

    def test_attention_rollout_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            compute_attention_rollout([])
        with self.assertRaises(ValueError):
            compute_attention_rollout([np.eye(5)], head_fusion="sum")
        with self.assertRaises(ValueError):
            compute_attention_rollout([np.ones((4, 5))])


if __name__ == "__main__":
    unittest.main()
