"""Reproducible CLI benchmarking CNN vs. Vision Transformer backbones.

Usage (real dataset):
    python3 -m src.training.benchmark \
        --dataset-dir data/medmnist_folder \
        --backbones resnet50 convnext_tiny vit_small_patch16_224 swin_tiny_patch4_window7_224 \
        --epochs 10 --output-json outputs/benchmark.json --output-md outputs/benchmark.md

Usage (calibration pipeline smoke check with synthetic logits):
    python3 -m src.training.benchmark --dry-run --output-json outputs/smoke.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.calibration.temperature import TemperatureScaler
from src.evaluation.metrics import evaluate_predictions
from src.models.factory import build_backbone, get_backbone_spec, list_backbones


def set_seed(seed: int) -> None:
    """Fix RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def format_markdown_summary(results: List[Dict[str, Any]]) -> str:
    """Render benchmark results as a Markdown comparison table."""
    header = (
        "| Backbone | Family | AUROC | Macro-F1 | ECE (Raw) | ECE (Cal.) | "
        "Brier (Cal.) | Optimal T |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for item in results:
        raw = item["uncalibrated"]
        cal = item["calibrated"]
        auroc = cal["macro_auroc"]
        auroc_str = f"{auroc:.4f}" if auroc is not None else "n/a"
        rows.append(
            f"| `{item['backbone']}` | {item['family']} | {auroc_str} | "
            f"{cal['macro_f1']:.4f} | {raw['ece']:.4f} | {cal['ece']:.4f} | "
            f"{cal['brier_score']:.4f} | {item['optimal_temperature']:.3f} |"
        )
    return "\n".join([header, *rows]) + "\n"


def _run_dry_smoke_test(backbones: List[str], num_classes: int, seed: int) -> Dict[str, Any]:
    """Verify calibration/evaluation pipeline end-to-end without downloading weights."""
    rng = np.random.default_rng(seed)
    n_samples = 240
    results: List[Dict[str, Any]] = []

    for name in backbones:
        spec = get_backbone_spec(name)
        labels = rng.integers(0, num_classes, size=n_samples)
        logits = rng.normal(0.0, 1.0, size=(n_samples, num_classes))
        logits[np.arange(n_samples), labels] += 2.2
        logits *= 2.5  # intentionally overconfident to validate temperature scaling

        raw_metrics = evaluate_predictions(logits, labels, n_bins=15)
        scaler = TemperatureScaler().fit(logits, labels)
        cal_metrics = evaluate_predictions(logits, labels, n_bins=15, temperature=scaler.temperature)

        results.append(
            {
                "backbone": name,
                "family": spec.family,
                "default_target_layer": spec.default_target_layer,
                "optimal_temperature": scaler.temperature,
                "uncalibrated": raw_metrics,
                "calibrated": cal_metrics,
            }
        )

    return {
        "synthetic_smoke_test": True,
        "note": "Synthetic overconfident logits used solely for pipeline verification; NOT medical benchmark results.",
        "seed": seed,
        "num_classes": num_classes,
        "results": results,
    }


def _train_and_eval_backbone(
    name: str,
    dataset_dir: Path,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device_name: str,
    pretrained: bool,
) -> Dict[str, Any]:
    """Fine-tune and evaluate one backbone on an ImageFolder dataset (train/ & val/)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    spec = get_backbone_spec(name)
    device = torch.device(device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    train_tf = transforms.Compose(
        [
            transforms.Resize((spec.input_size[1], spec.input_size[2])),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((spec.input_size[1], spec.input_size[2])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(dataset_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(dataset_dir / "val", transform=val_tf)
    inferred_classes = num_classes if num_classes > 0 else len(train_ds.classes)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = build_backbone(name, num_classes=inferred_classes, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for _epoch in range(epochs):
        model.train()
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()

    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            all_logits.append(model(images).cpu().numpy())
            all_labels.append(targets.numpy())

    val_logits = np.concatenate(all_logits, axis=0)
    val_labels = np.concatenate(all_labels, axis=0)

    raw_metrics = evaluate_predictions(val_logits, val_labels, n_bins=15)
    scaler = TemperatureScaler().fit(val_logits, val_labels)
    cal_metrics = evaluate_predictions(val_logits, val_labels, n_bins=15, temperature=scaler.temperature)

    return {
        "backbone": name,
        "family": spec.family,
        "default_target_layer": spec.default_target_layer,
        "epochs": epochs,
        "optimal_temperature": scaler.temperature,
        "uncalibrated": raw_metrics,
        "calibrated": cal_metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CNN vs. ViT/Swin backbones.")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list_backbones(),
        choices=list_backbones(),
        help="Backbone identifiers to benchmark.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Path containing train/ and val/ ImageFolder subdirectories.",
    )
    parser.add_argument("--num-classes", type=int, default=4, help="Number of classes (dry-run or override).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic calibration smoke test only.")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/benchmark_results.json"))
    parser.add_argument("--output-md", type=Path, default=Path("outputs/benchmark_summary.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.dry_run:
        payload = _run_dry_smoke_test(args.backbones, args.num_classes, args.seed)
    else:
        if args.dataset_dir is None or not args.dataset_dir.exists():
            raise SystemExit(
                "Error: --dataset-dir must point to an existing folder with train/ and val/ "
                "subdirectories (or pass --dry-run for a pipeline smoke check)."
            )
        results = [
            _train_and_eval_backbone(
                name=name,
                dataset_dir=args.dataset_dir,
                num_classes=args.num_classes,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device_name=args.device,
                pretrained=not args.no_pretrained,
            )
            for name in args.backbones
        ]
        payload = {
            "synthetic_smoke_test": False,
            "dataset_dir": str(args.dataset_dir),
            "seed": args.seed,
            "epochs": args.epochs,
            "results": results,
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = format_markdown_summary(payload["results"])
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
