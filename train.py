from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from config import load_config
from data import build_loaders, read_samples
from metrics import classification_metrics
from model import RecipDTI
from split import EvaluationSetting, default_split_path, load_or_create_split
from utils import save_checkpoint, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--setting", choices=("E1", "E2", "E3", "E4"), default="E1")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def train_epoch(
    model: RecipDTI,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_items = 0
    for batch in loader:
        batch = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            batch["fragment_features"],
            batch["residue_features"],
            batch["fragment_mask"],
            batch["residue_mask"],
        )["logits"]
        loss = criterion(logits, batch["label"])
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * int(batch["label"].numel())
        total_items += int(batch["label"].numel())
    return total_loss / max(total_items, 1)


@torch.inference_mode()
def evaluate_epoch(model: RecipDTI, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        batch = _to_device(batch, device)
        logits = model(
            batch["fragment_features"],
            batch["residue_features"],
            batch["fragment_mask"],
            batch["residue_mask"],
        )["logits"]
        labels.append(batch["label"].detach().cpu().numpy())
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
    return dict(classification_metrics(np.concatenate(labels), np.concatenate(probabilities)))


def _metric_for_selection(metrics: dict[str, float]) -> float:
    value = metrics.get("AUPRC", float("nan"))
    if math.isnan(value):
        value = metrics.get("Accuracy", 0.0)
    return float(value)


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset=getattr(args, "dataset", None), setting=getattr(args, "setting", None))
    seed = args.seed if args.seed is not None else config.train.seeds[0]
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(args.data) if args.data else config.project_dir / "data" / f"{args.dataset}.tsv"
    cache_dir = Path(args.cache_dir) if args.cache_dir else config.project_dir / "cache" / args.dataset
    split_path = (
        Path(args.split)
        if args.split
        else default_split_path(config.project_dir, args.dataset, EvaluationSetting(args.setting), seed)
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else config.project_dir / "outputs" / args.dataset / args.setting / f"seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = read_samples(data_path)
    split = load_or_create_split(
        split_path if split_path.exists() else None,
        samples,
        EvaluationSetting(args.setting),
        seed,
        config.split.train,
        config.split.validation,
        config.split.test,
    )
    train_loader, val_loader, test_loader = build_loaders(
        samples,
        split,
        cache_dir,
        batch_size=config.train.batch_size,
        num_workers=config.train.num_workers,
    )

    first_item = train_loader.dataset[0]
    fragment_dim = int(first_item["fragment_features"].shape[-1])
    residue_dim = int(first_item["residue_features"].shape[-1])
    model = RecipDTI(
        fragment_dim=fragment_dim,
        residue_dim=residue_dim,
        hidden_dim=config.model.hidden_dim,
        dropout=config.model.dropout,
        selected_pairs=config.model.selected_pairs,
    ).to(device)

    if config.train.optimizer.lower() != "adamw":
        raise ValueError("optimizer must be AdamW")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.learning_rate)

    best_score = float("-inf")
    best_path = output_dir / "best.pt"
    for epoch in range(1, config.train.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        validation = evaluate_epoch(model, val_loader, device)
        score = _metric_for_selection(validation)
        print(
            f"Epoch {epoch:03d} | loss={loss:.6f} | "
            f"val_AUROC={validation['AUROC']:.4f} | val_AUPRC={validation['AUPRC']:.4f}"
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "fragment_dim": fragment_dim,
                    "residue_dim": residue_dim,
                    "hidden_dim": config.model.hidden_dim,
                    "dropout": config.model.dropout,
                    "selected_pairs": config.model.selected_pairs,
                    "dataset": args.dataset,
                    "setting": args.setting,
                    "seed": seed,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate_epoch(model, test_loader, device)
    print("Test metrics")
    for name, value in test_metrics.items():
        print(f"{name}: {value:.6f}")
    print(f"Checkpoint: {best_path}")


if __name__ == "__main__":
    main()
