from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import load_config
from data import RecipDTIDataset, collate_batch, read_samples
from metrics import classification_metrics
from model import RecipDTI
from split import EvaluationSetting, default_split_path, load_or_create_split
from utils import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a RecipDTI checkpoint on prepared feature caches.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--setting", choices=("E1", "E2", "E3", "E4"), default="E1")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--split", default=None)
    return parser.parse_args()


@torch.inference_mode()
def evaluate(model: RecipDTI, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items() if isinstance(value, torch.Tensor)}
        logits = model(
            batch["fragment_features"],
            batch["residue_features"],
            batch["fragment_mask"],
            batch["residue_mask"],
        )["logits"]
        labels.append(batch["label"].cpu().numpy())
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return dict(classification_metrics(np.concatenate(labels), np.concatenate(probabilities)))


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset=getattr(args, "dataset", None), setting=getattr(args, "setting", None))
    seed = args.seed if args.seed is not None else config.train.seeds[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = Path(args.data) if args.data else config.project_dir / "data" / f"{args.dataset}.tsv"
    cache_dir = Path(args.cache_dir) if args.cache_dir else config.project_dir / "cache" / args.dataset
    split_path = (
        Path(args.split)
        if args.split
        else default_split_path(config.project_dir, args.dataset, EvaluationSetting(args.setting), seed)
    )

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
    dataset = RecipDTIDataset(samples, cache_dir, split["test"])
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=collate_batch,
    )

    checkpoint = load_checkpoint(args.checkpoint, device)
    model = RecipDTI(
        fragment_dim=int(checkpoint["fragment_dim"]),
        residue_dim=int(checkpoint["residue_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
        selected_pairs=int(checkpoint["selected_pairs"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])

    metrics = evaluate(model, loader, device)
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()
