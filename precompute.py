from __future__ import annotations

import argparse
from pathlib import Path

from config import load_config
from data import read_samples
from encoders import EncoderSettings, RecipDTIFeatureExtractor, write_cache_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--data", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, dataset=getattr(args, "dataset", None), setting=getattr(args, "setting", None))
    samples = read_samples(Path(args.data))
    settings = EncoderSettings(
        molecule_model=config.encoder.molecule_model,
        protein_model=config.encoder.protein_model,
        max_fragment_tokens=config.encoder.max_fragment_tokens,
        max_protein_residues=config.encoder.max_protein_residues,
        fragment_batch_size=config.encoder.fragment_batch_size,
        protein_batch_size=config.encoder.protein_batch_size,
        cache_dtype=config.encoder.cache_dtype,
    )
    extractor = RecipDTIFeatureExtractor(settings, args.cache_dir, args.device)
    extractor.encode_samples(samples, overwrite=args.overwrite)
    write_cache_index(args.cache_dir)


if __name__ == "__main__":
    main()
