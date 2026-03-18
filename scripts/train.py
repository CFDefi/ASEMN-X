"""ASEMN-X training script.

Usage:
    python scripts/train.py --config configs/scale/tiny.yaml
    python scripts/train.py --config configs/scale/small.yaml --device cuda
    python scripts/train.py --config configs/default.yaml --data synthetic --steps 1000
    python scripts/train.py --config configs/scale/tiny.yaml --resume runs/checkpoints
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from asemnx.config import ASEMNXConfig
from asemnx.model import ASEMNXModel
from asemnx.training.trainer import ASEMNXTrainer
from asemnx.data.dataset import ASEMNXDataset
from asemnx.data.tokenizer_wrapper import create_tokenizer
from asemnx.data.sampler import create_dataloader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("train")


def main():
    parser = argparse.ArgumentParser(description="Train ASEMN-X")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--data", default="synthetic", help="Data source (synthetic, path, or HF dataset)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=None, help="Override max_steps")
    parser.add_argument("--log-dir", default="runs", help="Logging directory")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from")
    parser.add_argument("--tokenizer", default="simple", choices=["simple", "tiktoken", "sentencepiece"])
    args = parser.parse_args()

    # Load config
    config = ASEMNXConfig.from_yaml(args.config)
    if args.steps:
        config.training.max_steps = args.steps

    logger.info(f"Config loaded: d_model={config.d_model}, vocab={config.vocab_size}")

    # Build model
    model = ASEMNXModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model created: {total_params:,} parameters")

    # Build tokenizer and dataset
    tokenizer = create_tokenizer(args.tokenizer, vocab_size=config.vocab_size)
    dataset = ASEMNXDataset(
        tokenizer=tokenizer,
        max_seq_len=config.max_seq_len,
        source=args.data,
        packing=True,
    )

    dataloader = create_dataloader(
        dataset,
        batch_size=config.training.batch_size,
        max_seq_len=config.max_seq_len,
    )

    # Build trainer
    trainer = ASEMNXTrainer(
        model=model,
        config=config,
        device=args.device,
        log_dir=args.log_dir,
        resume_from=args.resume,
    )

    logger.info(f"Training on {args.device} for {config.training.max_steps} steps")

    # Train
    metrics = trainer.train_epoch(dataloader)

    logger.info(f"Training complete: {metrics}")

    # Final save
    path = trainer.save()
    logger.info(f"Final checkpoint: {path}")


if __name__ == "__main__":
    main()
