"""ASEMN-X profiling script.

Usage:
    python scripts/profile.py --config configs/scale/tiny.yaml
    python scripts/profile.py --config configs/scale/medium.yaml --device cuda
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from asemnx.config import ASEMNXConfig
from asemnx.model import ASEMNXModel
from asemnx.eval.profiler import ModelProfiler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("profile")


def main():
    parser = argparse.ArgumentParser(description="Profile ASEMN-X model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--seq-lengths", nargs="+", type=int, default=[64, 128, 256])
    args = parser.parse_args()

    config = ASEMNXConfig.from_yaml(args.config)
    model = ASEMNXModel(config)
    logger.info(f"Model created: {sum(p.numel() for p in model.parameters()):,} params")

    profiler = ModelProfiler(model, device=args.device)
    result = profiler.full_profile(
        batch_sizes=args.batch_sizes,
        seq_lengths=args.seq_lengths,
        vocab_size=config.vocab_size,
    )

    print("\n" + result.summary())


if __name__ == "__main__":
    main()
