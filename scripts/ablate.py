"""ASEMN-X ablation runner script.

Usage:
    python scripts/ablate.py --config configs/scale/tiny.yaml --steps 500
    python scripts/ablate.py --config configs/scale/small.yaml --output ablation_results/
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from asemnx.config import ASEMNXConfig
from asemnx.eval.ablation_runner import AblationRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("ablate")


def main():
    parser = argparse.ArgumentParser(description="Run ASEMN-X ablation studies")
    parser.add_argument("--config", required=True, help="Base config YAML")
    parser.add_argument("--steps", type=int, default=1000, help="Training steps per ablation")
    parser.add_argument("--samples", type=int, default=50, help="Eval samples per benchmark")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="ablation_results", help="Output directory")
    args = parser.parse_args()

    config = ASEMNXConfig.from_yaml(args.config)

    runner = AblationRunner(
        base_config=config,
        train_steps=args.steps,
        eval_samples=args.samples,
        device=args.device,
        output_dir=args.output,
    )

    logger.info(f"Running {len(runner.ablations)} ablation experiments")
    results = runner.run_all()

    print("\n" + "=" * 60)
    print("  ABLATION SUMMARY")
    print("=" * 60)
    for r in results:
        print(f"\n{r.summary()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
