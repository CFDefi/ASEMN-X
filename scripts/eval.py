"""ASEMN-X evaluation script.

Usage:
    python scripts/eval.py --config configs/scale/tiny.yaml --checkpoint runs/checkpoints
    python scripts/eval.py --config configs/default.yaml --benchmark gsm8k arc mmlu
    python scripts/eval.py --config configs/scale/small.yaml --samples 500
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from asemnx.config import ASEMNXConfig
from asemnx.model import ASEMNXModel
from asemnx.training.checkpointing import load_checkpoint
from asemnx.eval.benchmarks import ASEMNXEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("eval")


def main():
    parser = argparse.ArgumentParser(description="Evaluate ASEMN-X")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint to load")
    parser.add_argument("--benchmark", nargs="+", default=["gsm8k", "arc", "mmlu", "needle"])
    parser.add_argument("--samples", type=int, default=100, help="Max samples per benchmark")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="eval_results.json", help="Output file")
    args = parser.parse_args()

    # Load config and model
    config = ASEMNXConfig.from_yaml(args.config)
    model = ASEMNXModel(config)

    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, device=args.device)
        logger.info(f"Loaded checkpoint: {args.checkpoint}")

    model = model.to(args.device)

    # Evaluate
    evaluator = ASEMNXEvaluator(model, device=args.device)
    results = evaluator.run_all(benchmarks=args.benchmark, max_samples=args.samples)

    # Print results
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    for name, result in results.items():
        print(f"\n{result.summary()}")
    print("=" * 60)

    # Save
    import json
    output = {}
    for name, result in results.items():
        output[name] = {
            "accuracy": result.accuracy,
            "total": result.total,
            "correct": result.correct,
            "per_category": result.per_category,
        }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
