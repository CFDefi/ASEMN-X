"""Checkpointing — save/resume model, optimizer, and scheduler state.

Features:
  - Full state dict serialization (model + optimizer + step + config)
  - Auto-save every N steps with last-K retention
  - Safe atomic writes (write to temp, rename)
"""

from __future__ import annotations

import os
import json
import shutil
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    path: str,
    config: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> str:
    """Save a training checkpoint.

    Args:
        model: model to save
        optimizer: optimizer to save
        step: current training step
        path: directory to save into
        config: optional config dict to embed
        extra: optional extra metadata

    Returns:
        Path to saved checkpoint file
    """
    os.makedirs(path, exist_ok=True)
    ckpt_name = f"checkpoint_{step:08d}.pt"
    ckpt_path = os.path.join(path, ckpt_name)
    tmp_path = ckpt_path + ".tmp"

    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
    }
    if config is not None:
        state["config"] = config
    if extra is not None:
        state["extra"] = extra

    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_path)

    # Write latest pointer
    latest_path = os.path.join(path, "latest.json")
    with open(latest_path, "w") as f:
        json.dump({"checkpoint": ckpt_name, "step": step}, f)

    logger.info(f"Saved checkpoint: {ckpt_path} (step {step})")
    return ckpt_path


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> int:
    """Load a checkpoint, returning the step number.

    If path is a directory, loads the latest checkpoint.
    If path is a file, loads that specific checkpoint.

    Args:
        path: checkpoint file or directory
        model: model to load state into
        optimizer: optional optimizer to load state into
        device: device to map tensors to

    Returns:
        Training step from checkpoint
    """
    if os.path.isdir(path):
        latest_path = os.path.join(path, "latest.json")
        if not os.path.exists(latest_path):
            raise FileNotFoundError(f"No latest.json in {path}")
        with open(latest_path) as f:
            info = json.load(f)
        path = os.path.join(path, info["checkpoint"])

    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    step = state.get("step", 0)
    logger.info(f"Loaded checkpoint: {path} (step {step})")
    return step


def prune_checkpoints(path: str, keep_last: int = 3) -> list[str]:
    """Keep only the last K checkpoints, delete older ones.

    Args:
        path: checkpoint directory
        keep_last: number of recent checkpoints to retain

    Returns:
        List of deleted checkpoint paths
    """
    if not os.path.isdir(path):
        return []

    ckpts = sorted(
        [f for f in os.listdir(path) if f.startswith("checkpoint_") and f.endswith(".pt")],
        key=lambda x: int(x.split("_")[1].split(".")[0]),
    )

    deleted = []
    for ckpt in ckpts[:-keep_last]:
        full = os.path.join(path, ckpt)
        os.remove(full)
        deleted.append(full)
        logger.info(f"Pruned old checkpoint: {full}")

    return deleted


class CheckpointManager:
    """Manages periodic auto-saving and pruning.

    Args:
        save_dir: directory for checkpoints
        save_every: save every N optimizer steps
        keep_last: number of checkpoints to retain
    """

    def __init__(
        self,
        save_dir: str,
        save_every: int = 1000,
        keep_last: int = 3,
    ):
        self.save_dir = save_dir
        self.save_every = save_every
        self.keep_last = keep_last

    def should_save(self, step: int) -> bool:
        return step > 0 and step % self.save_every == 0

    def save_if_due(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        step: int,
        config: Optional[dict] = None,
    ) -> Optional[str]:
        if not self.should_save(step):
            return None
        path = save_checkpoint(model, optimizer, step, self.save_dir, config)
        prune_checkpoints(self.save_dir, self.keep_last)
        return path
