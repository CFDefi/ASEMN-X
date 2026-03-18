"""Post-training quantization for ASEMN-X.

Supports:
  - INT8 dynamic quantization (torch.quantization)
  - Weight-only quantization (pseudo-GPTQ style)
  - Mixed precision mapping (e.g. attention FP16, experts INT8)
  - Accuracy comparison tool
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class QuantizationResult:
    """Results from quantization."""
    original_size_mb: float
    quantized_size_mb: float
    compression_ratio: float
    method: str


def _compute_model_size(model: nn.Module) -> float:
    """Compute model size in MB."""
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    return total_bytes / 1e6


def quantize_dynamic_int8(model: nn.Module) -> tuple[nn.Module, QuantizationResult]:
    """Apply INT8 dynamic quantization to Linear layers.

    This quantizes weights to INT8 and computes activations in INT8
    at runtime. Best for CPU inference.

    Args:
        model: model to quantize

    Returns:
        (quantized_model, QuantizationResult)
    """
    original_size = _compute_model_size(model)

    quantized = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )

    quantized_size = _compute_model_size(quantized)

    result = QuantizationResult(
        original_size_mb=original_size,
        quantized_size_mb=quantized_size,
        compression_ratio=original_size / max(quantized_size, 1e-6),
        method="dynamic_int8",
    )

    logger.info(
        f"INT8 quantization: {original_size:.1f}MB → {quantized_size:.1f}MB "
        f"({result.compression_ratio:.1f}x)"
    )
    return quantized, result


def quantize_weight_only_int4(model: nn.Module, group_size: int = 128) -> tuple[nn.Module, QuantizationResult]:
    """Pseudo INT4 weight-only quantization.

    Quantizes weight matrices to 4-bit with per-group scaling.
    Dequantizes to FP16 for computation.

    Args:
        model: model to quantize
        group_size: number of weights per quantization group

    Returns:
        (quantized_model, QuantizationResult)
    """
    original_size = _compute_model_size(model)

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight.numel() > 1024:
            weight = module.weight.data.float()
            # Per-group quantization
            shape = weight.shape
            if shape[1] % group_size != 0:
                continue

            weight_groups = weight.reshape(-1, group_size)
            scales = weight_groups.abs().max(dim=1, keepdim=True).values / 7.0
            scales = scales.clamp(min=1e-8)

            # Quantize to [-8, 7] range (4-bit signed)
            quantized = (weight_groups / scales).round().clamp(-8, 7)

            # Store dequantized (simulation — real INT4 would use custom kernels)
            dequantized = (quantized * scales).reshape(shape)
            module.weight.data = dequantized.to(module.weight.dtype)

    quantized_size = _compute_model_size(model)
    result = QuantizationResult(
        original_size_mb=original_size,
        quantized_size_mb=quantized_size,
        compression_ratio=original_size / max(quantized_size, 1e-6),
        method="weight_only_int4_sim",
    )

    logger.info(f"INT4 weight quantization (simulated): {original_size:.1f}MB")
    return model, result


def quantize_mixed_precision(
    model: nn.Module,
    fp16_modules: Optional[list[str]] = None,
    int8_modules: Optional[list[str]] = None,
) -> tuple[nn.Module, QuantizationResult]:
    """Mixed precision quantization — keep some modules FP16, others INT8.

    Args:
        model: model to quantize
        fp16_modules: module name prefixes to keep in FP16
        int8_modules: module name prefixes to quantize to INT8

    Returns:
        (quantized_model, QuantizationResult)
    """
    if fp16_modules is None:
        fp16_modules = ["backbone", "encoder"]  # keep attention in FP16
    if int8_modules is None:
        int8_modules = ["expert_pool", "refiner"]  # quantize experts

    original_size = _compute_model_size(model)

    # Convert FP16 modules
    for name, module in model.named_modules():
        if any(name.startswith(prefix) for prefix in fp16_modules):
            module.half()

    # Quantize INT8 modules
    modules_to_quantize = set()
    for name, module in model.named_modules():
        if any(name.startswith(prefix) for prefix in int8_modules):
            if isinstance(module, nn.Linear):
                modules_to_quantize.add(type(module))

    if modules_to_quantize:
        model = torch.quantization.quantize_dynamic(
            model, modules_to_quantize, dtype=torch.qint8
        )

    quantized_size = _compute_model_size(model)
    result = QuantizationResult(
        original_size_mb=original_size,
        quantized_size_mb=quantized_size,
        compression_ratio=original_size / max(quantized_size, 1e-6),
        method="mixed_fp16_int8",
    )

    logger.info(
        f"Mixed precision: {original_size:.1f}MB → {quantized_size:.1f}MB "
        f"(FP16: {fp16_modules}, INT8: {int8_modules})"
    )
    return model, result


def quantize_model(
    model: nn.Module,
    method: str = "dynamic_int8",
    **kwargs,
) -> tuple[nn.Module, QuantizationResult]:
    """Factory: quantize model by method name.

    Args:
        model: model to quantize
        method: "dynamic_int8", "weight_int4", or "mixed"
        **kwargs: additional args passed to quantization function

    Returns:
        (quantized_model, QuantizationResult)
    """
    methods = {
        "dynamic_int8": quantize_dynamic_int8,
        "weight_int4": quantize_weight_only_int4,
        "mixed": quantize_mixed_precision,
    }

    if method not in methods:
        raise ValueError(f"Unknown method: {method}. Available: {list(methods.keys())}")

    return methods[method](model, **kwargs)


def compare_accuracy(
    original: nn.Module,
    quantized: nn.Module,
    test_data: list[torch.Tensor],
    device: str = "cpu",
) -> dict[str, float]:
    """Compare output accuracy between original and quantized models.

    Args:
        original: original FP32 model
        quantized: quantized model
        test_data: list of input_ids tensors
        device: device for evaluation

    Returns:
        Dict with mean/max absolute error and cosine similarity
    """
    original.eval()
    quantized.eval()
    original.to(device)
    quantized.to(device)

    abs_errors = []
    cos_sims = []

    with torch.no_grad():
        for input_ids in test_data:
            input_ids = input_ids.to(device)
            orig_out = original(input_ids)
            quant_out = quantized(input_ids)

            orig_logits = orig_out.logits.float()
            quant_logits = quant_out.logits.float()

            abs_err = (orig_logits - quant_logits).abs().mean().item()
            cos_sim = torch.nn.functional.cosine_similarity(
                orig_logits.flatten().unsqueeze(0),
                quant_logits.flatten().unsqueeze(0),
            ).item()

            abs_errors.append(abs_err)
            cos_sims.append(cos_sim)

    return {
        "mean_abs_error": sum(abs_errors) / len(abs_errors),
        "max_abs_error": max(abs_errors),
        "mean_cosine_similarity": sum(cos_sims) / len(cos_sims),
        "min_cosine_similarity": min(cos_sims),
    }
