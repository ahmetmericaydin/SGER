"""Scale-Gated Edge Residual (SGER) loss.

For a matched pair of boxes in normalized (cx, cy, w, h) format, the four edge residuals are
expressed in pixels at the training resolution, divided by max(w, floor) or max(h, floor) of the
ground-truth box, passed through a Pseudo-Huber function, and averaged. A gate that depends on the
ground-truth scale s = sqrt(w * h) weights the result.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SGERConfig:
    image_size: int = 640       # training resolution (px)
    floor_px: float = 8.0       # lower bound of the normalization
    gate_full_px: float = 32.0  # the gate equals 1 up to this scale
    gate_zero_px: float = 64.0  # the gate equals 0 from this scale on
    weight: float = 0.5         # maximum loss weight
    warmup_epochs: int = 10     # epochs with zero weight
    ramp_epochs: int = 20       # epochs of linear increase
    use_gate: bool = True
    use_ramp: bool = True


# Configurations of the ablation study. "baseline" is the unmodified D-FINE-S objective.
VARIANTS = {
    "baseline": None,
    "edge": SGERConfig(use_gate=False, use_ramp=False),
    "edge_ramp": SGERConfig(use_gate=False),
    "edge_gate": SGERConfig(use_ramp=False),
    "sger": SGERConfig(),
}


def ramp(epoch: int, cfg: SGERConfig) -> float:
    """Progressive factor in [0, 1] for a zero-based epoch: 0 for epochs 1-10, 1 from epoch 30 on."""
    if not cfg.use_ramp:
        return 1.0
    return min(1.0, max(0.0, (epoch + 1 - cfg.warmup_epochs) / cfg.ramp_epochs))


def _edges(boxes: torch.Tensor) -> torch.Tensor:
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), dim=1)


def sger_residual(pred: torch.Tensor, target: torch.Tensor, cfg: SGERConfig = SGERConfig()):
    """Return the gated residual and the gate of each matched pair.

    pred, target: (N, 4) matched boxes in normalized (cx, cy, w, h) format. The computation runs in
    FP32, and gradients propagate only through ``pred``.
    """
    pred, target = pred.float(), target.detach().float()
    wh = target[:, 2:] * cfg.image_size
    if cfg.use_gate:
        scale = wh.prod(1).clamp_min(0).sqrt()
        gate = ((cfg.gate_zero_px - scale) / (cfg.gate_zero_px - cfg.gate_full_px)).clamp(0, 1)
    else:
        gate = torch.ones_like(wh[:, 0])
    e = (_edges(pred) - _edges(target)) * cfg.image_size / wh.clamp_min(cfg.floor_px).repeat(1, 2)
    penalty = e.square() / (torch.sqrt(1 + e.square()) + 1)  # equals sqrt(1 + e^2) - 1, numerically stable
    return penalty.mean(1) * gate, gate
