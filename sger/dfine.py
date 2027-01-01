"""Attach SGER to the D-FINE criterion without changing the D-FINE source code."""
import types

import torch

from .loss import SGERConfig, ramp, sger_residual


def attach_sger(criterion, cfg: SGERConfig):
    """Add ``loss_sger`` to the final decoder layer of a D-FINE criterion and return ``set_epoch``.

    Only the call of ``loss_boxes`` that receives the final decoder output is extended; auxiliary
    layers, denoising queries, and encoder outputs keep the native losses. SGER uses the matched
    pairs and the normalization value of the native criterion. Call ``set_epoch(epoch)`` with the
    zero-based epoch before each training epoch.
    """
    if "loss_sger" in criterion.weight_dict or "boxes" not in criterion.losses:
        raise RuntimeError("Unsupported D-FINE criterion, or SGER is already attached")
    native_forward, native_boxes = criterion.forward, criterion.loss_boxes
    criterion.weight_dict = dict(criterion.weight_dict, loss_sger=cfg.weight)
    state = {"final": None, "epoch": 0, "calls": 0}

    def loss_boxes(self, outputs, targets, indices, num_boxes, *args, **kwargs):
        losses = native_boxes(outputs, targets, indices, num_boxes, *args, **kwargs)
        final = state["final"]
        if final is None or outputs.get("pred_boxes") is not final.get("pred_boxes"):
            return losses
        state["calls"] += 1
        pred = outputs["pred_boxes"][self._get_src_permutation_idx(indices)]
        target = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        if not (torch.isfinite(pred).all() and torch.isfinite(target).all() and (target[:, 2:] > 0).all()):
            raise RuntimeError("Nonfinite or degenerate matched boxes")
        residual, _ = sger_residual(pred, target, cfg)
        return dict(losses, loss_sger=residual.sum() / num_boxes * ramp(state["epoch"], cfg))

    def forward(self, outputs, targets, *args, **kwargs):
        state.update(final=outputs, calls=0)
        try:
            losses = native_forward(outputs, targets, *args, **kwargs)
        finally:
            state["final"] = None
        if state["calls"] != 1 or "loss_sger" not in losses:
            raise RuntimeError("SGER must be computed exactly once per forward pass")
        return losses

    criterion.loss_boxes = types.MethodType(loss_boxes, criterion)
    criterion.forward = types.MethodType(forward, criterion)

    def set_epoch(epoch: int):
        state["epoch"] = epoch

    return set_epoch
