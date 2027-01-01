"""CPU tests: python -m pytest tests"""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "original_workers")]
import sger_method  # retained reference implementation
from sger import VARIANTS, ramp, sger_residual

ORIGINAL = dict(imgsz=640, gate_full_px=32.0, gate_upper_px=64.0, floor_px=8.0, weight=0.5)
SETTINGS = {
    "edge": dict(ORIGINAL, warmup_epochs=0, ramp_epochs=1, ungated=True),
    "edge_ramp": dict(ORIGINAL, warmup_epochs=10, ramp_epochs=20, ungated=True),
    "edge_gate": dict(ORIGINAL, warmup_epochs=0, ramp_epochs=1, ungated=False),
    "sger": dict(ORIGINAL, warmup_epochs=10, ramp_epochs=20),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_matches_reference_implementation(name):
    torch.manual_seed(0)
    size = torch.exp(torch.rand(2000, 2) * math.log(200)) / 640  # 1 to 200 px
    target = torch.cat((torch.rand(2000, 2), size), 1)
    pred = target + torch.randn(2000, 4) * 0.01
    p1, p2 = pred.clone().requires_grad_(), pred.clone().requires_grad_()
    new, gate = sger_residual(p1, target, VARIANTS[name])
    old, old_gate = sger_method.tensor_residual(p2, target, SETTINGS[name])
    assert torch.equal(new, old) and torch.equal(gate, old_gate)
    assert torch.equal(*(torch.autograd.grad(v.sum(), p)[0] for v, p in ((new, p1), (old, p2))))
    assert all(ramp(e, VARIANTS[name]) == sger_method.ramp(e, SETTINGS[name]) for e in range(100))


def test_schedule_and_gate():
    cfg = VARIANTS["sger"]
    assert ramp(9, cfg) == 0 and ramp(19, cfg) == 0.5 and ramp(29, cfg) == 1
    boxes = torch.tensor([[0.5, 0.5, s / 640, s / 640] for s in (16.0, 48.0, 64.0)])
    loss, gate = sger_residual(boxes, boxes, cfg)
    assert torch.allclose(gate, torch.tensor([1.0, 0.5, 0.0]), atol=1e-6) and (loss == 0).all()
