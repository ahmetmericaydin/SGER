"""Integration with the D-FINE criterion on CPU: DFINE=/path/to/D-FINE python -m pytest tests"""
import copy
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "original_workers")]
DFINE = os.environ.get("DFINE")
pytestmark = pytest.mark.skipif(not DFINE, reason="set DFINE to a D-FINE clone")


def test_hook_matches_reference_implementation():
    sys.path.insert(0, DFINE)
    import sger_method
    from src.core import YAMLConfig
    from sger import VARIANTS, attach_sger
    from test_loss import SETTINGS
    cfg = YAMLConfig(str(Path(DFINE) / "configs/dfine/custom/dfine_hgnetv2_s_custom.yml"), num_classes=3, HGNetv2={"pretrained": False}, eval_spatial_size=[640, 640])
    torch.manual_seed(0)
    model = cfg.model.train(); native = cfg.criterion.train()
    assert sum(p.numel() for p in model.parameters()) == 10223009
    targets = [dict(labels=torch.tensor([0, 1]), boxes=torch.tensor([[.3, .3, .03, .02], [.6, .5, .2, .1]])), dict(labels=torch.tensor([1]), boxes=torch.tensor([[.5, .5, .02, .02]]))]
    outputs = model(torch.rand(2, 3, 640, 640), targets)
    base = copy.deepcopy(native)(outputs, targets, epoch=29, step=0, global_step=0, epoch_step=1)
    for name in SETTINGS:
        new, old = copy.deepcopy(native), copy.deepcopy(native)
        set_new = attach_sger(new, VARIANTS[name]); set_old = sger_method.install(old, SETTINGS[name])[0]
        for epoch in (0, 14, 40):
            set_new(epoch); set_old(epoch)
            a = new(outputs, targets, epoch=epoch); b = old(outputs, targets, epoch=epoch)
            assert a.keys() == b.keys() == base.keys() | {"loss_sger"}
            assert all(torch.equal(a[k], b[k]) for k in a)
            assert all(torch.equal(a[k], base[k]) for k in base)
