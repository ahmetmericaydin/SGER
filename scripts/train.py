"""Train D-FINE-S with the native objective, SGER, or an ablation variant.

Example:
    python scripts/train.py --variant sger --seed 0 --data DATA --dfine D-FINE \\
        --weights dfine_s_coco.pth --out runs/sger_seed0

DATA contains train/ and valid/, each with images and _annotations.coco.json. The test split is
not read here. The checkpoint with the highest validation AP50:95 is saved as best.pth.
"""
import argparse
import math
import re
import shutil
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import coco_metrics, dump, predict, rng_state, set_rng_state, set_seed, use_dfine
from sger import VARIANTS, attach_sger, ramp


def build_config(repo, data, out, epochs, batch, workers, device, amp):
    split = lambda s: {"img_folder": str(data / s), "ann_file": str(data / s / "_annotations.coco.json")}
    return {
        "__include__": [str(repo / "configs/dfine/custom/dfine_hgnetv2_s_custom.yml")],
        "output_dir": str(out), "epochs": epochs, "checkpoint_freq": 5, "eval_spatial_size": [640, 640],
        "num_classes": 3, "remap_mscoco_category": False, "use_amp": amp, "use_ema": True, "use_wandb": False,
        "device": device, "HGNetv2": {"pretrained": False},
        # Fixed 640 px input and the native augmentation policy in every epoch.
        "train_dataloader": {"total_batch_size": batch, "num_workers": workers, "drop_last": False,
                             "dataset": dict(split("train"), transforms={"policy": {"epoch": epochs}}),
                             "collate_fn": {"base_size": 640, "base_size_repeat": None, "stop_epoch": epochs + 1}},
        "val_dataloader": {"total_batch_size": batch, "num_workers": workers, "dataset": split("valid"),
                           "collate_fn": {"base_size_repeat": None}},
    }


def attention_in_fp32(model):
    """Run the encoder self-attention (AIFI) in FP32 while the rest of training keeps AMP."""
    count = 0
    for name, module in model.named_modules():
        if not re.fullmatch(r"encoder\.encoder\.\d+\.layers\.\d+\.self_attn", name):
            continue
        native = module.forward

        def forward(query, key, value, _native=native, **kwargs):
            cache = {}
            cast = lambda t: cache.setdefault(id(t), t.float()) if torch.is_tensor(t) and t.is_floating_point() else t
            with torch.autocast(device_type=query.device.type, enabled=False):
                return _native(cast(query), cast(key), cast(value), **{k: cast(v) for k, v in kwargs.items()})

        module.forward = forward; count += 1
    if not count:
        raise RuntimeError("AIFI self-attention not found")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=list(VARIANTS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dfine", type=Path, required=True, help="D-FINE clone at the commit given in README.md")
    p.add_argument("--weights", type=Path, help="COCO weights of D-FINE-S")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from OUT/last.pth")
    p.add_argument("--fp32-attention", action="store_true", help="optional AIFI self-attention in FP32; record this setting with the run configuration")
    a = p.parse_args()
    data, out = a.data.resolve(), a.out.resolve()
    weights = a.weights.resolve() if a.weights else None
    if not a.resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} is not empty; use --resume or another folder")
        if weights is None:
            print("Warning: training starts without COCO weights, unlike the experiments of the paper")
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    repo = use_dfine(a.dfine)
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver import TASKS
    from src.solver.det_engine import train_one_epoch

    cfg_file = out / "train.yml"
    cfg_file.write_text(yaml.safe_dump(build_config(repo, data, out, a.epochs, a.batch, a.workers, a.device, not a.no_amp), sort_keys=False))
    dist_utils.setup_distributed(seed=a.seed)
    last, best = out / "last.pth", out / "best.pth"
    cfg = YAMLConfig(str(cfg_file), resume=str(last) if a.resume else None, tuning=None if a.resume or weights is None else str(weights))
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.train()

    loss_cfg = VARIANTS[a.variant]
    set_epoch = attach_sger(solver.criterion, loss_cfg) if loss_cfg else None
    history, best_ap = [], -1.0
    if a.resume:
        saved = torch.load(last, map_location="cpu", weights_only=False)["sger"]
        if (saved["variant"], saved["seed"]) != (a.variant, a.seed):
            raise SystemExit("The checkpoint belongs to another variant or seed")
        history, best_ap = saved["history"], saved["best_ap"]
        set_rng_state(saved["rng"])
    if a.fp32_attention:
        attention_in_fp32(dist_utils.de_parallel(solver.model))

    for epoch in range(solver.last_epoch + 1, a.epochs):
        solver.train_dataloader.set_epoch(epoch)
        if set_epoch:
            set_epoch(epoch)
        stats = train_one_epoch(solver.model, solver.criterion, solver.train_dataloader, solver.optimizer, solver.device, epoch,
                                use_wandb=False, epochs=a.epochs, max_norm=cfg.clip_max_norm, print_freq=500, ema=solver.ema,
                                scaler=solver.scaler, lr_warmup_scheduler=solver.lr_warmup_scheduler, writer=None, output_dir=None)
        if solver.lr_warmup_scheduler is None or solver.lr_warmup_scheduler.finished():
            solver.lr_scheduler.step()
        solver.last_epoch = epoch
        metrics = coco_metrics(data / "valid/_annotations.coco.json", predict(solver))
        if not math.isfinite(metrics["AP50_95"]):
            raise RuntimeError("Invalid validation AP")
        improved = metrics["AP50_95"] > best_ap
        best_ap = max(best_ap, metrics["AP50_95"])
        history.append(dict(epoch=epoch + 1, sger_weight=loss_cfg.weight * ramp(epoch, loss_cfg) if loss_cfg else 0.0,
                            validation=metrics, loss={k: float(v) for k, v in stats.items()}))
        state = solver.state_dict()
        state["sger"] = dict(variant=a.variant, seed=a.seed, history=history, best_ap=best_ap, rng=rng_state())
        torch.save(state, last)
        if improved:
            shutil.copyfile(last, best)
        dump(out / "history.json", history)
        print(f"epoch {epoch + 1}/{a.epochs}  val AP50:95 {metrics['AP50_95']:.3f}  best {best_ap:.3f}", flush=True)


if __name__ == "__main__":
    main()
