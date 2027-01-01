"""Run a trained checkpoint on one split and report COCO metrics.

Primary dataset:
    python scripts/evaluate.py --run runs/sger_seed0 --images DATA/test --out results_sger_seed0 --dfine D-FINE
Zero-shot evaluation on a single-class drone dataset (category id 0):
    python scripts/evaluate.py --run runs/sger_seed0 --images EXTERNAL/test --drone-only --out ...

The image folder contains _annotations.coco.json. No weights are updated and no threshold is tuned.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, coco_metrics, dump, predict, use_dfine


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="output folder of train.py")
    p.add_argument("--checkpoint", type=Path, help="default: RUN/best.pth")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--dfine", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--drone-only", action="store_true", help="keep only the drone class and map it to category 0")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run, images, out = a.run.resolve(), a.images.resolve(), a.out.resolve()
    checkpoint = (a.checkpoint or run / "best.pth").resolve()
    out.mkdir(parents=True, exist_ok=True)
    use_dfine(a.dfine)
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver import TASKS
    dist_utils.setup_distributed(seed=0)
    ann = images / "_annotations.coco.json"
    cfg = YAMLConfig(str(run / "train.yml"), resume=str(checkpoint), tuning=None, output_dir=str(out), device=a.device,
                     val_dataloader={"dataset": {"img_folder": str(images), "ann_file": str(ann)}})
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()
    rows = predict(solver)
    if a.drone_only:
        rows = [dict(r, category_id=0) for r in rows if r["category_id"] == CLASSES.index("Drone")]
    metrics = coco_metrics(ann, rows)
    dump(out / "predictions.json", rows); dump(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
