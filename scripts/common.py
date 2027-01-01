"""Shared helpers: D-FINE setup, inference, and COCO evaluation."""
import contextlib
import io
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

DFINE_COMMIT = "956d1709314c2c6a4df6f34de232054578a7449f"
CLASSES = ["AirPlane", "Drone", "Helicopter"]
KEYS = ["AP50_95", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


def use_dfine(repo):
    """Make D-FINE importable and check its revision."""
    repo = Path(repo).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if commit != DFINE_COMMIT:
        raise SystemExit(f"D-FINE must be at commit {DFINE_COMMIT}, found {commit}")
    # The checkpoints written by train.py also hold the random state, which torch.load rejects by default.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    return repo


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def set_rng_state(s):
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


def to_coco(image_id, boxes, scores, labels, min_score=0.001, top_k=100):
    rows = []
    for j in np.argsort(-np.asarray(scores), kind="stable"):
        x1, y1, x2, y2 = map(float, boxes[j])
        if scores[j] < min_score or x2 <= x1 or y2 <= y1:
            continue
        rows.append(dict(image_id=int(image_id), category_id=int(labels[j]), bbox=[x1, y1, x2 - x1, y2 - y1], score=float(scores[j])))
        if len(rows) == top_k:
            break
    return rows


@torch.inference_mode()
def predict(solver):
    """Top-100 predictions of the EMA weights on the validation loader of the solver, without NMS."""
    model = (solver.ema.module if solver.ema else solver.model).eval()
    solver.postprocessor.eval()
    rows = []
    for samples, targets in solver.val_dataloader:
        sizes = torch.stack([t["orig_size"] for t in targets]).to(solver.device)
        for t, r in zip(targets, solver.postprocessor(model(samples.to(solver.device)), sizes)):
            rows += to_coco(t["image_id"].item(), r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), r["labels"].cpu().numpy())
    return rows


def coco_metrics(annotation_file, predictions):
    """COCO box metrics in percent."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotation_file))
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO(); dt.dataset = dict(images=gt.dataset["images"], categories=gt.dataset["categories"], annotations=[]); dt.createIndex()
        ev = COCOeval(gt, dt, "bbox"); ev.evaluate(); ev.accumulate(); ev.summarize()
    out = {k: float(100 * v) if v >= 0 else None for k, v in zip(KEYS, ev.stats)}
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    out["per_class_AP"] = {}
    for k, c in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, k, 0, 2]; p = p[p > -1]
        out["per_class_AP"][names[c]] = float(100 * p.mean()) if p.size else None
    return out


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))
