# SGER: Scale-Gated Edge Residual Learning for Airborne Object Detection

Code and result files for the paper by Ahmet Aydın. SGER is a training loss for small airborne
objects. It adds a scale-gated, size-normalized penalty on the four box edges to the final decoder
layer of D-FINE-S. It adds no parameters and does not change inference.

```python
from sger import VARIANTS, attach_sger

set_epoch = attach_sger(criterion, VARIANTS["sger"])  # criterion: native D-FINE criterion
for epoch in range(100):
    set_epoch(epoch)  # zero-based; the loss weight rises from epoch 11 and is full from epoch 30
    ...
```

## Contents

| Folder | Content |
|---|---|
| `sger/` | Loss (`loss.py`) and D-FINE hook (`dfine.py`) |
| `scripts/` | Training, evaluation, and statistics |
| `data/` | Split manifest, excluded images, similar group pairs, and preparation notebooks |
| `results/` | Test metrics per run on the primary dataset, and object-level matches |
| `figures/` | Code of the result figures |
| `tests/` | Comparison of the clean implementation with the retained reference implementation |
| `original_workers/` | Retained reference implementation and source worker scripts; see its README |

## Installation

```bash
pip install -r requirements.txt
git clone https://github.com/Peterande/D-FINE.git
git -C D-FINE checkout 956d1709314c2c6a4df6f34de232054578a7449f
pip install -r D-FINE/requirements.txt
DFINE=$PWD/D-FINE python -m pytest tests
```

Download the COCO weights of D-FINE-S from the D-FINE repository. Load only checkpoints from sources that
you trust, because the scripts read complete PyTorch checkpoints.

## Data

The images are not redistributed. Download the
[Drone Detection Dataset](https://www.kaggle.com/datasets/mohamedabdelghafar1/drone-detection-dataset)
from Kaggle and place it under `data/raw/updated dataset`. Set `DRONE_PROJECT_ROOT` to the project folder and run the
notebooks in `data/preparation` in order. They audit the data, group images by source sequence, screen
for similar groups, and write the COCO splits (9,549 training, 1,275 validation, and 1,174 test images).

`data/split_manifest.csv.gz` lists the split and SHA-256 hash of each image (column `new_split`). The
SHA-256 hash of the uncompressed file is `93911b07e9b5e11d2ef509fdbda79087e4f228d7cdccd2ee91749f956b9c35da`.

## Training and evaluation

```bash
python scripts/train.py --variant sger --seed 0 --data DATA --dfine D-FINE --weights dfine_s_coco.pth --out runs/sger_seed0
python scripts/evaluate.py --run runs/sger_seed0 --images DATA/test --dfine D-FINE --out runs/sger_seed0/test
```

`--variant` is `baseline`, `edge`, `edge_ramp`, `edge_gate`, or `sger`. For the single-class external
datasets, convert the annotations to COCO format with category id 0 and add `--drone-only` to
`evaluate.py`.

```bash
python scripts/seed_statistics.py      # three-seed means, sample SD, and paired mean gains
python scripts/missed_objects.py       # missed objects at a score threshold of 0.25
python figures/paper_figures.py out    # result figures
```

## Scope and reproducibility

- The manuscript comparison and ablation use seeds **0, 42, and 2026**. The primary
  result CSV and statistics script use this cohort only; the cross-detector comparison
  uses seed 42. See `results/README.md` for result provenance.
- `sger/loss.py` and `sger/dfine.py` retain the original package's computations.
  The included tests compare them with `original_workers/sger_method.py`.
  These tests check implementation agreement, not the historical execution of the experiments.
- `scripts/train.py` is a training entry point. AMP, resume, and optional FP32-attention
  settings describe supported runtime options; their presence does not establish which
  options were used by a particular reported run. Record the actual configuration and
  checkpoint identity when running an experiment.
- Shared comparison settings are the dataset split, 100 epochs, batch size 8, and
  640 × 640 input. The retained Ultralytics worker uses `optimizer='auto'`; this package
  does not establish identical optimizer recipes across all detector families.
- The previous mixed-seed worker and recovery-specific worker are omitted from this
  manuscript sharing package. The original archive is preserved separately.
- The external evaluation covers only the test subsets: 214 Zagreb images and 383 KIOS
  UAV images, totaling **597 test images**. The author-provided three-seed aggregate
  summary is included; per-seed external outputs and checkpoints are not included.
- Preparation notebooks and the split manifest are retained unchanged. Training images,
  trained weights, and the image/example archive required by `qualitative_figure.py`
  are not redistributed here.
- Figure 10's plotting script uses one palette and one scale for both confusion matrices.
  Figure 11's plotting script uses neutral status labels; it requires the original example
  image archive. These script changes do not modify already embedded manuscript figures.
- GPU training may vary between runs. No model training or D-FINE integration run was
  performed as part of this packaging revision.

## License and acknowledgment

The code is released under the MIT license. It builds on [D-FINE](https://github.com/Peterande/D-FINE)
(Apache-2.0), which is not included here. The datasets keep their own licenses.
