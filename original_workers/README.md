# Retained source workers and reference implementation

These source files are retained from the supplied archive. Several expect an external
JSON configuration or notebook state that is not bundled here; their presence alone
does not verify a training run or its historical settings.

`sger_method.py` is retained as the reference implementation used by `tests/`.
`scripts/train.py` provides the configurable D-FINE-S/SGER/ablation entry point.
The mixed-seed training driver and the recovery-specific driver are omitted from
this manuscript sharing package. The original ZIP is unchanged.

Other retained workers cover baseline detectors, the seed-42 SGER entry point,
ablation variants, and evaluation utilities. They are source material rather than
an independently verified execution record. In particular, the Ultralytics worker
specifies `optimizer='auto'`; shared comparison settings should not be described
as proof of identical optimizer recipes across model families.

Variant names: `A1_UNGATED_IMMEDIATE` is "Edge loss", `A2_UNGATED` is
"Edge loss + ramp-up", `A3_IMMEDIATE` is "Edge loss + gate", and `NATIVE` is D-FINE-S.
