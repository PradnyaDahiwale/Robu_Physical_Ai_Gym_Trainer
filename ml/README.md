# ml — Datasets, training, model export (WS-5)

Turns synchronized capture bundles into edge models. **Not on the critical path for the
hackathon demo** — the demo ships angle-rule detection (Tier 1, ADR-0010); this is Tier 2, the
long-term moat.

## Approach (ADR-0010, grounded in PRIOR_ART.md)

- **Tier 1 (demo):** angle-rule form detection in `runtime/decision_engine` — no ML training.
- **Tier 2 (post-demo, here):** trained posture-error classifier. Prior art says start with
  **Random Forest / Gradient Boosting** on (pose keypoints + IMU features) — cheap, strong on
  tabular features — then graduate to **LSTM / 1D-CNN** over sequences for temporal form once
  data volume justifies it. Keep Tier-1 rules as the explainable safety fallback.

## Structure

| Dir | Role |
|---|---|
| `datasets/` | Labeling schema, dataset manifests (raw bundles live in `/data`, gitignored) |
| `training/` | Training scripts: RF/GBM baseline → LSTM/1D-CNN (squat-quality, error flags, exercise recognition) |
| `export/` | Quantize + export to **TFLite / INT8** (ADR-0003) |

## Labeling taxonomy (draft — lock in Phase 0)

Per rep: segmentation boundaries, overall quality score, and fault flags:
`back_rounding`, `knee_valgus`, `insufficient_depth`, `wrist_instability`, `grip_slip`.

## Public datasets to leverage (so we don't start cold — PRIOR_ART.md §5)

- **IMU:** the widely-reused *Weight Lifting Exercises* dataset (belt/forearm/arm/dumbbell
  accel+gyro) and *Microsoft's wearable exercise* set (200+ participants) — ready for
  exercise-ID + rep models. RF/SVM are the repeated winners in prior art.
- **Vision:** no single dominant squat-form set; look at Fit3D / MM-Fit / synthetic
  InfiniteRep-style sets for pretraining a form classifier.

## Model roadmap

1. Rep segmentation (from IMU + vision).
2. Squat-quality / error classifier (RF/GBM → LSTM) — augments Tier-1 rules.
3. Exercise recognition (Phase 2, multi-exercise).
4. Fatigue / injury-risk models (Phase 2–3, needs longitudinal data).

## Next steps

1. Freeze the labeling schema.
2. Build a loader for capture bundles produced by `tools/capture_rig`.
3. Pull the public Weight-Lifting IMU dataset; train an RF/GBM exercise-ID + rep baseline.
4. Train a first squat rep-segmentation + quality baseline from Phase-0 pilot data.
