# ADR-0010 — Posture-error detection: angle-rules for the demo, ML classifier post-demo

- **Status:** Accepted (2026-08-08)
- **Context tag:** Hackathon / demo phase
- **Related:** PRIOR_ART.md, ADR-0007 (pose model), SPRINT.md, `runtime/decision_engine`

## Context

The product goal is an "AI model for posture errors." The prior-art scan (PRIOR_ART.md) shows
the field splits between **joint-angle heuristics** (most common, explainable, zero training
data) and **ML classifiers on keypoints** (Random Forest / Gradient Boosting / LSTM — needs
labeled data). We have 12 days and **no labeled squat-form dataset yet**.

## Decision

**Two-tier approach:**

- **Tier 1 — angle-rule detection ships for the Aug 20 demo.** Joint-angle thresholds on pose
  keypoints for squat faults: depth (knee/hip angle), spine-rounding proxy
  (shoulder–hip–vertical), torso lean. Lives in `runtime/decision_engine`.
- **Tier 2 — trained ML classifier is the post-demo roadmap.** Once the SP-7 pilot + public
  datasets give us labeled data: Random Forest / Gradient Boosting on (keypoints + IMU
  features) → per-rep quality score + errors angles miss; graduate to LSTM/1D-CNN over
  sequences for temporal form. Tier-1 rules remain the explainable safety fallback.

## Rationale

- **Ships for sure.** Angle-rules are proven by the majority of prior art and need no data.
- **Honest about ML.** A trustworthy trained posture-error model needs labeled data we don't
  have; rushing one in 12 days risks an unreliable model demoing on novel bodies.
- **Not throwaway.** Tier-1 rules stay as the safety layer; the pilot data collected for the
  demo (SP-7) seeds Tier-2.

## Consequences

- Demo's "AI" is explainable rule-based reasoning over ML pose keypoints (the pose *is* the
  deep-learning model). Frame it honestly: "real-time pose AI + biomechanical rules," with the
  trained form-classifier on the roadmap.
- Post-demo ML backlog in `ml/`: pull the public Weight-Lifting IMU dataset + a fitness-pose
  dataset; train RF/GBM baseline; then temporal model.
- Feeds ADR-0007: **benchmark MediaPipe Pose Lite alongside MoveNet** in SP-1 — MediaPipe's 33
  landmarks help angle quality and now-relaxed mono latency makes it viable again.
