# Prior Art — how others built exercise form / posture-error AI

Status: v1 · 2026-08-08 · Purpose: decide our posture-error model approach from what already
works (and fails) on Raspberry Pi / MCUs / webcam rigs, before we build.

> Method note: findings below are synthesized from a scan of the open-source landscape
> (GitHub repositories for AI fitness trainers, pose form-correction, and IMU exercise
> recognition). Academic-paper and vendor-benchmark pages were largely blocked from automated
> fetch in this session — the **quantitative FPS claims marked (unverified)** must be
> re-confirmed on our actual QRB2210 with our own `bench_pose.py` (SP-1) before we rely on
> them. The *architectural* patterns are well-supported by the repo evidence.

---

## 1. What the field actually does (strong, consistent signal)

Across the most-starred open-source "AI gym trainer / form correction" projects, a clear
consensus emerges:

- **Pose backbone: MediaPipe Pose (BlazePose) is the default**, by a wide margin. It appears
  in the majority of projects (yakupzengin, adaline-ankit, HyungJinHan, siddarthpatil,
  prashantgautam96, and many more). A few use YOLOv5-pose or Teachable Machine; almost nobody
  hand-rolls OpenPose anymore for real-time.
- **Form-error detection splits into two camps:**
  1. **Joint-angle heuristics** (most common). Compute angles from keypoints
     (knee angle, hip angle, shoulder–hip–vertical) and threshold them. Explainable, needs no
     training data, easy to tune. E.g. HyungJinHan explicitly does "각도 측정" (angle
     measurement); most rep counters work this way.
  2. **ML classifier on keypoints** (growing). Feed normalized keypoints (or angles) into a
     classifier — **Random Forest / Gradient Boosting** (OmiBundeli/PosePerfect), Teachable
     Machine pose classifier (youtube-jocoding), or an LSTM over keypoint sequences for
     temporal form. Needs labeled data but catches errors angles miss.
- **Delivery:** webcam + OpenCV + real-time overlay, frequently with **text-to-speech voice
  feedback** and **rep counting via a state machine** (up/down phase detection). This is
  exactly our intended demo shape — it's a well-trodden path.

**Takeaway:** our plan (MoveNet/BlazePose → metrics → rule cues → voice) is the mainstream,
proven pattern. We are not doing anything unproven on the vision side.

---

## 2. MediaPipe vs. MoveNet for us

We picked **MoveNet Lightning** (ADR-0007) for raw speed. The prior-art reality check:

| | MoveNet Lightning | MediaPipe Pose (BlazePose) |
|---|---|---|
| Keypoints | 17 (COCO) | 33 (incl. more torso/hips) |
| Ecosystem for *form* work | smaller | **dominant** — most tutorials/repos |
| Speed on weak CPU | **fastest** | fast (has Lite variant) |
| Extra outputs | none | segmentation, world landmarks, per-point visibility |
| Runtime | TFLite | own graph / TFLite tasks |

**Implication:** MediaPipe's 33 keypoints and rich tooling are genuinely useful for
posture-error work (finer torso landmarks help spine/hip angles). MoveNet wins on latency. For
a **mono 2D** demo where latency is already relaxed (one inference/frame, ADR-0009), MediaPipe
Pose Lite is now a serious contender again — we should **benchmark both** in SP-1 and pick on
measured latency + landmark quality, not assume MoveNet.
→ *Action:* add MediaPipe Pose Lite as a second model in the SP-1 benchmark.

---

## 3. Edge-hardware reality (the cautionary tales)

- Raspberry Pi 4-class CPUs run MediaPipe/BlazePose at only **~5–15 FPS at full settings**
  *(unverified — typical community reports)*; people hit usable rates by: using the **Lite**
  model, **lowering input resolution**, **dropping target FPS to 10–15**, or adding a **Coral
  USB TPU**. Pose estimation is CPU-heavy and thermal-throttles on small boards.
- Our QRB2210 (4× A53 @ 2 GHz + Adreno) is roughly Pi-4-class on CPU. So expect the same
  class of problem, and the same mitigations. This is *why* SP-1 exists and is the #1 risk.
- **This validates the ADR-0009 silver lining:** going mono (one inference/frame) rather than
  stereo (two) matters a lot on this hardware class.

---

## 4. Do IMU gloves add real signal? (validating our differentiator)

Prior art on **IMU/accelerometer exercise recognition** is mature and encouraging:

- Wrist/limb/dumbbell-mounted accelerometer + gyro data reliably supports **exercise
  classification and rep counting** using classic ML — **Random Forest and SVM** are the
  repeated winners (lychengrex, rbr7, luisteran5296; the widely-reused "6 participants
  weight-lifting" dataset; Microsoft's 200-participant wearable-exercise dataset).
- IMU is strong at: rep segmentation, tempo, movement consistency, and detecting *which*
  exercise — things vision also does but IMU does robustly without line-of-sight.
- **Caveat for us:** almost no open projects fuse IMU **grip/wrist** data with vision for
  *form* correction — that fusion is genuinely novel (good for differentiation) but means
  **less prior art to borrow**, so budget more risk there. Grip-stability / wrist-orientation
  as *form* signals (vs. rep counting) is relatively unproven.

**Takeaway:** IMU for rep counting + exercise ID + tempo is low-risk and well-supported. IMU
gloves *for form/grip* is the novel, higher-risk part — which is fine, but don't put it on the
demo's critical path (matches SPRINT.md's always-green rule).

---

## 5. Datasets we can leverage (so we're not starting cold)

- **Vision:** most repos label their own from webcam video; there is no single dominant squat-
  form dataset. Fitness pose datasets (e.g. Fit3D, MM-Fit, and the InfiniteRep-style synthetic
  sets) exist and are worth a look for pretraining a form classifier later.
- **IMU:** the reused **Weight Lifting Exercises dataset** (belt/forearm/arm/dumbbell accel) and
  **Microsoft's wearable exercise set (200+ participants)** are ready-made for exercise-ID and
  rep models.
- For the 12-day demo we still record our own small pilot set (PHASE_0 SP-7) — but these seed
  the post-demo ML.

---

## 6. Recommended approach for OUR posture-error model

Given the above, a **two-tier strategy** (lets us demo now, get smart later):

1. **Tier 1 — Rule/angle-based (the demo).** Joint-angle thresholds on pose keypoints for the
   squat faults: depth (knee/hip angle), spine-rounding proxy (shoulder–hip–vertical), torso
   lean. Explainable, zero training data, proven by the majority of prior art. This is what
   ships Aug 20. *(Already the plan in `runtime/decision_engine`.)*
2. **Tier 2 — ML classifier (post-demo, the moat).** Once SP-7 + more data exist, train a
   classifier on (keypoints + IMU features) for the errors angles miss and for a per-rep
   quality score. Prior art says start with **Random Forest / Gradient Boosting** (cheap,
   strong on tabular keypoint/IMU features), graduate to an **LSTM/1D-CNN over sequences** for
   temporal form once data volume justifies it.

Keep Tier-1 rules as the **safety fallback** even after Tier-2 ships (explainable, no silent
model failures on a novel body type).

---

## 7. Concrete decisions this research drives

| # | Decision | Change |
|---|---|---|
| A | Benchmark **MediaPipe Pose Lite** alongside MoveNet in SP-1 | update SP-1 / ADR-0007 |
| B | Demo = **angle-rule** form detection (Tier 1) | already in plan — confirmed |
| C | Post-demo form model = **RF/GBM on keypoints+IMU**, then LSTM | new ADR (draft) |
| D | IMU: rep-count/exercise-ID = low risk; **grip/wrist form = novel/high risk**, keep off critical path | reflected in SPRINT |
| E | Pull the **Weight-Lifting IMU dataset** + a fitness-pose dataset for post-demo training | ml/ backlog |

**Open question for you:** do you want the demo's posture errors to be **angle-rules only**
(safe, ships for sure), or do you want us to attempt a **small trained classifier** for at
least one error (e.g. back-rounding) within the 12 days as a stretch? Prior art says the
classifier needs labeled data we don't have yet — so Tier-1 for the demo is my strong
recommendation, with Tier-2 as the post-Aug-20 roadmap.
