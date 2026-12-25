# RallyIQ model card and provenance

Last updated: 2026-12-25

## Runtime model inventory

| Component | Current implementation | Source / state | What it may be used for | What it must not be claimed to do |
|---|---|---|---|---|
| Player detection | Ultralytics YOLO11n, COCO `person` class | Pretrained general-purpose weights downloaded by Ultralytics | Locate people in a fixed-camera singles clip | Identify a specific athlete or guarantee stable IDs through occlusion |
| Ball detection fallback | Ultralytics YOLO11n, COCO `sports ball` class | Pretrained general-purpose weights | Bootstrap ball detections when TrackNet is absent | Tennis-grade ball recall or precise contact timing |
| Ball detection primary (optional) | TrackNetV3 temporal heatmap adapter | Official RacketVision checkpoint downloaded on demand; safe-loads MMEngine metadata. Offline upload analysis batches four consecutive-frame windows only at the selected analysis timestamps; live mode is sequential. Lower analysis rates reduce inference calls and leave unsampled source frames explicitly missing. | Tennis/racket-sport ball localization from consecutive frames | Radar speed, spin RPM, 3D flight, or validated bounce labels |
| Court registration fallback | OpenCV line-family geometry, candidate baseline-pair search, quadrilateral-shape checks, and an image-centering prior | Implemented in RallyIQ; separately benchmarked against a manually estimated reference (not official ground truth) | Estimate a conservative court quadrilateral for a roughly centered fixed baseline camera | Generalized court segmentation or accurate registration for strongly off-center/oblique views |
| Court registration learned (optional) | RallyIQ ResNet-18 14-keypoint heatmap network | Training script uses a public 8,841-image court-keypoint dataset; checkpoint is not bundled | Predict court landmarks after user-side training | A trained/validated model until a checkpoint is produced and evaluated |
| Player pose (optional) | Ultralytics YOLO11n-pose COCO keypoints | Pretrained general-purpose pose weights downloaded on demand | Approximate body keypoints and create an annotated skeleton | Racket pose, joint torque, clinical biomechanics, or validated stroke coaching |
| Capture quality | OpenCV brightness, Laplacian-variance, resolution/FPS, and global-motion diagnostics | Heuristic sample-based checks | Warn about blur, poor light, low FPS, resolution, or camera movement | A calibrated video-quality score or guarantee of tracking accuracy |
| Trajectory forecast (optional) | RallyIQ ball-only LSTM, 20-frame history to 5-frame forecast | Training script uses public RacketVision match-level splits, records `training_fps`, and validates cadence at inference; checkpoint is not bundled | Short-horizon image-coordinate prediction only when the selected ball-observation FPS matches the checkpoint's training cadence within 10% | 3D physics, guaranteed landing location, or better-than-baseline prediction before held-out evaluation |
| Tactical scoring | Explainable heuristic or optional coach-trained regressor | Heuristic feature code and user/coach label workflow exist | Analyze reviewed, eligible events when verified landing evidence is available | A calibrated win probability or a reliable score for an unverified contact/projection |
| Per-account coach feedback (optional) | User-specific Random Forest regressor | Explicit training from that account's confirmed, coach-rated self-hit labels; requires 30 events across at least 3 matches and must beat a match-held-out mean baseline | Estimate the account holder's historical coach-rating tendency (1–5) on their own detected events | A universal shot-quality score, a calibrated probability, or a tactical score; it never updates shared vision weights |

## Training status

- The optional TrackNet inference adapter consumes four consecutive frames and a median background. Its output is a heatmap-derived ball detection, not an object detector with a validated physical trajectory.
- On the 8-second RacketVision public clip benchmark (31 aligned labeled analysis frames), TrackNetV3 achieved F1 0.7419 versus YOLO fallback F1 0.3415. The initial full-source inference pass took 389.4 s; selected-timestamp inference reduced the pass to 75.1 s by making 50 rather than 200 model calls (5.19× faster on the same GitHub CPU runner). Throughput remains below real time. See [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) for the exact protocol and limitations.
- The official RacketVision TrackNetV3 checkpoint can be downloaded from the app. This is a pretrained public checkpoint, not a RallyIQ-specific fine-tune.
- `scripts/train_public_ball_model.ps1` prepares optional fine-tuning on the public RacketVision tennis subset. It has not been run as part of this repository work.
- `scripts/train_court_keypoints.py` trains a court landmark network from the public 14-keypoint dataset. No trained checkpoint is included.
- `scripts/train_trajectory_predictor.py` trains an LSTM from public labeled ball trajectories. No trained checkpoint is included. The evaluator compares it with a constant-velocity baseline on the untouched official test split.
- The private per-account coach-rating Random Forest is trained explicitly from an account's own eligible feedback through the Movement tab. It predicts that coach's subjective 1–5 rating, requires 30 confirmed self-hit labels across 3 matches, and is accepted only if it beats a mean baseline on matches held out by group. No private model artifact is bundled.
- Human event labels are stored per account. Uploads and reviews do not automatically retrain shared or individual models.

## Measurement policy

- Ball velocity and direction are reported in image-plane pixels/second and degrees using actual video timestamps. These values depend on camera perspective and are not physical miles per hour.
- The app's ball-observation availability is the share of analyzed frames with at least one candidate. It is not precision, recall, localization accuracy, or a confidence calibration. Use labeled, frame-aligned precision/recall/F1 and localization error for detector evaluation.
- Court-plane homography applies to the floor. It does not map an airborne ball to a valid ground coordinate.
- A possible trajectory reversal is only a candidate. It may represent a racket contact, bounce, occlusion, tracking switch, or detector error.
- Spin RPM is not estimated. It requires visible seam texture, sufficient frame rate/resolution, and a separately validated estimator.
- A tactical-quality score is withheld unless an event is explicitly marked eligible by validated bounce/landing evidence. A future model must preserve this eligibility gate.
- Court line evidence and candidate event scores are not calibrated probabilities.

## Public data and licensing

- RacketVision dataset: https://huggingface.co/datasets/linfeng302/RacketVision. The publisher's dataset card lists MIT. Preserve attribution and verify any media-specific notices before redistribution.
- RacketVision implementation: https://github.com/OrcustD/RacketVision. Its repository license is MIT.
- Court keypoint dataset: https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset. The dataset card lists MIT metadata; the original reference repository has no license file, so retain notices and audit source/archive terms before redistributing data or derived weights.
- Arbitrary publicly viewable broadcasts are not automatically licensed for training. RallyIQ does not scrape YouTube or other sources for training data.

## Privacy and personalization

- Account records store structured summaries, events, coach labels, and the user's selected self-player track. Original uploaded videos are not stored in the account database.
- Each account's match history and review labels are scoped by user ID and an analysis fingerprint containing the video hash, court calibration, analysis settings, schema version and optional checkpoint file revisions. Only explicitly selected self-tracks contribute to that account's movement history and private model training rows.
- Shared checkpoints are not retrained from user uploads. There is no cross-user automatic training.
- Local SQLite is not a production identity platform. Hosted use requires a persistent protected database path and further hardening (MFA, password reset, rate limiting, secure session lifecycle, backups, and access monitoring).