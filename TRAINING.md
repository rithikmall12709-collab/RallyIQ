# RallyIQ: public data, training, and measurement limits

## Public footage and model provenance

The primary ball/racket source is **RacketVision** by Dong et al. The official repository is MIT-licensed and the Hugging Face dataset card also lists MIT. It contains tennis videos, per-frame ball-center annotations, racket boxes/keypoints, train/validation/test splits, and prepared trajectory data. The full multi-sport dataset is approximately 7.5 GB; the tennis subset is approximately 2 GB.

- Dataset: https://huggingface.co/datasets/linfeng302/RacketVision
- Official implementation: https://github.com/OrcustD/RacketVision
- Official pretrained weights: https://huggingface.co/linfeng302/RacketVision-Models
- Paper: Dong et al., *RacketVision: A Multiple Racket Sports Benchmark for Unified Ball and Racket Analysis*, AAAI 2026.
- Keep downloaded footage, checkpoints, and generated frame directories out of the RallyIQ repository. Preserve upstream attribution and license notices.

The dataset is MIT-licensed according to the publisher's dataset card. Verify notices for any separately sourced media before redistributing it. RallyIQ does not scrape arbitrary YouTube broadcasts or treat "publicly viewable" as permission to train.

## Download data

For local inference / a focused benchmark:

\`\`\`powershell
pip install huggingface_hub
python scripts/download_racketvision.py --data-dir data/racketvision
\`\`\`

This downloads the tennis folder, not the entire multi-sport collection. Add \`--include-all-sports\` only when you have the disk space and specifically intend to use all sports.

## Fine-tuning TrackNetV3 on public tennis footage

The reproducible upstream training recipe currently uses Python 3.10 and an older PyTorch/MMEngine stack. Keep it separate from RallyIQ's Python 3.14 app environment.

On Windows with Conda and an NVIDIA GPU:

\`\`\`powershell
powershell -ExecutionPolicy Bypass -File scripts/train_public_ball_model.ps1
\`\`\`

The script checks for an NVIDIA GPU, clones the official MIT reference implementation, downloads the public RacketVision tennis subset and official pretrained TrackNetV3 weights, extracts tennis frames and median backgrounds, creates a tennis-only 12-epoch fine-tuning config, and invokes the upstream trainer.

Training is resource intensive. The supplied upstream code/configuration has not been executed on this user's machine in this session; verify the environment and training logs. For serious model selection, keep the official held-out test split untouched, evaluate precision/recall/F1 and localization error, and compare against the pretrained checkpoint. Do not call training complete until a checkpoint exists and held-out evaluation improves.

The in-app TrackNet adapter expects the official \`balltrack_best.pth\` state dictionary at \`models/racketvision/balltrack_best.pth\`. Download it with:

\`\`\`powershell
python -m pip install huggingface_hub
python scripts/download_tracknet.py
\`\`\`

That command downloads the official pretrained checkpoint; it is not the same as RallyIQ-specific fine-tuning.

## Train a short-horizon ball trajectory predictor

RallyIQ includes an optional ball-only LSTM forecaster. It learns the next five image-space ball positions from 20 consecutive source-frame observations. Training uses RacketVision's match-level `info/train.json` and `info/val.json` splits and never opens `info/test.json`. Each checkpoint records the source-frame cadence used during training (`training_fps`, 25 FPS by default; configurable with `--training-fps`). The app enables the forecast only when the selected ball-observation rate is within 10% of that training cadence; lower-rate clips still get ball tracking and kinematics, but not an LSTM forecast.

After downloading the public RacketVision tennis subset, run:

```powershell
python scripts/train_trajectory_predictor.py --data-dir data/racketvision --epochs 50 --batch-size 256 --training-fps 25
```

Or download the tennis subset and train in one step:

```powershell
python scripts/train_trajectory_predictor.py --data-dir data/racketvision --download --epochs 50 --batch-size 256
```

The script builds continuous visible-ball segments, interpolates only gaps of up to two frames, creates rally-local windows, and reports validation ADE/FDE in pixels on a 1920×1080 reference canvas. It also compares against a simple constant-velocity extrapolation baseline and reports the LSTM's percentage improvement. It writes the best checkpoint to `models/trajectory/ball_lstm_best.pt`. Keep the model only if it beats the baseline on validation and then on the untouched test split. An NVIDIA GPU is recommended, but CPU training is supported. The checkpoint records the source-frame cadence used during training (`training_fps`, default 25.0 FPS for the public RacketVision benchmark; override with `--training-fps` when your training videos use another cadence). At inference, RallyIQ only enables the forecast when the selected ball-observation rate is within 10% of that recorded cadence. For example, a 25 FPS-trained model should be used with a 24–25 FPS analysis setting, not a 4 FPS setting. The app withholds a mismatched forecast rather than silently changing the model's time scale.

Saved review history uses a video-plus-analysis fingerprint (court corners, settings, schema version, and optional checkpoint file revisions) so labels from an older analysis configuration are not applied to a changed run. The app automatically uses this checkpoint when present and draws a dashed short-horizon image-coordinate forecast. This is a learned visual extrapolation from the dataset, not a 3-D flight simulator, radar speed estimate, or guarantee of the ball's final landing point. Compare it with the untouched official test split before making generalization claims. No trained RallyIQ-specific trajectory checkpoint is bundled or claimed in this repository.

After model selection, evaluate once on the untouched official test split:

```powershell
python scripts/evaluate_trajectory_predictor.py --data-dir data/racketvision --checkpoint models/trajectory/ball_lstm_best.pt
```

This reports test ADE/FDE on a 1920×1080 reference canvas for both the LSTM and constant-velocity baseline. Do not use the test result to tune hyperparameters; keep the checkpoint, dataset revision, and metric output together for reproducibility.

## Train a private coach-rating model for one player account

The Streamlit **Movement** tab exposes an optional account-specific Random Forest. It is trained only from that account's reviewed events that are explicitly marked as confirmed contacts, include a 1–5 coach rating and corrected stroke type, and have a hitter ID matching the player's own selected track in that match.

The UI unlocks training after at least 30 eligible events across 3 different matches. Training holds out entire matches with a group split and compares the model's mean absolute error (MAE) against a constant-mean rating baseline. RallyIQ saves the artifact only when the model beats that baseline. This predicts the coach's historical rating tendency, not objective shot quality, and does not affect the tactical decision-score gate.

Training is user-triggered, never automatic. The artifact is stored under `models/users/<user-hash>/coach_feedback_rating.joblib` by default; set `RALLYIQ_PERSONAL_MODEL_DIR` to a protected persistent directory for hosted deployment. The account sidebar can download the current user's artifact; the Movement tab can delete just that artifact while retaining labels and match history. Account deletion removes the artifact directory as well.

Private models are not shared across users, and coach labels are not used to retrain the shared YOLO or TrackNet vision models. Keep `RALLYIQ_DB_PATH` and `RALLYIQ_PERSONAL_MODEL_DIR` on persistent, access-controlled storage if the app is hosted.
## Inference modes and performance

The uploaded-video pipeline performs an offline TrackNet pass at the exact frame indices selected by the user's analysis rate. It decodes all intervening source frames to preserve four consecutive frames of temporal context, but runs the model only for the selected output indices. A 6.25 FPS analysis rate on a 25 FPS source therefore requests roughly one-quarter as many model calls as full-source inference. Unsampled frames do not enter the kinematics sequence; only short gaps between selected observations are eligible for explicitly tagged interpolation. The pipeline then reopens the video for sampled player detection, optional pose, track construction, and annotated replay generation. If the container reports no total frame count, RallyIQ still performs timestamp-based selection while decoding. Its median background uses deterministic streaming reservoir sampling when random-access frame seeking is unavailable.

The experimental local webcam monitor remains sequential: each current frame is evaluated from the preceding four frames. This minimizes live latency and avoids waiting for a batch to fill. For a CPU-only machine, expect the offline TrackNet pass to be slower than YOLO at the same video duration; a CUDA device is recommended for longer clips. TrackNet uses channels-last tensor layout; CUDA runs use FP16 autocast. CPU inference caps Torch intra-op threads at four by default (or the machine's reported CPU count if lower). Set `RALLYIQ_TRACKNET_CPU_THREADS=2` (or another positive integer) before launching RallyIQ to tune this on a CPU host.

## Court detection

Without a trained checkpoint, automatic court registration uses multi-frame OpenCV line-family geometry. When `models/court_keypoints/court_keypoints_best.pt` exists, the learned 14-landmark detector is attempted first and the geometry detector remains the fallback. Both approaches can fail on camera pans, extreme oblique views, indoor glare, ads, partial courts, doubles-only views, and heavy occlusion. When registration evidence is weak, inspect and correct the boundaries manually.

## Train the 14-point court-keypoint model

RallyIQ includes an optional trainable court-registration model based on the public 8,841-image tennis-court keypoint dataset. Each 1280×720 image has 14 court landmarks. The publisher's Hugging Face dataset card lists MIT metadata; the dataset is approximately 7.26 GB. The original GitHub implementation does not include a license file, so retain the dataset's attribution and review the source/archive notices before redistributing any data or weights.

- Dataset: https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset
- Original project and dataset description: https://github.com/yastrebksv/TennisCourtDetector

With Python, PyTorch, torchvision, and a compatible GPU installed:

```powershell
python -m pip install huggingface_hub
python scripts/train_court_keypoints.py --download --epochs 35 --batch-size 8
```

The script downloads and extracts the dataset, trains a ResNet-18 heatmap model, evaluates mean/median keypoint localization error and PCK@7 px on the provided validation split, and writes the best checkpoint to `models/court_keypoints/court_keypoints_best.pt`. Keep this separate from the optional TrackNet fine-tuning environment if your PyTorch/torchvision versions differ.

When that checkpoint exists, RallyIQ will attempt learned 14-point registration on sampled video frames, require temporal agreement or a strong single-frame keypoint score, and fall back to the OpenCV line-family detector if the learned model fails or is uncertain. The confidence values are model/line evidence scores, not calibrated probabilities. Training has not been run as part of this repository update; do not assume the learned checkpoint exists until the script has completed and the validation metrics have been reviewed.

## Speed, trajectory, and spin

- The app plots the observed image-plane ball trail and estimates image velocity in pixels/second from frame timestamps.
- A floor homography does **not** convert an airborne ball's image coordinate into a true 3-D position. Do not treat projected court coordinates or pixel velocity as radar-equivalent mph.
- Defensible physical speed requires calibrated camera geometry plus suitable temporal observations; multi-view or high-speed calibrated footage is better. Future implementation should include camera calibration, uncertainty propagation, and independent radar validation.
- Spin is not inferred from the ordinary match video in this build. Surface-texture periodicity approaches need a sufficiently large, sharp ball image and high frame rate. A 2026 single-camera study reported a controlled setup at 100 FPS; this is not evidence that spin can be recovered from every broadcast clip. The app therefore reports why spin is unavailable rather than fabricating RPM.

## Real-time wording

RallyIQ has two separate operating modes: the Streamlit app analyzes uploaded clips and generates a near-real-time replay; `scripts/live_camera.py` provides an experimental local OpenCV webcam monitor on the user's computer. The live mode is not part of the hosted Streamlit app and does not currently save live sessions or provide match-level event analytics. It displays apparent image-plane velocity only.
