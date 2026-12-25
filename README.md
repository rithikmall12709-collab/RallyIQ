# RallyIQ — AI Tennis Performance Intelligence

RallyIQ is a computer-vision research prototype for turning tennis footage into reviewable player/ball tracks, candidate shot events, and interpretable tactical features.

**Status:** MVP / research prototype. This repository does not claim production-grade tennis ball tracking or a validated tactical decision-quality model.

## Live demo and source

- Live application: not deployed yet. Follow [`STREAMLIT_DEPLOY.md`](STREAMLIT_DEPLOY.md) to connect Streamlit Community Cloud and publish the app. See [`STREAMLIT_DEPLOY.md`](STREAMLIT_DEPLOY.md) for the exact deployment and smoke-test steps.
- Portfolio page: [`docs/index.html`](docs/index.html) (enable GitHub Pages from the `docs/` folder to publish it).
- Automated public-footage benchmarks: [baseline YOLO benchmark](https://github.com/rithikmall12709-collab/RallyIQ/actions/workflows/public-video-benchmark.yml), [YOLO vs. TrackNetV3 comparison](https://github.com/rithikmall12709-collab/RallyIQ/actions/workflows/tracknet-benchmark.yml), and [standalone court-registration evaluation](https://github.com/rithikmall12709-collab/RallyIQ/actions/workflows/court-registration-benchmark.yml) against a manually estimated reference quadrilateral.
- Published measurements and limitations: [benchmark results](BENCHMARK_RESULTS.md), including the first TrackNetV3 vs. YOLO comparison and the court-registration diagnostic.
- Source code: this GitHub repository.
- Public test-data instructions: see [`TEST_DATA.md`](TEST_DATA.md).

[Model card and provenance](MODEL_CARD.md) · [Training and evaluation guide](TRAINING.md)

## Run RallyIQ locally (Windows)

1. Open the [RallyIQ repository](https://github.com/rithikmall12709-collab/RallyIQ), select **Code → Download ZIP**, and extract the folder.
2. Install Python 3.14 with the Python launcher. From PowerShell, run `winget install --id Python.Python.3.14 --exact` if it is not already installed.
3. Open the extracted `RallyIQ` folder and double-click **`Open_RallyIQ.bat`**.
4. On first launch, RallyIQ creates its local `.venv-3.14` environment and installs the packages in `requirements.txt`. Keep the terminal window open.
5. Open **http://localhost:8501** in your browser. Upload a short MP4 (the public demo limit is 50 MB and 45 seconds), drag the four colored handles onto the singles-court corners, confirm the outline, and run the match analysis. Open **Coach Studio** to choose a development focus and generate a progressive weekly practice plan.
6. To stop RallyIQ, return to the terminal window and press **Ctrl+C**. Later launches use the same `Open_RallyIQ.bat` shortcut and skip dependency installation when requirements have not changed.

For the experimental local webcam monitor, launch the main app once to create the environment, then double-click **`Open_RallyIQ_Live.bat`**. It opens a separate OpenCV window; press **Q** or **Esc** to close it. The live monitor is experimental and does not yet provide the full match-review workflow.

**There is no hosted live app yet.** `http://localhost:8501` works only on the computer running RallyIQ. The Streamlit deployment guide is separate: [STREAMLIT_DEPLOY.md](STREAMLIT_DEPLOY.md).

## Current computer-vision capabilities

- **Court registration and calibration:** first tries an optional trained 14-landmark ResNet-18 heatmap model, then falls back to multi-frame OpenCV line-family geometry. Both report uncalibrated evidence scores. The Match Lab now provides a draggable four-corner editor on the selected video frame, a live projected court-line overlay, a per-frame automatic re-detect action, reset-to-auto, and convex/in-frame geometry checks; analysis still requires visual confirmation. Drag handles to the four singles-court baseline/sideline intersections, not the doubles alleys. The learned model can be trained on the public 8,841-image court-keypoint dataset using `scripts/train_court_keypoints.py`.
- **Temporal ball model:** can load the official RacketVision TrackNetV3 checkpoint from `models/racketvision/balltrack_best.pth`. The model is optional; without it the app falls back to the general-purpose YOLO sports-ball class.
- **Timestamp-aligned ball inference:** offline TrackNet batches four consecutive source-frame windows only at the user-selected analysis timestamps. Intervening frames are decoded to preserve temporal context, but no unnecessary model call is made; lower analysis rates trade path density for faster CPU processing. The local webcam monitor remains sequential.
- **Trajectory review:** RallyIQ retains original video timestamps, marks short-gap interpolation, and estimates apparent image velocity/direction/acceleration at the selected ball-observation cadence. Trajectory-change candidates use consecutive observed samples and are withheld when time gaps become too large. An optional public-footage-trained LSTM forecasts five future image-space positions only when enough recent observations meet its input requirements and the selected observation cadence matches the checkpoint's recorded training FPS (within 10%). These are not a 3-D flight reconstruction or radar-calibrated mph.
- **Optional player pose:** Ultralytics COCO pose estimates 17 body keypoints on sampled frames, draws a skeleton overlay, and exports keypoints. A derived player-movement summary uses court-plane foot positions; it is not a biomechanical stroke assessment.
- **Spin honesty gate:** the app reports why spin is unavailable rather than inventing RPM. Specialized high-speed capture and visible ball-seam motion are prerequisites; a validated spin estimator is not yet implemented.
- **RallyIQ Coach Studio:** available even without uploading a video. Builds progressive 2–4 day practice plans across footwork, forehand, backhand, serve, return, volley, rally tolerance, and match patterns. Plans include timed drills, coaching cues, progress measures, session checklists, and a Markdown export. Signed-in players can save and reload private plans across sessions; plans are included in the account JSON export. After a match, Coach also shows clip-derived player movement and tracking-quality caveats without treating candidate contacts as confirmed strokes or claiming validated technique diagnosis. It is rules-based in this prototype, not a generative AI coach.
- **Aesthetic refresh:** dark court-inspired Match Lab interface, confidence/status indicators, and dedicated map, trajectory, event, replay, and coach-review tabs.

## Public model training

- Ball model: see [TRAINING.md](TRAINING.md) for the public RacketVision tennis subset, official TrackNetV3 checkpoint, and optional fine-tuning workflow.
- Court model: `python scripts/train_court_keypoints.py --download --epochs 35 --batch-size 8` downloads the 7.26 GB public 14-landmark dataset and trains a court-keypoint model. It writes to `models/court_keypoints/court_keypoints_best.pt`.
- Trajectory model: `python scripts/train_trajectory_predictor.py --data-dir data/racketvision --download --epochs 50 --batch-size 256` trains a ball-only LSTM on the public RacketVision tennis annotations. It forecasts 5 future image positions from 20 observations and writes `models/trajectory/ball_lstm_best.pt`; the checkpoint records training FPS (default 25, configurable with `--training-fps`) and the app withholds forecasts at mismatched analysis rates. Evaluate the untouched test split with `python scripts/evaluate_trajectory_predictor.py --data-dir data/racketvision`.
- Training is optional; no model is automatically trained from user uploads. The pretrained TrackNet checkpoint can be downloaded in the app. Court and trajectory models become active only after local training creates their checkpoints. See [TRAINING.md](TRAINING.md).

## Player accounts and private personalization

Accounts are optional; guest users can still analyze videos. A signed-in account can save structured match summaries and human-reviewed event labels. It can also select which detected track represents the account holder in a match. Only those selected tracks contribute to that account's movement history and private trend comparisons. The sidebar provides JSON export of account-owned structured data, a download for the private coach-rating model artifact, and a confirmed account-deletion control; original videos are not stored in the account database or included in exports. The Movement tab also lets a player delete only their private coach-rating model while keeping labels/history for future retraining.

The shared vision checkpoints are not retrained from uploads or feedback. Human labels are saved per account. Each player can explicitly train an optional private Random Forest that predicts how their coach has historically rated confirmed, self-hit events (1–5). Training requires at least 30 rated events across 3 matches, holds out whole matches, and saves the model only if its MAE beats a constant-mean baseline. The artifact is stored under a hashed user-specific directory; it is not pooled with another account and does not affect tactical decision scores. This is subjective coach-rating personalization, not a validated stroke-quality model.

Uploaded videos and generated analysis files are held separately in temporary storage, not in the account database. The app provides immediate manual deletion for the active session and makes a best-effort cleanup of temporary entries older than 24 hours when a new Streamlit session starts; this is not a background timer or a guaranteed deletion schedule. Do not upload confidential footage.

The default SQLite database is stored under `data/`, which is ignored by Git. Private coach-rating artifacts default to `models/users/`, also ignored by Git. For a persistent hosted deployment, configure `RALLYIQ_DB_PATH` and `RALLYIQ_PERSONAL_MODEL_DIR` to protected persistent storage. Do not use an ephemeral local filesystem for account persistence or private model artifacts.

## System architecture

```mermaid
flowchart TD
    A[Match video] --> B[Selected-timestamp ball inference]
    A --> C[Sampled player frames]
    B --> D[TrackNetV3 optional / YOLO fallback]
    C --> E[YOLO player tracking + optional body pose]
    D --> F[Ball trajectory + image kinematics]
    E --> G[Player tracks + movement metrics]
    F --> H[Automatic court registration]
    G --> H
    F --> I[Optional LSTM future-path forecast]
    H --> J[Candidate shot-event extraction]
    J --> K[Explainable tactical features]
    K --> L[Heuristic score or coach-trained regressor]
    L --> M[Interactive review + CSV / JSON / MP4 exports]
```

## What the MVP does

- **Video ingest and capture diagnostics:** MP4, MOV, AVI, MKV, and M4V. Before analysis, RallyIQ samples the clip for resolution, FPS, brightness, blur, and likely camera movement, then surfaces actionable warnings.
- **Player detection:** Ultralytics YOLO11n using the general-purpose COCO `person` class.
- **Ball detection:** optional TrackNetV3 temporal heatmap checkpoint trained for racket-sports footage; falls back to COCO `sports ball` when the checkpoint is not installed.
- **Player tracking:** gap-aware distance/velocity association with clip-local IDs; identities can still switch after long occlusions or camera cuts.
- **Court calibration:** optional trained 14-point ResNet-18 keypoint inference when `models/court_keypoints/court_keypoints_best.pt` exists, otherwise multi-frame OpenCV line-family geometry; manual correction remains available. Evidence scores are uncalibrated, not probabilities.
- **Candidate shot events:** proximity windows are merged into probable contact events with estimated hitter and target.
- **Tactical baseline:** the code retains explainable feature/coach-model infrastructure, but current events do not receive a tactical-quality score until a verified bounce/landing point is available. Airborne floor projections are diagnostic only.
- **Human event review:** confirm/reject proximity-based contact candidates and separate trajectory-change candidates, correct shot/context labels, record coach rating, winner ID and notes, then export labeled rows. Signed-in users can persist reviews privately to their account.
- **Trajectory-change candidates:** use time-aware direction changes across consecutive observed ball samples to flag possible near-player contacts and unassociated vertical-reversal/bounce candidates. Large observation gaps are excluded. These are ambiguous review candidates, not confirmed hits.
- **Player accounts and personalization:** optional account creation, scrypt password hashes, account-scoped match history and review labels. Players can identify their own track in each match; only explicitly selected self-tracks contribute to private movement history and coach-reviewed stroke profiles. Each account can also explicitly train a private Random Forest to predict its coach's historical 1–5 ratings from confirmed self-hit events. This is account-specific rating personalization, not per-user vision-model fine-tuning.
- **Optional supervised model:** train a Random Forest regressor from reviewed coach labels using `train_decision_model.py`.
- **Exports:** annotated sampled-frame MP4, event CSV, all tracks, timestamped ball-observation kinematics with original source-frame IDs, pose keypoints, movement summary, and JSON summary. The summary's ball-observation availability is not a detector-accuracy score; use annotated precision/recall/F1 for that. Optional LSTM forecasting appears only when a locally trained checkpoint exists.


## Latest ball-localization comparison (2026-12-25)

The latest controlled comparison evaluates the general-purpose YOLO fallback and the official pretrained RacketVision TrackNetV3 model on the same 8-second public tennis segment. Both use the same 31 labeled frames and a 30-pixel localization tolerance.

| Metric | YOLO COCO fallback | RacketVision TrackNetV3 |
|---|---:|---:|
| Precision | 0.7000 | 0.7419 |
| Recall | 0.2258 | 0.7419 |
| F1 | 0.3415 | 0.7419 |
| Mean matched localization error | 9.496 px | 10.281 px |
| Median matched localization error | 12.055 px | 7.662 px |

TrackNetV3 achieved about 2.17× the F1 and 3.28× the recall on this small sample, while YOLO had a slightly lower mean error among its matched detections. The comparison is limited to one 8-second segment; it does not establish performance across arbitrary courts, camera angles, lighting conditions, or playing levels. TrackNet's initial full-source CPU baseline was 0.51 predictions/s; selected-timestamp CPU runs ranged from 0.67 to 1.14 predictions/s across GitHub-hosted runners. Both remain below real time at the selected 6.25 FPS analysis cadence. The court detector's automatic quadrilateral estimate also remains unvalidated; the separate geometry diagnostic showed substantial corner error against a manually estimated reference.

See [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md), the [YOLO vs. TrackNetV3 workflow](https://github.com/rithikmall12709-collab/RallyIQ/actions/workflows/tracknet-benchmark.yml), and its [GitHub Actions runs](https://github.com/rithikmall12709-collab/RallyIQ/actions/workflows/tracknet-benchmark.yml) for measurement details and future comparisons. The older YOLO end-to-end baseline follows.

## First public-footage benchmark (2026-12-24)

RallyIQ ran end-to-end on the public RacketVision sample `match100_000.mp4` using CPU inference, sampled at 6.25 FPS from a 25 FPS, 1920×1080 source. The GitHub Actions job downloaded the video and labels, ran YOLO inference, produced annotated video/CSV/JSON outputs, and evaluated ball coordinates against the supplied annotations. The benchmark now uses manually estimated singles-court corners for this broadcast camera and the court-aware player filter.

| Metric | Result |
|---|---:|
| Source frames | 250 |
| Sampled frames | 63 |
| Sampled frames with aligned annotation | 38 |
| Skipped frames without a nearby label | 25 |
| True positives | 8 |
| False positives | 4 |
| False negatives | 30 |
| Precision | 0.6667 |
| Recall | 0.2105 |
| F1 | 0.3200 |
| Mean localization error on matched detections | 8.887 px |
| Candidate shot events | 6 |
| Unique player track IDs after court filtering | 2 |
| Maximum simultaneous player tracks | 2 |
| Raw person detections across sampled frames | 836 |
| Person detections retained near the singles court | 105 |
| Player tracks created | 21 |

**Interpretation:** The general-purpose detector found relatively few annotated ball positions (21.1% recall at the chosen 30-pixel tolerance), although two-thirds of its returned detections matched within tolerance. The 8.887-pixel localization error is conditional on the eight true-positive matches; it does not describe missed frames. Court-aware filtering reduced 836 raw person detections to 105 on-court candidates and produced two player track IDs for this singles clip. Six shot events are candidates, not manually verified contacts. The court corners were hand-estimated for this one camera view; this does not validate automatic court calibration.

This is a first baseline on one short clip, not a representative benchmark or evidence of coaching-grade performance. Improve recall and tracking continuity, then evaluate across multiple clips, camera angles, and lighting conditions. The full run and seven-day downloadable artifacts are available in [GitHub Actions run 51533969408](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51533969408).

## Important limitations

The general-purpose COCO sports-ball class is not a tennis-specific detector. Ball recall will vary substantially with camera angle, resolution, lighting, blur, and occlusion. The tracker is a lightweight association heuristic, not a learned multi-object tracker. Player IDs can switch after missed detections or large movement.

Shot events and shot labels are candidate estimates for manual review. The current labels `serve candidate`, `volley candidate`, and `groundstroke candidate` are rough position-based guesses, not validated stroke recognition. Airborne ball pixels are not converted to true floor coordinates; `projected_court_x/y` are diagnostic-only floor projections, never landing points. No tactical-quality score is emitted until a bounce/landing point is independently verified. A future validated decision model will also need spin, velocity vector, player acceleration, opponent reachable area, rally score, and player risk preference.

The optional court-keypoint and trajectory LSTM models have training scripts but are not trained or bundled in this repository. Reliable impact/bounce localization, racket keypoint inference in the app, validated stroke classification, 3-D ball-flight reconstruction, physical speed/spin estimation, and a coach-validated decision-quality model are not yet complete. The current automatic court detector uses geometry unless a trained court checkpoint is installed; its evidence score is not a calibrated probability.

## Requirements

- Python 3.10–3.14 (on Windows, use Python 3.14; the current OpenCV Windows wheels do not cover Python 3.15).
- 8 GB RAM minimum; 16 GB recommended.
- CPU inference works, but can be slow. A compatible CUDA-enabled PyTorch install can accelerate local analysis.
- Fixed full-court video is strongly preferred.

## Run locally (Windows PowerShell)

From the repository root, double-click `Open_RallyIQ.bat`, or run the PowerShell launcher:

```powershell
.\scripts\run_rallyiq.ps1
```

The launcher creates the shared `.venv-3.14` environment used by both uploaded-video analysis and the local webcam tool, installs dependencies when `requirements.txt` changes, and starts the app at `http://localhost:8501`. Use `-ForceInstall` to reinstall/update dependencies. If PowerShell blocks local scripts, run `Set-ExecutionPolicy -Scope Process Bypass` in that terminal and then start the launcher.

Manual setup is also supported:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Run locally (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first real inference run downloads `yolo11n.pt` if it is not already cached. That requires internet access. To install the official tennis-capable TrackNetV3 checkpoint, use the in-app **Download pretrained tennis ball model** button or run `python scripts/download_tracknet.py`. The checkpoint is ignored by Git and remains in `models/` locally.

## Public demo safeguards

The Streamlit configuration limits uploads to 50 MB. The application also limits each clip to 45 seconds, gives each session a separate upload/result path, and provides a manual delete control. On new app-session startup, RallyIQ makes a best-effort pass to remove temporary upload/result entries older than 24 hours. This is not a background cleanup timer or guaranteed deletion schedule; active long-lived sessions may retain files until manual deletion or a later cleanup pass. The optional SQLite account database stores structured summaries and labels, not uploaded videos. Its default path is `data/rallyiq_accounts.sqlite3`; set `RALLYIQ_DB_PATH` to a persistent mounted volume before hosted use because ephemeral hosts can discard local files. Account authentication is a prototype and does not yet include email verification, password reset, MFA, abuse throttling, or production security hardening.

When used locally, video processing happens on the user's computer. When hosted, uploaded video is sent to the hosting provider's server and may be temporarily stored there for processing. Do not upload private footage or videos of people who have not consented. These safeguards are basic demo controls, not a full privacy or multi-user security system.

For a public demo, use short clips and expect CPU processing to be slow. Streamlit Community Cloud may not have enough RAM/CPU for longer videos or multiple concurrent users. A separate GPU-backed processing worker would be the next architectural step if usage grows.

## Local live-camera mode (Windows)

After running `Open_RallyIQ.bat` once and installing the dependencies, double-click `Open_RallyIQ_Live.bat` in the repository root. It opens a separate OpenCV window and processes a local webcam feed. Press `Q` or `Esc` in that window to exit.

During the TrackNet background warm-up, keep the camera fixed and the court empty. Use a stable elevated camera angle. If the camera is not index 0, edit the launcher or run `python scripts/live_camera.py --camera 1`. Use `--skip-players` to avoid player inference while keeping the ball detector active. With the TrackNet checkpoint installed, this disables YOLO entirely; without TrackNet, YOLO runs only the COCO sports-ball class. Live mode uses one YOLO forward pass per frame when both players and ball need YOLO detection.

Live mode displays image-plane velocity in px/s, not physical mph. It does not estimate spin RPM, and it is not a full 3-D physics reconstruction. Performance depends on the local CPU/GPU and camera resolution. Hosted Streamlit deployments cannot access the visitor's webcam; this mode must run locally.

## Deploy to Streamlit Community Cloud

1. Push the contents of this repository to a GitHub repository. `app.py` and `requirements.txt` must be at the repository root.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub repository.
3. Select branch `main` and main file path `app.py`.
4. Select Python 3.14 in the deployment's advanced settings.
5. Deploy and inspect the build logs if dependency installation fails.
6. Test the hosted app using a short, non-sensitive video.

The hosted version processes uploads on the host, not on the visitor's computer. Keep the upload limit and privacy notice in place.

## Video and court-calibration workflow

1. Record from a fixed, elevated position with both singles sidelines and both baselines visible.
2. Start with a 20–45 second clip, landscape orientation, and bright lighting.
3. Upload the clip in RallyIQ.
4. Review the automatic court outline and its line-evidence score.
5. Use the correction expander only if the green outline misses a court line; the corner order is near-left, near-right, far-right, far-left.
6. Start at 8–12 sampled frames per second. With TrackNet installed, try 24–30 FPS if your hardware can keep up.
7. Review the 2D ball trajectory, court projection, optional pose overlay, annotated replay, and CSV exports. Reject false contacts and incorrect destinations before using the events as labels.

## Testing

Run the current automated suite:

```bash
python -m unittest discover -s tests -v
```

The automated suite now covers Streamlit startup, court mapping and synthetic court registration, image-plane kinematics and gap interpolation, spin-quality gating, pose assignment and player movement metrics, ball/player tracking gaps, candidate event extraction, end-to-end video processing, account authentication, cross-user data isolation, review-label persistence, and self-player history selection. Check the latest [GitHub Actions run](https://github.com/rithikmall12709-collab/RallyIQ/actions) for the current test count and result. The smoke test uses generated video frames and a fake detector. It validates video decoding, sampling, tracking, event generation, and output writing; it does **not** test real YOLO accuracy.

For the public RacketVision data, pretrained TrackNetV3 checkpoint, training recipe, licensing, and the limits on speed/spin measurements, see [`TRAINING.md`](TRAINING.md) and [`TEST_DATA.md`](TEST_DATA.md). The public RacketVision dataset is a useful next evaluation set. Report precision, recall, and pixel localization error only after matching RallyIQ samples to the ground-truth frame indices and coordinates.

## Coach-label collection

1. Export candidate events from multiple matches.
2. Have coaches rate decision quality from 1–5 without first revealing the point outcome.
3. Record `point_winner_id` when known.
4. Preserve `match_id` so training and evaluation can split by match.
5. Compare heuristic scores to coach ratings and point outcomes separately.

Suggested rating scale:

- **1:** clearly poor choice for the observed position and rally context.
- **2:** below-average option with a meaningful tactical downside.
- **3:** defensible or neutral choice.
- **4:** strong choice given the observed context.
- **5:** excellent choice that exploits the tactical situation.

The point outcome is not proof of decision quality. Keep shot selection, execution quality, and outcome as separate concepts.

## Train the optional coach-supervised model

Combine reviewed event exports into one CSV with all `FEATURE_COLUMNS` and a `coach_rating` column (1–5). Include a `match_id` column for match-held-out validation.

```bash
python train_decision_model.py --data labeled_events.csv
```

The trainer reports held-out MAE and R², then fits the model to all supplied labels and saves `rallyiq/artifacts/decision_model.joblib`. The app uses it on the next analysis run. A small or one-match dataset is not evidence of generalization. Prefer multiple coaches, adjudicated disagreements, and validation splits by player and match.

## Project structure

```text
rallyiq/
├── app.py
├── train_decision_model.py
├── evaluate_ball_tracking.py
├── requirements.txt
├── requirements-test.txt
├── README.md
├── TEST_DATA.md
├── .streamlit/config.toml
├── .github/workflows/public-video-benchmark.yml
├── rallyiq/
│   ├── court.py
│   ├── detection.py
│   ├── tracking.py
│   ├── events.py
│   ├── decision_model.py
│   └── pipeline.py
└── tests/
    ├── test_core.py
    └── test_pipeline_integration.py
```

## Research roadmap

1. Train a tennis-specific ball detector from annotated frames and hard negatives.
2. Add an uncertainty-aware temporal tracker using optical flow and motion priors.
3. Detect court keypoints automatically and measure homography error.
4. Annotate contact, bounce, and net-crossing events; evaluate with held-out footage.
5. Represent tactical state at contact using player position/velocity, ball state, opponent reachable area, score, and rally phase.
6. Compare heuristic and supervised models against blinded multi-coach ratings.
7. Consider offline reinforcement learning only after the state estimates and labels are reliable.

## Acknowledgments

The public test-data instructions reference the RacketVision dataset by Linfeng Dong and collaborators. See [`TEST_DATA.md`](TEST_DATA.md) for attribution and license details.
