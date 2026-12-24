# RallyIQ

**AI-assisted tennis video analysis and performance intelligence.**

RallyIQ is a computer-vision prototype that processes tennis footage to detect players and the ball, track object positions, map detections into court coordinates, extract candidate shot events, and generate explainable tactical features.

> **Status:** Research MVP. The current application uses general-purpose pretrained object-detection weights and heuristic tactical scoring. It is not a validated coaching or officiating system. Ball detection, shot-event classification, and tactical recommendations require evaluation against labeled tennis footage and expert review.

## Features

- Streamlit interface for uploading and reviewing tennis footage.
- YOLO-based player and ball detection.
- Player and ball track exports.
- Four-corner court calibration and perspective mapping.
- Candidate shot-event extraction.
- Explainable tactical feature scoring.
- CSV/JSON exports for further analysis.
- Coach-rating workflow and supervised-model training scaffold.
- Ball-tracking evaluation script for comparing detections against frame-level annotations.

## Architecture

```text
Tennis video
    |
    v
Frame sampling (OpenCV)
    |
    v
YOLO object detection
    |
    v
Player / ball association and tracking
    |
    v
Court perspective mapping
    |
    v
Candidate shot-event extraction
    |
    v
Tactical feature scoring
    |
    v
Streamlit dashboard + CSV / JSON exports
```

## Run locally

Python 3.10–3.12 is supported. Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first YOLO run may download model weights. CPU inference is supported; a compatible GPU can improve throughput.

## Run tests

```bash
pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

The automated tests cover core geometry/scoring behavior, ball-metric calculations, and a synthetic end-to-end pipeline run. Synthetic tests do **not** establish real-world tennis tracking accuracy.

## Evaluate against labeled tennis footage

See [TEST_DATA.md](TEST_DATA.md) for instructions to download a sample from the MIT-licensed [RacketVision dataset](https://huggingface.co/datasets/linfeng302/RacketVision). Do not commit downloaded match videos or private footage to this repository.

After processing a clip and downloading the RallyIQ tracks CSV, compare ball detections with annotations:

```bash
python evaluate_ball_tracking.py \
  --video data/match100_000.mp4 \
  --tracks rallyiq_tracks.csv \
  --labels data/match100_000_ball.csv \
  --annotation-width 1920 \
  --annotation-height 1080 \
  --tolerance-px 30
```

The evaluation script reports precision, recall, F1, and localization error at sampled frames with aligned labels. Document the video, sampling rate, tolerance, and annotation source alongside any reported metric.

## Important limitations

1. **Ball tracking:** A small, fast-moving tennis ball is difficult to detect consistently. The current generic detector is not a tennis-specialized ball model.
2. **Shot recognition:** Extracted contacts and shot labels are candidate events that require manual verification.
3. **Tactical score:** The initial score is heuristic and explainable, not a validated measure of decision quality.
4. **Coach agreement:** Reliable supervised evaluation needs independent expert ratings and match-level train/test separation.
5. **Hosted use:** Uploaded video is processed by the hosting provider. Do not upload private footage or recordings without permission. Add appropriate retention controls before broad public use.

## Responsible use and privacy

Use footage you own or have permission to analyze. Avoid uploading identifiable footage of minors without the required consent. Locally run footage remains on the local machine; hosted footage is sent to the application host for processing. Temporary uploaded files should be deleted after analysis.

## Roadmap

- Tennis-specific ball detector and tracking benchmark.
- Better player identity continuity and court calibration.
- Manually verified shot/contact annotations.
- Coach-supervised decision-quality model.
- Held-out match evaluation and ablation studies.
- Scalable processing backend and stronger privacy controls.

## Attribution

RallyIQ's sample evaluation instructions reference [RacketVision](https://huggingface.co/datasets/linfeng302/RacketVision), a multi-sport benchmark distributed under an MIT license according to its dataset card. See [TEST_DATA.md](TEST_DATA.md) and the dataset's own license and citation instructions.

---

**RallyIQ is an engineering and research prototype, not a substitute for a coach's judgment.**
