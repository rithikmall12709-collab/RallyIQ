# RallyIQ test report

**Updated:** 2026-12-24

## Automated tests

- GitHub Actions: **9 tests passed** on Python 3.12.
- `python -m py_compile app.py evaluate_ball_tracking.py train_decision_model.py`: passed.
- Streamlit `AppTest` startup smoke test: passed.
- Synthetic end-to-end MP4 pipeline test: passed.
- Ball-metric evaluator tests: passed.
- Court mapping, singles player filtering, tactical scoring, and velocity-based player tracking tests: passed.

Latest passing CI run: https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51537880636

## Public-footage benchmark

A GitHub Actions runner successfully downloaded and processed the RacketVision sample `match100_000.mp4` with real YOLO inference on CPU. It also generated an annotated MP4, track/event exports, and ball-detection metrics. See [benchmark run 51536916760](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51536916760) and the README for measured metrics.

After court-aware filtering, the sample produced two player track IDs from 836 raw person detections, retaining 105 detections near the calibrated singles court. Ball precision remained 0.6667, recall 0.2105, and F1 0.3200 at a 30-pixel tolerance across 38 aligned sample frames. Mean localization error was 8.887 px on matched detections only. The court points were manually estimated for this camera view.

## Still not verified

- A public Streamlit Community Cloud deployment.
- Upload-to-analysis behavior through a hosted browser session. The startup smoke test verifies the UI opens; the full video pipeline is separately tested on a runner.
- Tactical-decision score validity against independent coach assessments.
- Generalization across multiple cameras, courts, lighting conditions, and doubles.

RallyIQ remains a research prototype. Its general-purpose sports-ball detector has low recall on this sample; shot-event candidates and tactical scores require manual and expert validation.
