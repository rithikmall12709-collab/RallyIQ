# RallyIQ test report

**Run date:** 2026-12-24

## Automated checks

- `python -m unittest discover -s tests -v`: **6 tests passed**.
- `python -m py_compile app.py evaluate_ball_tracking.py train_decision_model.py`: passed.
- ZIP integrity check: passed.

The pipeline integration test creates a short synthetic MP4 and injects a deterministic fake detector. It confirms that OpenCV video decoding, frame sampling, player/ball tracker updates, event generation, annotated MP4 writing, and CSV/JSON exports work together. The ball evaluator is tested against small synthetic labels with known expected precision, recall, and localization error.

## Not yet verified

- Real YOLO11n inference on a public tennis video.
- Actual ball-tracking accuracy against RacketVision labels.
- Full Streamlit UI execution or hosted deployment.

The execution environment used for this report has Python 3.13.5, while the project intentionally targets Python 3.10–3.12. Streamlit and Ultralytics are not installed in this runtime, and external video downloads are blocked. Therefore, no real-footage or full-app run is claimed. Use `TEST_DATA.md` to download the MIT-licensed RacketVision sample and run the real evaluation on a Python 3.12 machine with project dependencies installed.
