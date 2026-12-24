# RallyIQ test report

**Run date:** 2026-12-24

## Automated checks

- `python -m unittest discover -s tests -v`: **6 tests passed**.
- `python -m py_compile app.py evaluate_ball_tracking.py train_decision_model.py`: passed.
- ZIP integrity check: passed.
- GitHub Actions source import: passed.

The pipeline integration test creates a short synthetic MP4 and injects a deterministic fake detector. It confirms that OpenCV video decoding, frame sampling, player/ball tracker updates, event generation, annotated MP4 writing, and CSV/JSON exports work together. The ball evaluator is tested against small synthetic labels with known expected precision, recall, and localization error.

## Public-footage benchmark

A separate GitHub Actions runner (Python 3.12) successfully completed a real CPU inference and evaluation run on the RacketVision sample. See the README for measured metrics and caveats, and [the updated run log](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51536916760) for job status. The run downloaded the clip and annotations, executed the YOLO pipeline, generated an annotated MP4 and CSV/JSON artifacts, and evaluated detections against labels.

The current measured baseline is precision 0.6667, recall 0.2105, and F1 0.3200 at a 30-pixel tolerance over 38 aligned sampled frames. Eight detections matched; 30 labeled ball-visible frames were missed. Mean localization error was 8.887 px on matched detections only. After filtering people by calibrated singles-court position, the sample produced two player track IDs (maximum two simultaneous), from 836 raw person detections and 105 retained on-court detections. Six shot events remain candidates requiring manual review. The court points were hand-estimated for this camera view; the run does not validate automatic court calibration.

## Not yet verified

- Full interactive Streamlit UI execution or a live Streamlit Community Cloud deployment.
- Tactical-decision score validity against independent coach ratings.
- Performance on multiple camera angles, lighting conditions, and doubles courts.
- Robustness across multiple clips, courts, angles, lighting conditions, and players.

The automated public-footage benchmark uses a broad image-boundary calibration only; it evaluates ball-center detection and does not validate tactical court geometry or decision quality.
