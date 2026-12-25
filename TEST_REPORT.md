# RallyIQ test report

**Updated:** 2026-12-25

## Automated tests

- Latest current-head dual-version matrix: **137 tests passed on Python 3.12 and 137 tests passed on Python 3.14** in [run 51848878917](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51848878917).
- Both matrix jobs passed Python module compilation, the Streamlit `AppTest` startup smoke test (including the no-video Coach Studio landing page), and the synthetic end-to-end MP4 pipeline test.
- Regression coverage includes eight-focus coach-plan generation, session-duration accounting, progression and Markdown export, evidence-quality and movement caveats, private plan storage/export/account isolation/deletion, draggable court-handle construction and source-frame coordinate conversion, extra/missing/duplicate-handle handling, court geometry and calibration validation, high-resolution court coordinate rescaling, missing/invalid FPS handling, selected-frame TrackNet inference and source-frame indexing, metadata-free YOLO source-frame accounting and progress, timestamp-aware sparse ball kinematics, event-window segmentation for same and different players, LSTM training-FPS gating and measured forecast horizon, safe weights-only model loading, match/review account isolation, private-data export/deletion, cadence-aware bounded tracking history, reduced-memory capture-quality sampling, metadata-free video sampling/background estimation, and stale-temp-file cleanup.


## Public-footage benchmark

The latest controlled ball-localization comparison uses one 8-second, 1920×1080, 25 FPS segment from the public RacketVision dataset. The evaluator found 31 sampled frames with aligned annotations and used a 30-pixel localization tolerance.

| Metric | YOLO COCO fallback | RacketVision TrackNetV3 |
|---|---:|---:|
| Precision | 0.7000 | 0.7419 |
| Recall | 0.2258 | 0.7419 |
| F1 | 0.3415 | 0.7419 |
| Mean matched localization error | 9.496 px | 10.281 px |
| Median matched localization error | 12.055 px | 7.662 px |

TrackNetV3 achieved about 2.17× the F1 and 3.28× the recall on this small sample. YOLO had a slightly lower mean localization error among its matched detections. Full protocol and limitations are in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

The selected-timestamp inference optimization reduced TrackNet model calls from 200 to 50 (75% fewer) on the same 8-second clip. Two successful sampled CPU runs took 43.904 and 75.054 seconds, corresponding to 1.14 and 0.67 predictions per second. The earlier full-source baseline took 389.422 seconds, so the first sampled run was 5.19× faster. The 43.9–75.1-second spread reflects GitHub-hosted CPU runner variability; both sampled runs remain 5.5–9.3× slower than the selected 6.25 FPS analysis cadence and are not real-time.

The automatic court-registration diagnostic had a mean corner error of 262.03 px against a manually estimated reference quadrilateral. That reference is not official ground truth; the result nevertheless supports keeping visual user confirmation in the workflow.

## Still not verified

- A public Streamlit Community Cloud deployment; the app is currently run locally.
- End-to-end browser upload and processing on a hosted deployment.
- RallyIQ-specific TrackNet fine-tuning or a trained LSTM trajectory checkpoint; neither checkpoint is bundled.
- Local webcam performance across actual camera devices and local CPU/GPU configurations.
- Generalization across multiple matches, camera angles, courts, lighting conditions, and doubles footage.
- Radar-equivalent mph, spin RPM, 3-D ball flight, confirmed bounce/contact labels, or tactical-score validity against independent coach assessments.

RallyIQ remains a research prototype. Ball and event outputs are reviewable estimates; the published benchmark is a small-sample comparison, not a production-accuracy claim.
