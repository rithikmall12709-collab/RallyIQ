# RallyIQ benchmark results

Last updated: 2026-12-25

These results are research diagnostics from public RacketVision footage. They are not a certification of RallyIQ performance on arbitrary cameras, courts, lighting, or tennis levels.

## Ball detector comparison

**Reference run:** [GitHub Actions run 51738395240](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51738395240)

The comparison uses the same 8-second, 1920×1080, 25 FPS source-video segment for both detectors. RallyIQ analyzes 50 sampled frames. The evaluator finds 31 sampled frames with aligned public ball annotations; the other 19 sampled frames are omitted from metric calculation because no matching annotation exists at those exact frame indices. A detection is considered localized when its center is within 30 pixels of the annotated center. A detection outside tolerance counts as both a false positive and a false negative.

| Metric | YOLO COCO sports-ball fallback | RacketVision TrackNetV3 |
|---|---:|---:|
| Evaluated labeled frames | 31 | 31 |
| True positives | 7 | 23 |
| False positives | 3 | 8 |
| False negatives | 24 | 8 |
| Precision | 0.7000 | **0.7419** |
| Recall | 0.2258 | **0.7419** |
| F1 | 0.3415 | **0.7419** |
| Mean localization error | **9.496 px** | 10.281 px |
| Median localization error | 12.055 px | **7.662 px** |

TrackNetV3 delivered about 2.17× the F1 and 3.28× the recall on this sample. YOLO's mean error among matched detections was slightly lower (by 0.785 px), while TrackNet found many more annotated ball observations. These are small-sample results from one video segment; multiple matches, camera angles, and lighting conditions are still required before drawing general conclusions.

### TrackNet throughput baseline

The initial unoptimized TrackNet adapter processed 200 decoded source frames in 389.422 seconds on the GitHub-hosted CPU runner: **0.51 source frames/second**. The video itself was captured at 25 FPS. This is inference throughput, not capture FPS and not real-time performance. It is too slow for practical full-match CPU analysis. A separate optimization pass (channels-last layout, controlled CPU threads, and CUDA mixed precision where available) is being evaluated against this baseline.

The first measured run used batches of four consecutive-frame windows. Throughput can differ substantially on a local CUDA GPU; a local GPU result has not yet been measured.

## Court registration diagnostic

**Reference run:** [GitHub Actions run 51734802107](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51734802107)

The automatic OpenCV baseline-camera detector returned a court quadrilateral on five sampled frames. Against the manually estimated reference quadrilateral, the mean corner error was 262.03 px (11.895% of the 1920×1080 image diagonal); the median was 239.88 px and the maximum was 443.21 px.

The reference corners are manually estimated and are **not official court-keypoint ground truth**, so these errors are diagnostic rather than a formal accuracy score. Nevertheless, the mismatch is too large to treat automatic registration as trustworthy. RallyIQ therefore requires the user to visually confirm the four current court boundaries before analysis, and changing any corner resets that confirmation. Strongly off-center or oblique views should use manual calibration.

## What this does and does not establish

- TrackNetV3 is the stronger ball-localization candidate on this one labeled clip.
- The initial TrackNet implementation is not yet fast enough for full-match CPU processing.
- The court detector remains an assistive starting point, not validated automatic calibration.
- These results do not validate mph, spin RPM, 3D flight, bounce labels, shot classification, or tactical scores.
- No custom TrackNet fine-tuning has been completed. The benchmark uses the official public pretrained checkpoint.
