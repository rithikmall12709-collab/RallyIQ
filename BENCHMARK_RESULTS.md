# RallyIQ benchmark results

Last updated: 2026-12-25

These results are research diagnostics from public RacketVision footage. They are not a certification of RallyIQ performance on arbitrary cameras, courts, lighting, or tennis levels.

## Ball detector comparison

**Reference runs:** [initial benchmark](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51738395240) · [sampled-inference repeat](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51744995300)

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

### TrackNet throughput: original vs. sampled inference

The original unoptimized adapter evaluated every decoded source frame: 200 model predictions took 389.422 seconds on the GitHub-hosted CPU runner (**0.51 predictions/second**). The source video was captured at 25 FPS.

The updated pipeline retains all 200 frames for temporal context but evaluates TrackNet only at the 50 timestamps selected for 6.25 FPS analysis. Two successful hosted-CPU runs processed those 50 predictions in **75.054 seconds (0.67 predictions/second)** and **43.904 seconds (1.14 predictions/second)**. That represents a 75% reduction in model calls; the first sampled run was 5.19× faster than the original 200-call pass. Both sampled runs used channels-last layout, a four-thread CPU cap, and no CUDA mixed precision.

The large run-to-run timing spread occurred with the same model and code path on different GitHub-hosted CPU instances, so it should be treated as runner variability rather than a deterministic second software speedup. The observed sampled-run range is 43.9–75.1 seconds for this 8-second video segment (0.67–1.14 model predictions/second).

The TrackNet run returned a candidate on all 50 selected analysis frames (100% output availability, the same concept as the app's `ball_observation_availability` summary field). This is not an accuracy measure: the labeled evaluation still reports 74.2% precision, 74.2% recall, and 8 false positives.

At the observed 0.67–1.14 predictions/second, CPU inference remains about 5.5–9.3× slower than the selected 6.25 FPS analysis cadence. It is not real-time. These measurements are specific to GitHub-hosted CPU runners and one short clip; local GPU throughput has not been measured.

## Court registration diagnostic

**Reference run:** [GitHub Actions run 51734802107](https://github.com/rithikmall12709-collab/RallyIQ/actions/runs/51734802107)

The automatic OpenCV baseline-camera detector returned a court quadrilateral on five sampled frames. Against the manually estimated reference quadrilateral, the mean corner error was 262.03 px (11.895% of the 1920×1080 image diagonal); the median was 239.88 px and the maximum was 443.21 px.

The reference corners are manually estimated and are **not official court-keypoint ground truth**, so these errors are diagnostic rather than a formal accuracy score. Nevertheless, the mismatch is too large to treat automatic registration as trustworthy. RallyIQ therefore requires the user to visually confirm the four current court boundaries before analysis, and changing any corner resets that confirmation. Strongly off-center or oblique views should use manual calibration.

## What this does and does not establish

- TrackNetV3 is the stronger ball-localization candidate on this one labeled clip and the selected-timestamp inference path reduced model calls by 75%.
- The initial TrackNet implementation is not yet fast enough for full-match CPU processing.
- The court detector remains an assistive starting point, not validated automatic calibration.
- These results do not validate mph, spin RPM, 3D flight, bounce labels, shot classification, or tactical scores.
- No custom TrackNet fine-tuning has been completed. The benchmark uses the official public pretrained checkpoint.
