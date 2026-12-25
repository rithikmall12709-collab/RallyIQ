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

The script checks for an NVIDIA GPU, clones the official MIT reference implementation, downloads the public RacketVision dataset and official pretrained TrackNetV3 weights, extracts tennis frames and median backgrounds, creates a tennis-only 12-epoch fine-tuning config, and invokes the upstream trainer.

Training is resource intensive. The supplied upstream code/configuration has not been executed on this user's machine in this session; verify the environment and training logs. For serious model selection, keep the official held-out test split untouched, evaluate precision/recall/F1 and localization error, and compare against the pretrained checkpoint. Do not call training complete until a checkpoint exists and held-out evaluation improves.

The in-app TrackNet adapter expects the official \`balltrack_best.pth\` state dictionary at \`models/racketvision/balltrack_best.pth\`. Download it with:

\`\`\`powershell
python scripts/download_racketvision.py --data-dir data/racketvision --checkpoint
\`\`\`

That command downloads the official pretrained checkpoint; it is not the same as RallyIQ-specific fine-tuning.

## Court detection

RallyIQ's new automatic court-registration fallback uses multi-frame OpenCV line-family geometry. It estimates the two sideline lines and two baselines and reports confidence/diagnostics. It is deliberately conservative: camera pans, extreme oblique views, indoor glare, ads, partial courts, doubles-only views, and heavy occlusion can defeat it. When confidence is low, use the existing manual correction controls.

This is not a trained court-keypoint model. A separate 8,841-image tennis court-keypoint dataset is published on Hugging Face under an MIT metadata declaration, but its original source and annotation archive should be audited and normalized before adding it to the training pipeline: https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset

## Speed, trajectory, and spin

- The app plots the observed image-plane ball trail and estimates image velocity in pixels/second from frame timestamps.
- A floor homography does **not** convert an airborne ball's image coordinate into a true 3-D position. Do not treat projected court coordinates or pixel velocity as radar-equivalent mph.
- Defensible physical speed requires calibrated camera geometry plus suitable temporal observations; multi-view or high-speed calibrated footage is better. Future implementation should include camera calibration, uncertainty propagation, and independent radar validation.
- Spin is not inferred from the ordinary match video in this build. Surface-texture periodicity approaches need a sufficiently large, sharp ball image and high frame rate. A 2026 single-camera study reported a controlled setup at 100 FPS; this is not evidence that spin can be recovered from every broadcast clip. The app therefore reports why spin is unavailable rather than fabricating RPM.

## Real-time wording

RallyIQ currently analyzes uploaded clips and generates a near-real-time replay. It is not a live court-side camera feed. Live inference would require a streaming capture interface, bounded frame queues, GPU scheduling, and a separate performance budget.
