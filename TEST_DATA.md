# Public tennis test data

RallyIQ can be evaluated with the **RacketVision** dataset by Linfeng Dong and collaborators. Its Hugging Face dataset card lists an MIT license and describes tennis video clips with ball-position CSV annotations. Check the dataset card and any file-level notices before redistributing materials; do not commit downloaded clips to the RallyIQ repository. Keep them in a local `data/` folder, which is ignored by Git.

- Dataset: https://huggingface.co/datasets/linfeng302/RacketVision
- Sample clip: `tennis/videos/match100_000.mp4` (listed as 3.77 MB)
- Ball labels: `tennis/all/match100/csv/000_ball.csv`
- Dataset card / format notes: https://huggingface.co/datasets/linfeng302/RacketVision

## Download one clip on Windows PowerShell

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -L "https://huggingface.co/datasets/linfeng302/RacketVision/resolve/main/tennis/videos/match100_000.mp4" -o data/match100_000.mp4
curl.exe -L "https://huggingface.co/datasets/linfeng302/RacketVision/resolve/main/tennis/all/match100/csv/000_ball.csv" -o data/match100_000_ball.csv
```

## Download one clip on macOS / Linux

```bash
mkdir -p data
curl -L "https://huggingface.co/datasets/linfeng302/RacketVision/resolve/main/tennis/videos/match100_000.mp4" -o data/match100_000.mp4
curl -L "https://huggingface.co/datasets/linfeng302/RacketVision/resolve/main/tennis/all/match100/csv/000_ball.csv" -o data/match100_000_ball.csv
```

Then open RallyIQ, upload `data/match100_000.mp4`, calibrate the four singles-court corners, and analyze the clip. Compare RallyIQ's sampled ball positions against the provided annotation CSV after accounting for the source video's frame rate and RallyIQ's sampling timestamps.

**Important evaluation note:** The released annotation format describes ball centers in 1920×1080 coordinates. Confirm the downloaded video's actual dimensions and frame rate before comparing coordinates. Scale coordinates if the sample clip is stored at a different resolution. Report detection precision/recall and localization error only after matching labels to the exact sampled frame indices. A successful app run is not itself evidence of accurate tracking.

Dataset credit: Dong et al., *Racket Vision: A Multiple Racket Sports Benchmark for Unified Ball and Racket Analysis*, AAAI 2026. Follow the dataset's MIT license and retain its attribution when redistributing derived dataset materials.

## Compare sampled ball positions with ground truth

After running RallyIQ on the sample, download its `tracks.csv` output from the app as `rallyiq_tracks.csv`. Then run:

```powershell
python evaluate_ball_tracking.py --video data/match100_000.mp4 --tracks rallyiq_tracks.csv --labels data/match100_000_ball.csv --annotation-width 1920 --annotation-height 1080 --tolerance-px 30
```

The evaluator aligns RallyIQ's sampled timestamps to source-video frame numbers, rescales annotation coordinates to the actual video dimensions, and reports precision, recall, F1, and localization error at sampled frames with labels. A detection outside the tolerance is counted as both a false positive and a false negative. The default 30-pixel tolerance is a starting point, not a universal standard; report the tolerance and sampling rate with every result.
