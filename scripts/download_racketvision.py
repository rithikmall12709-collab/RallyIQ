"""Download the public RacketVision tennis data and optional official weights.

Requires: pip install huggingface_hub
Dataset license stated by publisher: MIT. Keep data out of the RallyIQ git repo.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download, hf_hub_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/racketvision")
    parser.add_argument("--include-all-sports", action="store_true")
    parser.add_argument("--checkpoint", action="store_true", help="also download official TrackNetV3 ball checkpoint")
    args = parser.parse_args()

    local = Path(args.data_dir).resolve()
    local.mkdir(parents=True, exist_ok=True)
    patterns = None if args.include_all_sports else [
        "tennis/**",
        "annotations/**",
        "README.md",
    ]
    print(f"Downloading RacketVision dataset to {local}")
    print("This is a multi-gigabyte download; allow disk space and time.")
    snapshot_download(
        repo_id="linfeng302/RacketVision",
        repo_type="dataset",
        local_dir=str(local),
        allow_patterns=patterns,
    )
    if args.checkpoint:
        weights_dir = Path("models/racketvision")
        weights_dir.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(
            repo_id="linfeng302/RacketVision-Models",
            repo_type="model",
            filename="checkpoints/balltrack_best.pth",
        )
        target = weights_dir / "balltrack_best.pth"
        target.write_bytes(Path(path).read_bytes())
        print(f"Saved official TrackNetV3 checkpoint to {target}")
    print("Download complete. See TRAINING.md before training or redistributing data.")


if __name__ == "__main__":
    main()
