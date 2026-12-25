"""Download official RacketVision TrackNetV3 checkpoint without the dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="models/racketvision/balltrack_best.pth")
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    cached = hf_hub_download(
        repo_id="linfeng302/RacketVision-Models",
        repo_type="model",
        filename="checkpoints/balltrack_best.pth",
    )
    destination.write_bytes(Path(cached).read_bytes())
    print(f"Downloaded official TrackNetV3 checkpoint to {destination}")


if __name__ == "__main__":
    main()
