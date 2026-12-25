"""Best-effort cleanup for RallyIQ's temporary upload and result directories."""
from __future__ import annotations

import math
import shutil
import stat
import time
from pathlib import Path
from typing import Iterable


def cleanup_stale_temp_files(
    roots: Iterable[str | Path],
    max_age_seconds: float = 24 * 60 * 60,
    now: float | None = None,
) -> dict:
    """Remove old direct children from explicitly supplied temporary roots.

    The function does not recurse through arbitrary roots or delete the roots
    themselves. Symlinks are unlinked, never followed. Errors are returned so
    callers can log/report best-effort cleanup without preventing app startup.
    """
    if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
        raise ValueError("Temporary-file maximum age must be finite and positive.")
    current_time = time.time() if now is None else float(now)
    if not math.isfinite(current_time):
        raise ValueError("Cleanup reference time must be finite.")

    cutoff = current_time - float(max_age_seconds)
    removed: list[str] = []
    errors: list[str] = []

    for root_value in roots:
        root = Path(root_value)
        try:
            if root.is_symlink() or not root.is_dir():
                continue
            children = list(root.iterdir())
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{root}: {exc}")
            continue

        for child in children:
            try:
                metadata = child.lstat()
                if metadata.st_mtime >= cutoff:
                    continue
                if stat.S_ISDIR(metadata.st_mode) and not stat.S_ISLNK(metadata.st_mode):
                    shutil.rmtree(child)
                else:
                    child.unlink()
                removed.append(str(child))
            except FileNotFoundError:
                continue
            except OSError as exc:
                errors.append(f"{child}: {exc}")

    return {"removed": removed, "errors": errors}
