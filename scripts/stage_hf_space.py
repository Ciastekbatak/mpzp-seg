#!/usr/bin/env python3
"""Stage a self-contained Hugging Face Spaces folder (`dist/hf_space_stage/`) ready to push or drag-and-drop."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    src_space = root / "hf_space"
    stage = root / "dist/hf_space_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    # Copy Space README, requirements.txt, app.py, and examples/
    for item in src_space.iterdir():
        dst = stage / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Copy core inference package (`src/mpzp_seg/`) & shared `app_demo.py`
    shutil.copy2(root / "app_demo.py", stage / "app_demo.py")
    shutil.copytree(
        root / "src/mpzp_seg",
        stage / "src/mpzp_seg",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    total_mb = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Staged turnkey Hugging Face Space ({total_mb:.2f} MB) -> {stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
