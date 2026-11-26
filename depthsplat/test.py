"""Original test entry point with a paired Exact/CrossPressor launcher.

Use --help for checkpoint/index/data paths, --mode exact|crosspressor|both,
and --task render|quality|runtime. --dry-run never launches inference.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zpressor.reproduce import main


if __name__ == "__main__":
    main(backbone="depthsplat", dataset="dl3dv")
