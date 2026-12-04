"""Where whatif-simulation is: WHATIF_DIR if set, else the parent folder when this project sits inside that repo
(whatif-simulation/userstudy_web/), else a whatif-simulation folder next to this project."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def whatif_dir() -> Path:
    if os.environ.get("WHATIF_DIR"):
        return Path(os.environ["WHATIF_DIR"]).resolve()
    if (ROOT.parent / "inference.py").is_file() and (ROOT.parent / "datatools").is_dir():
        return ROOT.parent
    return ROOT.parent / "whatif-simulation"
