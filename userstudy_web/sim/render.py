"""Draw a scene with the Animator of whatif-simulation, so the study shows the model repo's own picture.

A scene is xy (T, 23, 2) in metres from the pitch centre (slot 0 the ball, 1-11 home, 12-22 away) and poss (T,)
the possessor slot of each frame (0 = nobody), the layout of whatif-simulation's datasets. The repo is found by
sim/whatif_path.py (WHATIF_DIR, the parent repo, or a sibling whatif-simulation folder).
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from whatif_path import whatif_dir  # noqa: E402

WHATIF = whatif_dir()
sys.path.insert(0, str(WHATIF))
from datatools.animator import Animator  # noqa: E402
from datatools.config import N_AGENTS, PITCH_X, PITCH_Y, TEAM_SIZE  # noqa: E402

PLAYERS = [f"home_{i}" for i in range(1, TEAM_SIZE + 1)] + [f"away_{i}" for i in range(TEAM_SIZE + 1, N_AGENTS)]
FPS = 5.0


def tracking(xy: np.ndarray) -> pd.DataFrame:
    """xy (T, N, 2) as the Animator's wide frame (visualize.scene_to_wide_tracking)."""
    corner_xy = xy + np.array([PITCH_X / 2, PITCH_Y / 2])
    columns = [f"{agent}_{axis}" for agent in ["ball"] + PLAYERS for axis in "xy"]
    return pd.DataFrame(corner_xy.reshape(len(xy), -1), columns=columns)


def edges(poss: np.ndarray) -> pd.DataFrame:
    """poss (T,) as self-loops, which the Animator draws as a border on the possessor (visualize.possessor_to_edges)."""
    return pd.DataFrame(np.eye(N_AGENTS)[poss][:, 1:], columns=[f"{p}-{p}" for p in PLAYERS])


def render(xy: np.ndarray, poss: np.ndarray, out_path: Path, fps: float = FPS, text: str | None = None) -> dict:
    """Write the mp4 of a scene, with text under the pitch as visualize.py writes a guide, and return its size and
    the pixel centres of the players on its last frame (top-left origin, slot order 1-22)."""
    track = tracking(xy)
    if text is not None:
        track["guide"] = text
    text_cols = ["guide"] if text is not None else None

    animator = Animator({"main": track}, edge_weights=edges(poss.astype(int)), show_times=False, text_cols=text_cols)
    anim = animator.run(fps=fps)
    anim.save(str(out_path), writer=animation.FFMpegWriter(fps=fps))

    fig = anim._fig
    width, height = fig.canvas.get_width_height()
    centres = fig.axes[0].transData.transform(xy[-1, 1:] + np.array([PITCH_X / 2, PITCH_Y / 2]))
    plt.close("all")

    return {"width": width, "height": height, "players": np.c_[centres[:, 0], height - centres[:, 1]].round(1)}
