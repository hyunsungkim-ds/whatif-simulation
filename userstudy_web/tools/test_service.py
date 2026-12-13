"""Run with python3 tools/test_service.py: the measures sim/service.py picks a completion by, on drawn scenes."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from service import held_gap, lone_turn  # noqa: E402

FPS, N_OBS, N_FRAMES = 5.0, 10, 40


def straight_ball(speed: float = 10.0) -> np.ndarray:
    """A completion (T, 23, 2): the ball along x at speed (m/s), every player 30 m to its side."""
    xy = np.zeros((N_FRAMES, 23, 2))
    xy[:, :, 0] = (np.arange(N_FRAMES) * speed / FPS)[:, None]
    xy[:, 1:, 1] = 30.0
    return xy


def turned(xy: np.ndarray, frame: int, degrees: float) -> np.ndarray:
    """The same completion with its ball turning by degrees at a frame."""
    xy, angle = xy.copy(), np.radians(degrees)
    step = np.diff(xy[:, 0], axis=0)
    step[frame:] = step[frame:] @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    xy[1:, 0] = xy[0, 0] + np.cumsum(step, axis=0)
    return xy


def check_held_gap():
    near, far, observed = straight_ball(), straight_ball(), straight_ball()
    poss = np.zeros((3, N_FRAMES), dtype=np.int8)
    poss[:2, 12:16] = 5
    near[12:16, 5] = near[12:16, 0] + [0.0, 3.0]
    far[12:16, 5] = far[12:16, 0] + [0.0, 3.0]
    far[14, 5] = far[14, 0] + [0.0, 6.0]
    poss[2, 3] = 5  # 30 m from the ball, but in the observed frames
    assert np.allclose(held_gap(np.stack([near, far, observed]), poss, N_OBS), [3.0, 6.0, 0.0])


def check_lone_turn():
    base = straight_ball()
    lone = turned(base, 20, 30)
    watched = lone.copy()
    watched[20, 7] = watched[20, 0] + [0.0, 1.0]  # a player at the turn
    seam, observed = turned(base, N_OBS - 1, 30), turned(base, 5, 30)
    slow = turned(straight_ball(speed=1.0), 20, 30)
    found = lone_turn(np.stack([base, lone, watched, seam, observed, slow]), FPS, N_OBS)
    assert np.allclose(found, [0.0, 30.0, 0.0, 30.0, 0.0, 0.0]), found


if __name__ == "__main__":
    check_held_gap()
    check_lone_turn()
    print("ok")
