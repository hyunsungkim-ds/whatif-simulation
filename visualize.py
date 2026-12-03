"""Animate scenes of a split: the ground truth alone, or a generated completion of a trial with the truth behind it.

Usage: python visualize.py --scenes 0 100 [--dataset benchmark] [--split test]    # ground truth
       python visualize.py --scenes 0 100 --trial 0 [--mode 3]                   # a completion

Output: animations/{dataset}_{split}_{scene:04d}.mp4, or animations/{trial:03d}_{split}_{scene:04d}_{mode:02d}.mp4.
The players carry their slot numbers (home 1-11, away 12-22) and the possessor of the drawn scene has a white
border. A completion (the mode of lowest SADE unless one is named) is drawn over all its frames, the observed
ones included; the truth appears on the generated frames only, smaller and faded, with its ball as a gold star.
"""

import argparse
import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import animation

from datatools.animator import Animator
from datatools.config import (
    ANIM_DIR,
    DATA_DIRS,
    FPS,
    N_AGENTS,
    PITCH_X,
    PITCH_Y,
    POS_SCALE,
    TEAM_SIZE,
)
from datatools.dataset import SceneDataset
from datatools.metrics import scene_errors
from inference import load_args, load_dataset, samples_path

HOME_PLAYERS = [f"home_{i}" for i in range(1, TEAM_SIZE + 1)]
AWAY_PLAYERS = [f"away_{i}" for i in range(TEAM_SIZE + 1, N_AGENTS)]
PLAYERS = HOME_PLAYERS + AWAY_PLAYERS  # names of the player slots, numbered as in the paper
TRUE_KEY = "gold"  # the Animator draws a secondary track faded and colours its ball by the key


def scene_to_tracking(pos: np.ndarray) -> pd.DataFrame:
    """Scene positions (T, N, 2) in metres from the pitch centre as the Animator's wide tracking frame."""
    xy = pos + np.array([PITCH_X / 2, PITCH_Y / 2])
    columns = [f"{agent}_{axis}" for agent in ["ball"] + PLAYERS for axis in "xy"]
    return pd.DataFrame(xy.reshape(len(xy), -1), columns=columns)


def possessor_to_edges(poss: np.ndarray) -> pd.DataFrame:
    """Possessors (T,) as the Animator's edge weights: a self-loop on a player draws a border around it."""
    return pd.DataFrame(np.eye(N_AGENTS)[poss][:, 1:], columns=[f"{p}-{p}" for p in PLAYERS])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, nargs="+", required=True, help="Indices of the scenes in the split.")
    parser.add_argument("--dataset", type=str, default="benchmark", choices=list(DATA_DIRS))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--trial", type=int, default=None, help="Trial whose completion is drawn (None: truth only).")
    parser.add_argument("--mode", type=int, default=None, help="Completion to draw (None: the one of lowest SADE).")
    args = parser.parse_args()

    if args.trial is None:
        name, samples = args.dataset, None
        dataset = SceneDataset(name, args.split)
    else:
        save_path, train_args = load_args(args.trial)
        name = train_args["dataset"]
        dataset = load_dataset(train_args, args.split)
        samples = np.load(samples_path(save_path, args.split))  # pos (n, K, T, N, 2), poss (n, K, T)

    if shutil.which("ffmpeg") is None:  # no system ffmpeg: use the binary shipped with imageio-ffmpeg
        import imageio_ffmpeg

        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(ANIM_DIR, exist_ok=True)

    for scene in args.scenes:
        pos, poss = (dataset.pos[scene] * POS_SCALE).numpy(), dataset.poss[scene].numpy()
        track_dict = {}
        out_name = f"{name}_{args.split}_{scene:04d}.mp4"

        if samples is not None:
            true_pos = pos
            dists = torch.from_numpy(np.linalg.norm(samples["pos"][scene] - true_pos, axis=-1))[None]  # (1, K, T, N)
            sade = scene_errors(dists, dataset.obs_mask[None])[0][0]  # (K,)
            mode = int(sade.argmin()) if args.mode is None else args.mode
            print(f"[{scene}] mode: {mode}, sade: {sade[mode]:.4f}")

            pos, poss = samples["pos"][scene, mode], samples["poss"][scene, mode]
            true_pos = np.where(dataset.obs_mask.numpy()[:, None, None], np.nan, true_pos)  # the completion has these
            track_dict[TRUE_KEY] = scene_to_tracking(true_pos)  # first, so that the completion is drawn over it
            out_name = f"{args.trial:03d}_{args.split}_{scene:04d}_{mode:02d}.mp4"

        track_dict["main"] = scene_to_tracking(pos)
        animator = Animator(track_dict, edge_weights=possessor_to_edges(poss), show_times=False)
        out_path = Path(ANIM_DIR) / out_name
        animator.run(fps=FPS[name]).save(out_path, writer=animation.FFMpegWriter(fps=FPS[name]))
        print(out_path)


if __name__ == "__main__":
    main()
