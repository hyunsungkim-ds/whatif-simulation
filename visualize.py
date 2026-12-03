"""Animate scenes of a split: the ground truth alone, or a generated completion of a trial with the truth behind it.

Usage: python visualize.py --scenes 0 100 [--dataset benchmark] [--split test]    # ground truth
       python visualize.py --scenes 0 100 --trial 0 [--mode 3]                   # a completion
       python visualize.py --scenes 0 100 --trial 110 --guide teammate           # under a counterfactual guide

Output: animations/{dataset}_{split}_{scene:04d}.mp4, or animations/{trial:03d}_{split}_{scene:04d}_{mode:02d}.mp4
({scene:04d}_{guide}_{mode:02d}.mp4 under a counterfactual guide).
The players carry their slot numbers (home 1-11, away 12-22) and the possessor of the drawn scene has a white
border. A completion (the mode of lowest SADE unless one is named) is drawn over all its frames, the observed
ones included; the truth appears on the generated frames only, smaller and faded, with its ball as a gold star.

A guided trial has its guide written under the pitch. With --guide, N_MODES completions are generated under a
counterfactual one (counterfactual_guide) and the first whose possessors follow it is drawn (the first of all
if none does).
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
from torch.utils.data import Subset

from datatools.animator import Animator
from datatools.config import (
    ANIM_DIR,
    DATA_DIRS,
    FPS,
    N_AGENTS,
    OBS_LEN,
    PITCH_X,
    PITCH_Y,
    POS_SCALE,
    TEAM_SIZE,
)
from datatools.dataset import SceneDataset, possessor_sequence
from datatools.metrics import scene_errors
from inference import generate_split, load_args, load_dataset, load_model, samples_path

HOME_PLAYERS = [f"home_{i}" for i in range(1, TEAM_SIZE + 1)]
AWAY_PLAYERS = [f"away_{i}" for i in range(TEAM_SIZE + 1, N_AGENTS)]
PLAYERS = HOME_PLAYERS + AWAY_PLAYERS  # names of the player slots, numbered as in the paper
TRUE_KEY = "gold"  # the Animator draws a secondary track faded and colours its ball by the key
COUNTERFACTUALS = ("teammate", "opponent")
N_MODES = 20  # completions generated under a counterfactual guide


def scene_to_tracking(pos: np.ndarray) -> pd.DataFrame:
    """Scene positions (T, N, 2) in metres from the pitch centre as the Animator's wide tracking frame."""
    xy = pos + np.array([PITCH_X / 2, PITCH_Y / 2])
    columns = [f"{agent}_{axis}" for agent in ["ball"] + PLAYERS for axis in "xy"]
    return pd.DataFrame(xy.reshape(len(xy), -1), columns=columns)


def possessor_to_edges(poss: np.ndarray) -> pd.DataFrame:
    """Possessors (T,) as the Animator's edge weights: a self-loop on a player draws a border around it."""
    return pd.DataFrame(np.eye(N_AGENTS)[poss][:, 1:], columns=[f"{p}-{p}" for p in PLAYERS])


def counterfactual_guide(pos: torch.Tensor, poss: torch.Tensor, kind: str) -> torch.Tensor:
    """Guide (T,) of a scene in which the ball goes to one other player after the observed frames and to nobody
    else: pos (T, N, 2), poss (T,).

    That player is the teammate or the opponent of the last observed possessor (of the first true possessor if
    nobody had the ball yet) closest to the ball at the last observed frame, the true next possessor aside.
    """
    seen = possessor_sequence(poss[None, :OBS_LEN])[0]
    seen = seen[seen > 0]
    true = possessor_sequence(poss[None])[0]
    true = true[true > 0]  # starts with the seen ones
    if len(true) == 0:
        raise ValueError("no counterfactual for a scene without a possessor")
    last = seen[-1] if len(seen) else true[0]
    excluded = {int(last)} | ({int(true[len(seen)])} if len(true) > len(seen) else set())

    players = torch.arange(1, N_AGENTS)
    same_team = (players <= TEAM_SIZE) == (last <= TEAM_SIZE)
    candidates = [int(p) for p in players[same_team == (kind == "teammate")] if int(p) not in excluded]
    dists = torch.linalg.norm(pos[OBS_LEN - 1, candidates] - pos[OBS_LEN - 1, 0], dim=-1)

    guide = torch.zeros_like(poss)
    guide[: len(seen)] = seen
    guide[len(seen)] = candidates[int(dists.argmin())]
    return guide


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, nargs="+", required=True, help="Indices of the scenes in the split.")
    parser.add_argument("--dataset", type=str, default="benchmark", choices=list(DATA_DIRS))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--trial", type=int, default=None, help="Trial whose completion is drawn (None: truth only).")
    parser.add_argument("--mode", type=int, default=None, help="Completion to draw (None: see the module docstring).")
    parser.add_argument("--guide", type=str, default=None, choices=COUNTERFACTUALS, help="Counterfactual guide.")
    parser.add_argument("--seed", type=int, default=42, help="Of the completions under a counterfactual guide.")
    args = parser.parse_args()

    guided = False
    if args.trial is None:
        name, samples = args.dataset, None
        dataset = SceneDataset(name, args.split)
    else:
        save_path, train_args = load_args(args.trial)
        name, guided = train_args["dataset"], train_args["wpg"]
        dataset = load_dataset(train_args, args.split)
        samples = np.load(samples_path(save_path, args.split))  # pos (n, K, T, N, 2), poss (n, K, T)
    if args.guide is not None:
        if not guided:
            raise ValueError("--guide needs a trial trained with --wpg")
        torch.manual_seed(args.seed)
        model, _, device = load_model(args.trial)
        dataset.guide = dataset.guide.clone()  # the scenes drawn get their counterfactual guides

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
            if args.guide is None:
                scene_pos, scene_poss = samples["pos"][scene], samples["poss"][scene]  # (K, T, N, 2), (K, T)
            else:
                dataset.guide[scene] = counterfactual_guide(dataset.pos[scene], dataset.poss[scene], args.guide)
                scene_pos, scene_poss = generate_split(model, Subset(dataset, [scene]), N_MODES, 1, device, False)
                scene_pos, scene_poss = scene_pos[0], scene_poss[0]

            dists = torch.from_numpy(np.linalg.norm(scene_pos - true_pos, axis=-1))[None]  # (1, K, T, N)
            sade = scene_errors(dists, dataset.obs_mask[None])[0][0]  # (K,)
            followed = (possessor_sequence(torch.from_numpy(scene_poss).long()) == dataset.guide[scene]).all(-1)  # (K,)
            if args.mode is not None:
                mode = args.mode
            elif args.guide is None:
                mode = int(sade.argmin())
            else:
                mode = int(followed.int().argmax())  # the first that follows the guide, else the first
            line = f"[{scene}] mode: {mode}, sade: {sade[mode]:.4f}"
            if guided:
                players = dataset.guide[scene][dataset.guide[scene] > 0].tolist()
                line += f", guide: {players}, followed: {bool(followed[mode])} ({int(followed.sum())}/{len(followed)})"
            print(line)

            pos, poss = scene_pos[mode], scene_poss[mode]
            true_pos = np.where(dataset.obs_mask.numpy()[:, None, None], np.nan, true_pos)  # the completion has these
            track_dict[TRUE_KEY] = scene_to_tracking(true_pos)  # first, so that the completion is drawn over it
            kind = "" if args.guide is None else f"{args.guide}_"
            out_name = f"{args.trial:03d}_{args.split}_{scene:04d}_{kind}{mode:02d}.mp4"

        track_dict["main"] = scene_to_tracking(pos)
        if guided:
            track_dict["main"]["guide"] = " → ".join(map(str, players)) + (f" ({args.guide})" if args.guide else "")
        text_cols = ["guide"] if guided else None
        animator = Animator(track_dict, edge_weights=possessor_to_edges(poss), show_times=False, text_cols=text_cols)
        out_path = Path(ANIM_DIR) / out_name
        animator.run(fps=FPS[name]).save(out_path, writer=animation.FFMpegWriter(fps=FPS[name]))
        print(out_path)


if __name__ == "__main__":
    main()
