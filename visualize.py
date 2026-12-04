"""Animate test scenes: a generated completion of a trial over the truth, the truth alone, or completions alone.

Usage: python visualize.py --scenes 0 100 --trial 510                                 # the view min
       python visualize.py --scenes 0 100 --trial 510 --views min true best random
       python visualize.py --scenes 0 100 --trial 110 --guide teammate               # under a counterfactual guide
       python visualize.py --scenes 5 --trial 721 --target 0 20 18                   # under counterfactual actions
       python visualize.py --scenes 0 100 --dataset custom                           # the truth, without a trial

Output: animations/{dataset}/{scene}/, a folder per scene and a file per view of it: {scene}_{trial:03d}_{tag}.mp4
of a completion, {scene}_true.mp4 of the truth whatever the trial; the scene is its index in the test split.
  min     tag min: the completion of lowest SADE over the truth
  true    the truth alone
  best    tag {SADE in centimetres:04d}, 0328 for 3.28 m: the completion of lowest SADE alone
  random  the same tag: N_RANDOM of the other completions alone, drawn at random
The players carry their slot numbers (home 1-11, away 12-22) and the possessor of the drawn scene has a white
border. A completion is drawn over all its frames, the observed ones included; the truth behind it appears on the
generated frames only, smaller and faded, with its ball as a gold star.

A guided trial has its guide written under the pitch: the possessors of a WPG trial, the action of an action trial
(actor -> target, actor dribble, or none). Under a counterfactual guide, N_MODES completions are generated with the
same noise for every guide and the first that follows it (the first of all if none does) is drawn:
  --guide    WPG trials, over the truth, tag teammate or opponent: the ball goes to one other player
             (counterfactual_guide)
  --target   action trials, alone: the actor certain from the observation passes to the teammate in that slot, or
             dribbles if it is the actor's own (action_counterfactual), tag the target's team and slot as drawn
             (player_tag: home06, away22); 0 for no guide, tag the SADE as in best
"""

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import animation
from torch.utils.data import Subset

from datatools.action_guide import performed_targets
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
from models.diffusion import guidance_of

HOME_PLAYERS = [f"home_{i}" for i in range(1, TEAM_SIZE + 1)]
AWAY_PLAYERS = [f"away_{i}" for i in range(TEAM_SIZE + 1, N_AGENTS)]
PLAYERS = HOME_PLAYERS + AWAY_PLAYERS  # names of the player slots, numbered as in the paper
TRUE_KEY = "gold"  # the Animator draws a secondary track faded and colours its ball by the key
SPLIT = "test"
VIEWS = ("min", "true", "best", "random")
N_RANDOM = 2  # completions of the view random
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


def action_counterfactual(actions: torch.Tensor, scene: int, target: int) -> torch.Tensor:
    """Action guide [actor, target] (2,) of a scene in which its actor, the one certain from the observation, passes
    to the teammate in the slot target, or dribbles if target is the actor; none (0, 0) if target is 0: actions
    (n, 3) of the dataset."""
    if target == 0:
        return torch.zeros(2, dtype=torch.long)
    actor = int(actions[scene, 2])
    if actor == 0:
        raise ValueError(f"scene {scene}: no actor is certain from the observation")
    if not 1 <= target < N_AGENTS or (target <= TEAM_SIZE) != (actor <= TEAM_SIZE):
        raise ValueError(f"scene {scene}: slot {target} is not in the team of the actor {actor}")
    return torch.tensor([actor, target])


def followed_modes(pos: np.ndarray, poss: np.ndarray, guide: torch.Tensor, guidance: str, fps: float):
    """Whether each completion follows the guide of its scene, (K,) bool: pos (K, T, N, 2) in metres, poss (K, T).
    None for an empty action guide."""
    if guidance == "wpg":
        return (possessor_sequence(torch.from_numpy(poss).long()) == guide).all(-1).numpy()
    actor, target = guide.tolist()
    if actor == 0:
        return None
    return performed_targets(pos[None], poss[None], np.array([actor]), fps)[0] == target


def player_tag(slot: int) -> str:
    """File tag of a player slot: its team and the slot number drawn on the player, home06 for 6, away22 for 22."""
    return f"{'home' if slot <= TEAM_SIZE else 'away'}{slot:02d}"


def sade_tag(sade: float) -> str:
    """File tag of a completion by its SADE in centimetres: 0328 for 3.28 m."""
    return f"{round(sade * 100):04d}"


def completion_sade(pos: np.ndarray, true_pos: np.ndarray, obs_mask: torch.Tensor) -> torch.Tensor:
    """SADE of every completion of a scene, (K,): pos (K, T, N, 2) and true_pos (T, N, 2) in metres."""
    dists = torch.from_numpy(np.linalg.norm(pos - true_pos, axis=-1))[None]  # (1, K, T, N)
    return scene_errors(dists, obs_mask[None])[0][0]


def guide_text(guide: torch.Tensor, guidance: str) -> str:
    """Words for the guide of a scene under the pitch: the possessors (T,) of "wpg", [actor, target] of "action"."""
    if guidance == "wpg":
        return " → ".join(map(str, guide[guide > 0].tolist()))
    actor, target = guide.tolist()
    if actor == 0:
        return "no action"
    return f"{actor} dribble" if target == actor else f"{actor} → {target}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, nargs="+", required=True, help="Indices of the scenes in the test split.")
    parser.add_argument("--trial", type=int, default=None, help="Trial whose completions are drawn (None: truth only).")
    parser.add_argument("--dataset", type=str, default="benchmark", choices=list(DATA_DIRS), help="Without a trial.")
    parser.add_argument("--views", type=str, nargs="+", default=["min"], choices=VIEWS, help="See the docstring.")
    parser.add_argument("--guide", type=str, default=None, choices=COUNTERFACTUALS, help="Of a WPG trial.")
    parser.add_argument("--target", type=int, nargs="+", default=None, help="Slots of an action trial, 0: none.")
    parser.add_argument("--seed", type=int, default=42, help="Of the view random and the counterfactual completions.")
    args = parser.parse_args()
    if args.guide is not None and args.target is not None:
        parser.error("--guide and --target are exclusive")
    counterfactual = args.guide is not None or args.target is not None
    if counterfactual and args.trial is None:
        parser.error("a counterfactual needs --trial")

    guidance = None
    if args.trial is None:
        name, samples = args.dataset, None
        dataset = SceneDataset(name, SPLIT)
    else:
        save_path, train_args = load_args(args.trial)
        name, guidance = train_args["dataset"], guidance_of(train_args)
        dataset = load_dataset(train_args, SPLIT)
        samples = None if counterfactual else np.load(samples_path(save_path, SPLIT))  # pos (n, K, T, N, 2), poss
    if args.guide is not None and guidance != "wpg":
        raise ValueError("--guide needs a trial trained with --wpg")
    if args.target is not None and guidance != "action":
        raise ValueError("--target needs a trial trained with --action")
    if counterfactual:
        model, _, device = load_model(args.trial)
        dataset.guide = dataset.guide.clone()  # the scenes drawn get their counterfactual guides

    if shutil.which("ffmpeg") is None:  # no system ffmpeg: use the binary shipped with imageio-ffmpeg
        import imageio_ffmpeg

        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

    for scene in args.scenes:
        true_pos, true_poss = (dataset.pos[scene] * POS_SCALE).numpy(), dataset.poss[scene].numpy()
        clips = []  # (tag, positions, possessors, whether the truth is drawn behind, guide text)

        if counterfactual:
            if args.guide is not None:
                guides = [(args.guide, counterfactual_guide(dataset.pos[scene], dataset.poss[scene], args.guide))]
            else:
                guides = [(t and player_tag(t), action_counterfactual(dataset.actions, scene, t)) for t in args.target]
            for tag, guide in guides:
                dataset.guide[scene] = guide
                torch.manual_seed(args.seed)  # the same noise under every guide
                scene_pos, scene_poss = generate_split(model, Subset(dataset, [scene]), N_MODES, 1, device, False)
                scene_pos, scene_poss = scene_pos[0], scene_poss[0]
                followed = followed_modes(scene_pos, scene_poss, guide, guidance, dataset.fps)  # None for no guide
                mode = 0 if followed is None else int(followed.argmax())  # the first that follows, else the first
                sade = completion_sade(scene_pos, true_pos, dataset.obs_mask)
                tag = tag or sade_tag(float(sade[mode]))
                text = guide_text(guide, guidance)
                line = f"[{scene}] {tag}: mode {mode}, sade {sade[mode]:.4f}, guide {text}"
                if followed is not None:
                    line += f", followed {bool(followed[mode])} ({int(followed.sum())}/{len(followed)})"
                print(line)
                wpg = args.guide is not None  # drawn over the truth, its kind under the pitch
                clips.append((tag, scene_pos[mode], scene_poss[mode], wpg, text + (f" ({tag})" if wpg else "")))
        elif samples is None:
            clips.append(("true", true_pos, true_poss, False, None))
        else:
            scene_pos, scene_poss = samples["pos"][scene], samples["poss"][scene]  # (K, T, N, 2), (K, T)
            sade = completion_sade(scene_pos, true_pos, dataset.obs_mask)  # (K,)
            text, followed = None, None
            if guidance:
                text = guide_text(dataset.guide[scene], guidance)
                followed = followed_modes(scene_pos, scene_poss, dataset.guide[scene], guidance, dataset.fps)

            best = int(sade.argmin())
            sade_tags = [sade_tag(float(s)) for s in sade]
            drawn = []  # (tag, completion, whether the truth is drawn behind)
            for view in args.views:
                if view == "min":
                    drawn.append(("min", best, True))
                elif view == "true":
                    clips.append(("true", true_pos, true_poss, False, text))
                elif view == "best":
                    drawn.append((sade_tags[best], best, False))
                else:  # others in a random order, passing over a SADE that already names a file of the scene
                    taken = {sade_tags[best]}
                    for mode in np.random.default_rng([args.seed, scene]).permutation(len(sade)):
                        if sade_tags[mode] not in taken and len(taken) <= N_RANDOM:
                            taken.add(sade_tags[mode])
                            drawn.append((sade_tags[mode], int(mode), False))
            for tag, mode, with_truth in drawn:
                line = f"[{scene}] {tag}: mode {mode}, sade {sade[mode]:.4f}"
                if guidance:
                    line += f", guide {text}"
                if followed is not None:
                    line += f", followed {bool(followed[mode])} ({int(followed.sum())}/{len(followed)})"
                print(line)
                clips.append((tag, scene_pos[mode], scene_poss[mode], with_truth, text))

        for tag, pos, poss, with_truth, text in clips:
            track_dict = {}
            if with_truth:  # first, so that the completion is drawn over it; the completion has the observed frames
                faded = np.where(dataset.obs_mask.numpy()[:, None, None], np.nan, true_pos)
                track_dict[TRUE_KEY] = scene_to_tracking(faded)
            track_dict["main"] = scene_to_tracking(pos)
            if text is not None:
                track_dict["main"]["guide"] = text
            text_cols = ["guide"] if text is not None else None
            edges = possessor_to_edges(poss)
            animator = Animator(track_dict, edge_weights=edges, show_times=False, text_cols=text_cols)
            stem = f"{scene}_true" if tag == "true" else f"{scene}_{args.trial:03d}_{tag}"
            out_path = Path(ANIM_DIR) / name / str(scene) / f"{stem}.mp4"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            animator.run(fps=FPS[name]).save(out_path, writer=animation.FFMpegWriter(fps=FPS[name]))
            plt.close("all")
            print(out_path)


if __name__ == "__main__":
    main()
