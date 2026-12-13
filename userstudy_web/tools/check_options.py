"""Quality check of the clips q3 shows: for every option of the q3 scenes, draw one clip as sim/service.py does
(K completions, of the valid ones the one whose ball is moved the least) and measure what would make it look wrong,
against thresholds taken from real scenes.

Measures of a clip (its generated frames, at 5 fps):
  player_speed  fastest player (m/s), from the displacement between frames
  ball_speed    fastest ball (m/s)
  edge_player   fastest player across the cut from the observed to the generated frames (m/s)
  edge_ball     ball speed across that cut (m/s)
  ball_alone    longest time (s) the ball is more than ALONE_M from every player
  ball_stuck    longest time (s) the ball is nearly still (< STILL_MS) with no player within STUCK_M
  poss_gap      largest distance (m) between the ball and the player marked as its possessor
The threshold of a measure comes from the real scenes of --splits (train, valid and test: the same window of every
scene). Their values sorted from the largest, the threshold is the largest plausible one: the value just below the
lowest drop by a factor of --ratio or more among the largest --tail share (above it the values are tracking errors,
e.g. players at 90 m/s), or the largest value if no such drop (the values run on smoothly). edge_* use the thresholds
of player_speed and ball_speed. A flag is not a verdict: flagged clips are the ones to watch.

Usage (from userstudy_web/): CUDA_VISIBLE_DEVICES=1 python tools/check_options.py [--modes 50] [--no_video]
    [--splits train valid test]   needs {split}.npy and {split}_poss.npy of each in the repo's data/custom/sportec/
    [--ratio 1.5] [--tail 0.05]   how the thresholds are found
    [--rethreshold]               only the thresholds and the flags again, from real_scenes.csv and options.csv

Output in userstudy_web/result/q3_quality/:
  thresholds.csv     per measure: the threshold, how it was found (drop, max, shared), the median and max of the real
  real_scenes.csv    the measures of every real scene (split, scene)
  options.csv        a row per option: n_followed, the measures of the clip shown, which ones pass the threshold
  videos/            the clip shown for every option, e.g. 124_18to14.mp4, 124_18dribble.mp4
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from service import Model, guide_text  # noqa: E402
from whatif_path import whatif_dir  # noqa: E402

ALONE_M = 3.0  # the ball counts as alone this far from every player
STUCK_M = 5.0  # a still ball counts as stuck with no player this close
STILL_MS = 1.0  # a ball slower than this counts as still
MEASURES = ["player_speed", "ball_speed", "edge_player", "edge_ball", "ball_alone", "ball_stuck", "poss_gap"]
THRESHOLD_OF = {"edge_player": "player_speed", "edge_ball": "ball_speed"}


def longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def plausible_max(values: np.ndarray, ratio: float, tail: float) -> tuple[float, str]:
    """Largest plausible value: below the lowest drop by ratio or more among the largest tail share, else the max."""
    top = np.sort(values)[::-1][: max(2, int(np.ceil(tail * len(values))))]
    drops = [i for i in range(len(top) - 1) if top[i + 1] > 0 and top[i] / top[i + 1] >= ratio]
    return (float(top[drops[-1] + 1]), "drop") if drops else (float(top[0]), "max")


def flag(options: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    flags = [[m for m in MEASURES if row[m] > thresholds[m]] for _, row in options.iterrows()]
    return options.assign(flags=[" ".join(f) for f in flags], n_flags=[len(f) for f in flags])


def find_thresholds(real: pd.DataFrame, ratio: float, tail: float, out: Path) -> dict:
    """Thresholds of every measure from the real scenes, also written to out/thresholds.csv."""
    rows, thresholds = [], {}
    for m in MEASURES:
        src = THRESHOLD_OF.get(m, m)
        value, how = plausible_max(real[src].to_numpy(), ratio, tail)
        thresholds[m] = value
        rows.append({"measure": m, "threshold": value, "how": how if src == m else f"shared ({src})",
                     "real_median": real[src].median(), "real_max": real[src].max()})
    pd.DataFrame(rows).round(3).to_csv(out / "thresholds.csv", index=False)
    return thresholds


def report(options: pd.DataFrame, out: Path) -> None:
    print(pd.read_csv(out / "thresholds.csv").to_string(index=False))
    flagged = options[options["n_flags"] > 0]
    print(f"\nflagged options: {len(flagged)} of {len(options)}")
    for _, row in flagged.iterrows():
        print(f"  {row['video']:28s} {row['flags']}")
    print(out)


def measure(pos: np.ndarray, poss: np.ndarray, n_obs: int, fps: float) -> dict:
    """The measures of a scene: pos (T, 23, 2) in metres (slot 0 the ball), poss (T,) with 0 for nobody."""
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * fps  # (T - 1, 23): step t is frame t -> t + 1
    edge, gen_speed = speed[n_obs - 1], speed[n_obs:]  # the cut, then the steps between generated frames
    future, future_poss = pos[n_obs:], poss[n_obs:].astype(int)
    nearest = np.linalg.norm(future[:, 1:] - future[:, :1], axis=-1).min(axis=1)  # (T_gen,)
    ball_speed_at = speed[n_obs - 1 :, 0]  # speed into each generated frame
    held = np.flatnonzero(future_poss > 0)
    gap = np.linalg.norm(future[held, 0] - future[held, future_poss[held]], axis=-1)
    return {
        "player_speed": float(gen_speed[:, 1:].max()),
        "ball_speed": float(gen_speed[:, 0].max()),
        "edge_player": float(edge[1:].max()),
        "edge_ball": float(edge[0]),
        "ball_alone": longest_run(nearest > ALONE_M) / fps,
        "ball_stuck": longest_run((ball_speed_at < STILL_MS) & (nearest > STUCK_M)) / fps,
        "poss_gap": float(gap.max()) if len(gap) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, default=720)
    parser.add_argument("--modes", type=int, default=50, help="K, as the service's --modes.")
    parser.add_argument("--ratio", type=float, default=1.5, help="A drop by this factor ends the implausible values.")
    parser.add_argument("--tail", type=float, default=0.05, help="Share of the largest real values searched for a drop.")
    parser.add_argument("--rethreshold", action="store_true", help="Reuse real_scenes.csv and options.csv of --out.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"], help="Real scenes of the thresholds.")
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--study", type=Path, default=ROOT / "static" / "data" / "study.json")
    parser.add_argument("--out", type=Path, default=ROOT / "result" / "q3_quality")
    args = parser.parse_args()
    study, out = args.study.resolve(), args.out.resolve()
    if args.rethreshold:
        thresholds = find_thresholds(pd.read_csv(out / "real_scenes.csv"), args.ratio, args.tail, out)
        options = flag(pd.read_csv(out / "options.csv"), thresholds)
        options.round(3).to_csv(out / "options.csv", index=False)
        report(options, out)
        return
    (out / "videos").mkdir(parents=True, exist_ok=True)

    data_dir = whatif_dir() / "data" / "custom" / "sportec"
    missing = [f.name for s in args.splits for f in (data_dir / f"{s}.npy", data_dir / f"{s}_poss.npy") if not f.exists()]
    if missing:
        sys.exit(f"Missing in {data_dir}: {', '.join(missing)}")
    model = Model(args.trial, args.modes)  # changes the working directory to the repo
    from render import render

    dataset, fps = model.dataset, model.dataset.fps
    n_obs = int(dataset.obs_mask.sum())
    actions = pd.read_csv("data/custom/sportec/test_action.csv")

    # Real scenes: the thresholds. Read from the files: the training dataset adds rotated copies of train.
    real = []
    for split in args.splits:
        scenes, poss = np.load(data_dir / f"{split}.npy"), np.load(data_dir / f"{split}_poss.npy")
        real += [{"split": split, "scene": i, **measure(scenes[i, ..., :2], poss[i], n_obs, fps)}
                 for i in range(len(scenes))]
    real = pd.DataFrame(real)
    real.round(3).to_csv(out / "real_scenes.csv", index=False)
    thresholds = find_thresholds(real, args.ratio, args.tail, out)

    # Every option of the q3 scenes: the clip the service would show.
    rows = []
    for scene in json.loads(study.read_text(encoding="utf-8"))["q3"]:
        index, actor = int(scene["meta"]["scene"]), int(scene["actor"])
        true_target = int(actions.loc[index, "target"])
        for option in scene["options"]:
            target = int(option["slot"])
            kind = "real" if target == true_target else ("dribble" if target == actor else "other")
            seed = 1_000 * index + target
            pos, poss, pick, _ = model.sample(index, actor, target, seed)  # as drawn: the ball rebuilt
            values = measure(pos, poss, n_obs, fps)
            name = f"{index}_{actor}dribble" if target == actor else f"{index}_{actor}to{target}"
            if not args.no_video:
                render(pos, poss, out / "videos" / f"{name}.mp4", fps=fps, text=guide_text(actor, target))
            rows.append({"scene": index, "actor": actor, "target": target, "kind": kind, "seed": seed,
                         "n_followed": pick["n_followed"], "n_modes": pick["n_modes"], "followed": pick["followed"],
                         "mode": pick["mode"], **values, "video": f"videos/{name}.mp4"})
            print(f"[{index}] {name:16s} followed {pick['n_followed']:3d}/{pick['n_modes']}", flush=True)
    options = flag(pd.DataFrame(rows), thresholds)
    options.round(3).to_csv(out / "options.csv", index=False)
    print()
    report(options, out)


if __name__ == "__main__":
    main()
