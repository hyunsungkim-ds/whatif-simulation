"""Action labels of the scenes built by datatools.preprocess: who has the ball when the observation ends (actor) and
what it does next (target).

- actor: the possessor at the last observed frame, else the next one within the scene
- target: the teammate it passes to (the intended one if the pass fails), or itself (dribble) if it keeps the ball
  over DECISION_SECONDS, runs DRIBBLE_METRES with it or loses it; none (0, 0) for shots and unclear touches
- certain_actor: the actor as known from the observation alone; its scenes are the ones guided and scored

Usage: python -m datatools.action_guide --dataset custom  (datatools.preprocess also writes them)

Output: {split}_action.csv in DATA_DIRS[dataset], a row per scene: actor, target (slots, 0 = none), label, release,
anchor_delay, hold, max_disp (from the 25 fps labels and events) and certain_actor.
"""

import argparse
import os
import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from datatools.config import (
    DATA_DIRS,
    EVENT_DIR,
    FPS,
    N_AGENTS,
    OBS_LEN,
    POSS_THRESHOLD,
    RAW_FPS,
    TEAM_SIZE,
    TRACKING_DIR,
    WINDOW_SECONDS,
)

DECISION_SECONDS = 2.0  # the action is read within this long after the actor gets the ball
DRIBBLE_METRES = 5.0  # a run with the ball this long is a dribble
MAX_INTENT_ANGLE = 45.0  # degrees between a failed pass and the line to its intended teammate

# Tuned on the train and valid scenes of custom
HOLD_RADIUS = 2.0  # metres: the observed possessor still holds a ball this near
ARRIVAL_SECONDS = 1.0  # a ball in flight must be reached this soon
REACH_ACCEL = 7.0  # m/s^2 a player can turn away from its course with (Spearman et al. 2017, Eq. 2)
ARRIVAL_MARGIN = 0.6  # seconds the first player to reach the ball must beat the second by
TAKEN_METRES = 5.0  # an opponent who wins the ball this near the actor took it off the actor

PASS_TYPES = {
    "pass", "cross", "clearance", "throw_in", "goalkick",
    "freekick_short", "freekick_crossed", "corner_short", "corner_crossed",
}  # fmt: skip
SHOT_TYPES = {"shot", "shot_freekick", "shot_penalty"}
LOSS_TYPES = {"dispossessed", "bad_touch"}
GUIDED_LABELS = ("pass", "failed_pass", "dribble", "lost")
SPLITS = ("train", "valid", "test")
PLAYER = re.compile(r"(home|away)_\d+")


def is_player(label: object) -> bool:
    """Whether a possession label is a player (not None, out_* or goal_*)."""
    return isinstance(label, str) and PLAYER.fullmatch(label) is not None


def line_angles(start: np.ndarray, end: np.ndarray, points: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Angles (M,) at start (2,) between the line to end (2,) and the lines to points (M, 2), in radians."""
    to_end, to_points = end - start, points - start
    cos = (to_points @ to_end) / ((np.linalg.norm(to_end) + eps) * (np.linalg.norm(to_points, axis=1) + eps))
    return np.arccos(np.clip(cos, -1, 1))


def intended_receiver(
    start: np.ndarray, end: np.ndarray, teammates: np.ndarray, max_angle: float = MAX_INTENT_ANGLE
) -> int:
    """Index of the teammate (M, 2) a failed pass from start to end was meant for, -1 if none is within max_angle.

    DEFCON's distance-angle score (defcon-private@a48a17c, utils.label_intended_receivers).
    """
    pass_dist = np.linalg.norm(end - start)
    nearer = np.linalg.norm(teammates - start, axis=1) - pass_dist  # negative for a teammate nearer to the start
    weights = np.where(nearer >= 0, 1.0, np.where(nearer < -10, 0.5, nearer / 20 + 1))
    dists = np.clip(np.linalg.norm(teammates - end, axis=1), 1, None)
    angles = np.clip(line_angles(start, end, teammates), 0.01, None)
    within = angles < np.deg2rad(max_angle)
    if not within.any():
        return -1
    scores = weights * (dists.min() / dists) * (angles.min() / angles)
    return int(np.argmax(np.where(within, scores, 0)))


def scene_action(
    labels: np.ndarray,
    xy: Dict[str, np.ndarray],
    events: Dict[Tuple[int, str], str],
    t_obs: int,
    t_end: int,
    t_last: int,
) -> dict:
    """Action of one scene from the possession labels (n,), positions {id: (n, 2)} and events {(frame, id): type}
    of a match at 25 fps. t_obs, t_end: last observed and last frame of the scene; t_last: last of its episode.

    Returns actor and target (ids, None = no guide), label, release, anchor_delay, hold and max_disp.
    """
    action = dict(actor=None, target=None, label="no_actor", release="", anchor_delay=np.nan, hold=np.nan)
    action["max_disp"] = np.nan
    anchor = t_obs
    while anchor <= t_end and not isinstance(labels[anchor], str):
        anchor += 1
    if anchor > t_end or not is_player(labels[anchor]):
        return action
    actor = labels[anchor]

    release = anchor  # the last frame of the actor's possession
    while release < t_last and labels[release + 1] == actor:
        release += 1
    receive = release + 1  # the next frame with a possessor
    while receive <= t_last and not isinstance(labels[receive], str):
        receive += 1
    receiver = labels[receive] if receive <= t_last else None
    if receiver is None:
        nxt = None
    elif is_player(receiver):
        nxt = "mate" if receiver[:4] == actor[:4] else "opp"
    else:
        nxt = "out"

    window = int(DECISION_SECONDS * RAW_FPS)
    track = xy[actor][anchor : min(release, anchor + window) + 1]
    max_disp = float(np.linalg.norm(track - track[0], axis=1).max())
    event = next((events[(release + d, actor)] for d in (0, -1, 1, -2, 2) if (release + d, actor) in events), None)
    action |= dict(
        actor=actor,
        release=event or (f"?->{nxt}" if nxt else "end"),
        anchor_delay=(anchor - t_obs) / RAW_FPS,
        hold=(release - anchor) / RAW_FPS,
        max_disp=max_disp,
    )

    if release - anchor > window or max_disp >= DRIBBLE_METRES:
        return action | dict(label="dribble", target=actor)
    if event in SHOT_TYPES:
        return action | dict(label="shot", actor=None)
    if event in LOSS_TYPES or (event is None and nxt == "opp"):
        return action | dict(label="lost", target=actor)
    if not (event in PASS_TYPES or (event is None and nxt == "mate")) or nxt is None:
        return action | dict(label="unclear", actor=None)
    if nxt == "mate":
        return action | dict(label="pass", target=receiver)

    end = xy[receiver][receive] if nxt == "opp" else xy["ball"][receive]
    # teammates on the pitch at that moment (players off it are NaN)
    mates = [p for p in xy if is_player(p) and p[:4] == actor[:4] and p != actor and np.isfinite(xy[p][receive]).all()]
    k = intended_receiver(xy[actor][release], end, np.stack([xy[p][receive] for p in mates]))
    if k < 0:
        return action | dict(label="unclear", actor=None)
    return action | dict(label="failed_pass", target=mates[k])


def label_match(match_id: str, scenes: pd.DataFrame, sample_freq: int, window: int) -> pd.DataFrame:
    """scene_action of the scenes of one match (rows of {split}_meta.csv), as slots."""
    tracking = pd.read_parquet(f"{TRACKING_DIR}/{match_id}.parquet")
    players = [c[:-2] for c in tracking.columns if c.endswith("_x") and is_player(c[:-2])]
    labels = tracking["player_id"].to_numpy(dtype=object)
    xy = {p: tracking[[f"{p}_x", f"{p}_y"]].to_numpy() for p in ["ball"] + players}
    row_of = {(p, f): i for i, (p, f) in enumerate(zip(tracking["period_id"], tracking["frame_id"]))}
    episode = list(zip(tracking["period_id"], tracking["episode_id"]))
    last_row = {key: i for i, key in enumerate(episode)}  # the last frame of every episode

    events = {}  # of two events of a player at a frame, the one that is not a control
    for e in pd.read_parquet(f"{EVENT_DIR}/{match_id}.parquet").dropna(subset=["frame_id"]).itertuples():
        row = row_of.get((e.period_id, int(e.frame_id)))
        if row is not None and events.get((row, e.player_id), "control") == "control":
            events[(row, e.player_id)] = e.spadl_type

    rows = []
    for s in scenes.itertuples():
        first = row_of[(s.period_id, s.frame_id)]
        t_obs, t_end = first + (OBS_LEN - 1) * sample_freq, first + (window - 1) * sample_freq
        if tracking["frame_id"].iat[t_end] != s.frame_id + t_end - first or episode[t_end] != episode[first]:
            raise ValueError(f"{match_id}: the frames of the scene at {s.frame_id} are not consecutive in one episode")
        action = scene_action(labels, xy, events, t_obs, t_end, last_row[episode[first]])
        to_slot = {getattr(s, f"slot_{k}"): k for k in range(1, N_AGENTS)}
        guided = action["label"] in GUIDED_LABELS
        rows.append(
            dict(
                actor=to_slot[action["actor"]] if guided else 0,
                target=to_slot[action["target"]] if guided else 0,
                **{k: v for k, v in action.items() if k not in ("actor", "target")},
            )
        )
    return pd.DataFrame(rows, index=scenes.index)


def certain_actors(scenes: np.ndarray, poss: np.ndarray, dt: float = 1 / RAW_FPS) -> np.ndarray:
    """Actor known from the observed frames alone, (n,) slots (0 = not known): the observed possessor if the ball is
    within HOLD_RADIUS of it, else the first player to reach the ball in flight within ARRIVAL_SECONDS and
    ARRIVAL_MARGIN ahead of the next (all moving on at their velocities, players turning by REACH_ACCEL; the
    passer left out). scenes (n, T, N, C): positions and velocities first; poss (n, T).
    """
    last = OBS_LEN - 1
    pos, vel = scenes[:, last, :, :2], scenes[:, last, :, 2:4]  # (n, N, 2)
    n = len(scenes)
    holder = poss[:, last]
    holds = (holder > 0) & (np.linalg.norm(pos[np.arange(n), holder] - pos[:, 0], axis=-1) <= HOLD_RADIUS)

    taus = np.arange(1, round((ARRIVAL_SECONDS + ARRIVAL_MARGIN) / dt) + 1) * dt  # (S,)
    ball = pos[:, None, 0] + vel[:, None, 0] * taus[None, :, None]  # (n, S, 2)
    players = pos[:, None, 1:] + vel[:, None, 1:] * taus[None, :, None, None]  # (n, S, N - 1, 2)
    reach = POSS_THRESHOLD + 0.5 * REACH_ACCEL * taus[None, :, None] ** 2
    reached = np.linalg.norm(players - ball[:, :, None], axis=-1) <= reach  # (n, S, N - 1)
    first = np.where(reached.any(axis=1), taus[reached.argmax(axis=1)], np.inf)  # (n, N - 1)

    seen = np.where(poss[:, : last + 1] > 0, poss[:, : last + 1], 0)
    let_go = np.array([row[row > 0][-1] if (row > 0).any() else 0 for row in seen])  # the last observed possessor
    first[let_go > 0, let_go[let_go > 0] - 1] = np.inf
    order = np.sort(first, axis=1)
    sure = (order[:, 0] <= ARRIVAL_SECONDS) & (order[:, 1] > order[:, 0] + ARRIVAL_MARGIN)
    return np.where(holds, holder, np.where(sure, first.argmin(axis=1) + 1, 0))


def performed_target(pos: np.ndarray, poss: np.ndarray, actor: int, fps: float) -> int:
    """Target the actor performs in a scene without events (a generated one), by the same rule at the scene's fps:
    a teammate's slot, its own for a dribble, 0 if undecided, -1 if another player gets the ball first.
    pos (T, N, 2) in metres, poss (T,). An opponent winning the ball within TAKEN_METRES of the actor took it off.
    """
    n_frames, start = len(poss), OBS_LEN - 1
    if poss[start] not in (0, actor):  # an observed possessor other than the actor has let the ball go
        let_go = poss[start]
        while start < n_frames and poss[start] == let_go:
            start += 1
    anchor = next((t for t in range(start, n_frames) if poss[t] > 0), None)
    if anchor is None:
        return 0
    if poss[anchor] != actor:
        return -1
    receive = next((t for t in range(anchor + 1, n_frames) if poss[t] not in (0, actor)), None)
    release = max(t for t in range(anchor, receive or n_frames) if poss[t] == actor)

    window = int(DECISION_SECONDS * fps)
    track = pos[anchor : min(release, anchor + window) + 1, actor]
    if release - anchor > window or np.linalg.norm(track - track[0], axis=1).max() >= DRIBBLE_METRES:
        return actor
    if receive is None:
        return 0
    receiver, team = poss[receive], (actor - 1) // TEAM_SIZE
    if (receiver - 1) // TEAM_SIZE == team:
        return receiver
    if np.linalg.norm(pos[receive, receiver] - pos[release, actor]) < TAKEN_METRES:
        return actor
    mates = [k for k in range(1 + team * TEAM_SIZE, 1 + (team + 1) * TEAM_SIZE) if k != actor]
    k = intended_receiver(pos[release, actor], pos[receive, receiver], pos[receive, mates])
    return mates[k] if k >= 0 else 0


def performed_targets(pos: np.ndarray, poss: np.ndarray, actors: np.ndarray, fps: float) -> np.ndarray:
    """performed_target of every mode: pos (n, K, T, N, 2), poss (n, K, T), actors (n,) -> (n, K)."""
    return np.array(
        [[performed_target(p, e, actor, fps) for p, e in zip(ps, es)] for ps, es, actor in zip(pos, poss, actors)]
    ).reshape(poss.shape[:2])


def label_scenes(meta: pd.DataFrame, scenes: np.ndarray, poss: np.ndarray, dataset: str) -> pd.DataFrame:
    """The {split}_action.csv table of a split, from its meta, scenes (n, T, N, C) and possessors (n, T)."""
    sample_freq = int(RAW_FPS / FPS[dataset])
    window = int(round(WINDOW_SECONDS[dataset] * FPS[dataset]))
    actions = [label_match(m, rows, sample_freq, window) for m, rows in meta.groupby("match_id", sort=False)]
    actions = pd.concat(actions).sort_index()
    actions["certain_actor"] = certain_actors(scenes, poss.astype(int))
    return actions.round({"anchor_delay": 2, "hold": 2, "max_disp": 2})


def summary(actions: pd.DataFrame) -> str:
    """Shares of the labels and of the certain actors of a split, for printing."""
    shares = actions["label"].value_counts(normalize=True)
    order = list(GUIDED_LABELS) + sorted(set(shares.index) - set(GUIDED_LABELS))
    certain = actions["certain_actor"] > 0
    agree = (actions["certain_actor"] == actions["actor"])[certain & (actions["actor"] > 0)].mean()
    labels = ", ".join(f"{k} {shares.get(k, 0):.1%}" for k in order)
    return f"{labels} | certain actor {certain.mean():.1%} (the labelled one in {agree:.1%})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=list(WINDOW_SECONDS))
    args = parser.parse_args()

    for split in SPLITS:
        meta_path = f"{DATA_DIRS[args.dataset]}/{split}_meta.csv"
        if not os.path.exists(meta_path):
            continue
        scenes = np.load(f"{DATA_DIRS[args.dataset]}/{split}.npy")
        poss = np.load(f"{DATA_DIRS[args.dataset]}/{split}_poss.npy")
        actions = label_scenes(pd.read_csv(meta_path), scenes, poss, args.dataset)
        out_path = f"{DATA_DIRS[args.dataset]}/{split}_action.csv"
        actions.to_csv(out_path, index=False)
        print(f"[{split}] scenes: {len(actions)} | {summary(actions)}")
        print(out_path)


if __name__ == "__main__":
    main()
