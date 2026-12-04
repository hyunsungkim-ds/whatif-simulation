"""Action guidance of the scenes built by datatools.preprocess: the player on the ball once the observation ends
(actor) and what that player does next (target), from the possession labels and the synchronized events at RAW_FPS.

- anchor: the last observed frame if a player has the ball there, else the first later frame of the scene at which
  a player has it
- actor: the player on the ball at the anchor
- target, the actor or a teammate:
  - the actor (dribble) if it keeps the ball for more than DECISION_SECONDS after the anchor or, before letting it
    go, gets DRIBBLE_METRES away from where it was at the anchor; also if it loses the ball (LOSS_TYPES, or an
    opponent on the ball next without an event of the actor)
  - else, after a release of PASS_TYPES or with a teammate on the ball next and no event of the actor: the teammate
    who gets the ball, or, if an opponent or the outside of the pitch does, the intended one (intended_receiver)
- no guidance (actor = target = 0, trained as the dropped guide): shots, other last touches (interception, tackle,
  ...), a failed pass with no teammate within MAX_INTENT_ANGLE of its line, and a scene in which no player gets the
  ball after the observation

The scenes to guide and score at inference are those whose actor is certain from the observation alone
(certain_actors): the observed possessor at the last observed frame, or the first player a ball in flight is sure to
reach within ARRIVAL_SECONDS. What an actor does in a generated scene, which has no events, is read off its
possessors and positions at the frame rate of the scenes (performed_targets) by the rule above.

Usage: python -m datatools.actions --dataset custom (labels the scenes of an existing dataset; datatools.preprocess
       does it as part of a build)

Output in DATA_DIRS[dataset]: {split}_action.csv, a row per scene of {split}_meta.csv:
- actor, target: slots 1-22, both 0 for no guidance
- label: pass, failed_pass, dribble, lost (guided); shot, unclear, no_actor (not)
- release: the event of the actor that ends its possession; without one, ?->mate, ?->opp or ?->out by who has the
  ball next, or end if nobody does before the episode ends
- anchor_delay, hold: seconds from the last observed frame to the anchor, and from the anchor to the release
- max_disp: metres the actor gets away from its place at the anchor, up to the release or DECISION_SECONDS
- certain_actor: the slot of certain_actors, 0 if the actor is not certain from the observation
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

DECISION_SECONDS = 2.0  # the action is what the actor does within this long after the anchor
DRIBBLE_METRES = 5.0  # a run with the ball this long is a dribble, whatever follows
MAX_INTENT_ANGLE = 45.0  # degrees between a failed pass and the line to a teammate it may have been meant for

# Certain actors and performed actions, chosen on the training and validation scenes of custom (by the share of
# certain actors that are the labelled one, 90%, and of the true scenes whose performed action is the label, 92%)
HOLD_RADIUS = 2.0  # metres from the ball within which the observed possessor still holds it at the last frame
ARRIVAL_SECONDS = 1.0  # a ball in flight must reach its receiver this soon for the actor to be certain
REACH_ACCEL = 7.0  # m/s^2 by which a player can leave the line it moves along (Spearman et al. 2017, Eq. 2)
ARRIVAL_MARGIN = 0.6  # seconds by which the first player to reach a ball in flight must beat the second
TAKEN_METRES = 5.0  # an opponent who gets the ball this near the actor takes it off the actor (no pass cut out)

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
    """Whether a possession label names a player (not nobody, out_* or goal_*)."""
    return isinstance(label, str) and PLAYER.fullmatch(label) is not None


def line_angles(start: np.ndarray, end: np.ndarray, points: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Angles (M,) in radians at start (2,) between the line to end (2,) and the lines to points (M, 2)."""
    to_end, to_points = end - start, points - start
    cos = (to_points @ to_end) / ((np.linalg.norm(to_end) + eps) * (np.linalg.norm(to_points, axis=1) + eps))
    return np.arccos(np.clip(cos, -1, 1))


def intended_receiver(
    start: np.ndarray, end: np.ndarray, teammates: np.ndarray, max_angle: float = MAX_INTENT_ANGLE
) -> int:
    """Index of the teammate a failed pass was meant for, -1 if none lies within max_angle degrees of its line.

    DEFCON's rule (defcon-private@a48a17c, datatools/utils.label_intended_receivers, after Power et al. 2017 and
    un-xPass): of the teammates within max_angle of the line from the start of the pass to its end, the one of the
    largest weight * (min distance / distance to the end) * (min angle / angle), the minima over all teammates, the
    distance clipped below at 1 m and the angle at 0.01 rad. The weight is 1, down to 0.5 for a teammate nearer to
    the start than the end is (linearly over the first 10 m nearer).

    start (2,): the passer at the release; end (2,): the opponent who got the ball, or the ball where it went out,
    at that moment; teammates (M, 2): the other players of the passer's team at the same moment.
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
    """Action of one scene, with the rule of the module docstring, at RAW_FPS.

    labels (n,) object: the possessor of every frame, None for nobody, else a player id or out_* / goal_*
    xy {"ball" and every player id: (n, 2)}: positions in metres
    events {(frame, player id): SPADL type}: the events of the players, by their frame
    t_obs, t_end: the last observed and the last frame of the scene; t_last: the last frame of its episode, up to
        which the actor's possession and the next possessor are followed

    Returns actor and target (player ids, None for no guidance), label, release, anchor_delay, hold and max_disp
    (NaN without an actor).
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
    # teammates on the pitch then: the tracking of a match also holds the players off it, as NaN
    mates = [p for p in xy if is_player(p) and p[:4] == actor[:4] and p != actor and np.isfinite(xy[p][receive]).all()]
    k = intended_receiver(xy[actor][release], end, np.stack([xy[p][receive] for p in mates]))
    if k < 0:
        return action | dict(label="unclear", actor=None)
    return action | dict(label="failed_pass", target=mates[k])


def label_match(match_id: str, scenes: pd.DataFrame, sample_freq: int, window: int) -> pd.DataFrame:
    """Actions of the scenes of one match, rows of a {split}_meta.csv, with their index."""
    tracking = pd.read_parquet(f"{TRACKING_DIR}/{match_id}.parquet")
    players = [c[:-2] for c in tracking.columns if c.endswith("_x") and is_player(c[:-2])]
    labels = tracking["player_id"].to_numpy(dtype=object)
    xy = {p: tracking[[f"{p}_x", f"{p}_y"]].to_numpy() for p in ["ball"] + players}
    row_of = {(p, f): i for i, (p, f) in enumerate(zip(tracking["period_id"], tracking["frame_id"]))}
    episode = list(zip(tracking["period_id"], tracking["episode_id"]))
    last_row = {key: i for i, key in enumerate(episode)}  # the last frame of every episode

    events = {}  # a player's own events by frame; of two at a frame, the one that is not a control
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
    """Player certain to be on the ball once the observation ends, from the observed frames only: (n,) slots, 0 if
    no player is. scenes (n, T, N, C) with the positions and velocities first, in metres and m/s; poss (n, T).

    - the observed possessor at the last observed frame, if the ball is within HOLD_RADIUS of it
    - else, for a ball in flight carried on at its velocity: the first player to come within POSS_THRESHOLD of it,
      every player carried on at its velocity but free to leave that line by REACH_ACCEL, if that happens within
      ARRIVAL_SECONDS and ARRIVAL_MARGIN before any other player. The last observed possessor, who let it go,
      does not count.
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
    """Target an actor performs in a scene with no events, by the rule of the module docstring at the scene's
    frame rate: pos (T, N, 2) in metres, poss (T,), actor a slot. A teammate's slot, the actor's own for a dribble,
    0 if the scene does not tell (nobody next on the ball, or no teammate the failed pass can have been meant for),
    -1 if another player gets the ball first.

    Without events, a ball an opponent gets within TAKEN_METRES of the actor is taken off the actor, and one it
    gets farther away is a pass cut out. A possessor at the last observed frame who is not the actor has let the
    ball go: its frames are passed over.
    """
    n_frames, start = len(poss), OBS_LEN - 1
    if poss[start] not in (0, actor):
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
    """performed_target of every mode of every scene: pos (n, K, T, N, 2), poss (n, K, T), actors (n,) -> (n, K)."""
    return np.array(
        [[performed_target(p, e, actor, fps) for p, e in zip(ps, es)] for ps, es, actor in zip(pos, poss, actors)]
    ).reshape(poss.shape[:2])


def label_scenes(meta: pd.DataFrame, scenes: np.ndarray, poss: np.ndarray, dataset: str) -> pd.DataFrame:
    """Actions of the scenes of a split, a row per row of its meta (columns as in the module docstring): scenes
    (n, T, N, C) and poss (n, T) as datatools.preprocess saves them."""
    sample_freq = int(RAW_FPS / FPS[dataset])
    window = int(round(WINDOW_SECONDS[dataset] * FPS[dataset]))
    actions = [label_match(m, rows, sample_freq, window) for m, rows in meta.groupby("match_id", sort=False)]
    actions = pd.concat(actions).sort_index()
    actions["certain_actor"] = certain_actors(scenes, poss.astype(int))
    return actions.round({"anchor_delay": 2, "hold": 2, "max_disp": 2})


def summary(actions: pd.DataFrame) -> str:
    """Shares of the labels of a split, the guided ones first, and of the certain actors."""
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
