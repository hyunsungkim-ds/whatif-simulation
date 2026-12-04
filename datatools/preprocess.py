"""Build a scene dataset from the processed Sportec tracking: in-play 11 vs 11 episodes cut into overlapping windows.

Usage: python -m datatools.preprocess --dataset custom

Output in DATA_DIRS[dataset], for each split of the matches (file order, N_TRAIN : N_VALID : rest):
- {split}.npy       (n, T, 23, 6) float32: KINEMATICS of [ball, home 11, away 11], positions from the pitch centre
- {split}_poss.npy  (n, T) int8: possessor from the event-based labels, 0 = nobody, 1-22 = the player in that slot
- {split}_meta.csv  match, period, episode and first frame of every scene, and the player in each slot
- {split}_action.csv  the action at the end of the observation of every scene (datatools.action_guide)

Rules:
- an episode (episode_id > 0) is used if exactly 11 players per team have positions in it, none of them missing,
  and it lasts at least one window
- a team's slots follow the DFL playing positions (POSITION_ORDER), ties in the order of the match sheet
- frames are taken every RAW_FPS / FPS-th from the start of the episode (as in PathCRF); the possessor of a
  sampled frame is the last player labelled since the previous sampled frame, so one-frame touches survive
- windows overlap by half; one more window is aligned to the end of the episode if the last one stops short of it
"""

import argparse
import os
import re
import xml.etree.ElementTree as ET
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from datatools.action_guide import label_scenes, summary
from datatools.config import (
    DATA_DIRS,
    FPS,
    KINEMATICS,
    META_DIR,
    N_TRAIN,
    N_VALID,
    PITCH_X,
    PITCH_Y,
    POSITION_ORDER,
    RAW_FPS,
    TEAM_SIZE,
    TRACKING_DIR,
    WINDOW_SECONDS,
)

TEAMS = ("home", "away")


def split_match_ids() -> Dict[str, List[str]]:
    """Match ids of the train / valid / test splits, in file order."""
    match_ids = sorted(Path(f).stem for f in glob(f"{TRACKING_DIR}/*.parquet"))
    splits = (match_ids[:N_TRAIN], match_ids[N_TRAIN : N_TRAIN + N_VALID], match_ids[N_TRAIN + N_VALID :])
    return dict(zip(("train", "valid", "test"), splits))


def load_slot_ranks(match_id: str) -> Dict[str, Tuple[int, int]]:
    """Sort key of every player on the match sheet: (rank of the DFL playing position, order on the sheet)."""
    (meta_path,) = glob(f"{META_DIR}/*matchinformation*{match_id}.xml")
    ranks = {}
    for team in ET.parse(meta_path).getroot().iter("Team"):
        side = "home" if team.get("Role") == "home" else "away"
        for order, player in enumerate(team.iter("Player")):
            position = player.get("PlayingPosition")
            rank = POSITION_ORDER.index(position) if position in POSITION_ORDER else len(POSITION_ORDER)
            ranks[f"{side}_{player.get('ShirtNumber')}"] = (rank, order)
    return ranks


def downsample_possessor(slots: np.ndarray, sample_idx: np.ndarray) -> np.ndarray:
    """Possessor slot of each sampled frame: the last non-zero one since the previous sampled frame, else 0."""
    last_idx = np.maximum.accumulate(np.where(slots > 0, np.arange(len(slots)), -1))[sample_idx]
    prev_idx = np.concatenate([[-1], sample_idx[:-1]])
    return np.where(last_idx > prev_idx, slots[np.maximum(last_idx, 0)], 0)


def window_starts(total: int, window: int, stride: int) -> List[int]:
    """Start offsets of the windows over [0, total), plus an end-aligned one if the last stops short of the end."""
    starts = list(range(0, total - window + 1, stride))
    if starts[-1] != total - window:
        starts.append(total - window)
    return starts


def build_match_scenes(match_id: str, window: int, sample_freq: int) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Scenes of one match: features (n, T, 23, 6), possessors (n, T) and the meta rows."""
    tracking = pd.read_parquet(f"{TRACKING_DIR}/{match_id}.parquet")
    ranks = load_slot_ranks(match_id)
    players = [c[:-2] for c in tracking.columns if re.fullmatch(r"(home|away)_\d+_x", c)]
    tracking[[f"{p}_x" for p in ["ball"] + players]] -= PITCH_X / 2
    tracking[[f"{p}_y" for p in ["ball"] + players]] -= PITCH_Y / 2

    feats, poss, meta = [], [], []
    counts = dict.fromkeys(("episodes", "not_11v11", "missing", "short", "scenes"), 0)

    for episode, ep_tracking in tracking[tracking["episode_id"] > 0].groupby("episode_id"):
        counts["episodes"] += 1
        active = [p for p in players if ep_tracking[f"{p}_x"].notna().any()]
        if any(sum(p.startswith(team) for p in active) != TEAM_SIZE for team in TEAMS):
            counts["not_11v11"] += 1
            continue
        if ep_tracking[[f"{p}_x" for p in active]].isna().any().any():
            counts["missing"] += 1
            continue
        if len(ep_tracking) < window * sample_freq:
            counts["short"] += 1
            continue

        unranked = [p for p in active if ranks[p][0] == len(POSITION_ORDER)]
        if unranked:
            print(f"[{match_id}] warning: no playing position for {unranked} in episode {episode}: placed last")
        active = sorted(active, key=lambda p: (TEAMS.index(p.split("_")[0]), ranks[p]))  # home first, by position
        slots = ["ball"] + active
        slot_ids = ep_tracking["player_id"].map({p: i for i, p in enumerate(slots)}).fillna(0).to_numpy(dtype=int)

        sample_idx = np.arange(0, len(ep_tracking), sample_freq)
        ep_tracking = ep_tracking.iloc[sample_idx]
        ep_feats = ep_tracking[[f"{p}_{k}" for p in slots for k in KINEMATICS]].to_numpy(dtype=np.float32)
        ep_feats = ep_feats.reshape(len(sample_idx), len(slots), len(KINEMATICS))
        ep_poss = downsample_possessor(slot_ids, sample_idx)

        for start in window_starts(len(sample_idx), window, window // 2):
            feats.append(ep_feats[start : start + window])
            poss.append(ep_poss[start : start + window])
            first = ep_tracking.iloc[start]
            meta.append([match_id, int(first["period_id"]), int(episode), int(first["frame_id"])] + slots[1:])
        counts["scenes"] = len(feats)

    print(f"[{match_id}] " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
    meta_cols = ["match_id", "period_id", "episode_id", "frame_id"] + [f"slot_{i}" for i in range(1, len(slots))]
    meta = pd.DataFrame(meta, columns=meta_cols)
    return np.stack(feats), np.stack(poss).astype(np.int8), meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=list(WINDOW_SECONDS))
    args = parser.parse_args()

    sample_freq = int(RAW_FPS / FPS[args.dataset])
    window = int(round(WINDOW_SECONDS[args.dataset] * FPS[args.dataset]))
    out_dir = Path(DATA_DIRS[args.dataset])
    os.makedirs(out_dir, exist_ok=True)

    for split, match_ids in split_match_ids().items():
        feats, poss, meta = zip(*(build_match_scenes(m, window, sample_freq) for m in match_ids))
        feats, poss, meta = np.concatenate(feats), np.concatenate(poss), pd.concat(meta, ignore_index=True)
        np.save(out_dir / f"{split}.npy", feats)
        np.save(out_dir / f"{split}_poss.npy", poss)
        meta.to_csv(out_dir / f"{split}_meta.csv", index=False)
        actions = label_scenes(meta, feats, poss, args.dataset)
        actions.to_csv(out_dir / f"{split}_action.csv", index=False)
        print(f"[{split}] matches: {len(match_ids)}, scenes: {len(feats)}")
        print(f"[{split}] actions: {summary(actions)}")
        print()
    print(out_dir)


if __name__ == "__main__":
    main()
