"""Build static/data/study.json and static/media/ from the videos of the user study (user_study/Q{3,4,5}_{scene}/,
named by the question numbers the page shows; Q1 and Q2 are the quizzes).

  Q3_{scene}/  {scene}_true.mp4, {scene}_527_{SADE}.mp4, {scene}_577_{SADE}.mp4         -> q1, ranked 1-3
  Q4_{scene}/  {scene}_true.mp4, three {scene}_527_{SADE}.mp4 (the lowest SADE first)   -> q2, ranked 1-4
  Q5_{scene}/  {scene}_obs.mp4 (the 2 s shown); the other files are references only     -> q3, pick the receiver

and then the two quizzes, select and success, through build_quiz.py.

The scene number is the row of whatif-simulation's custom test split. Candidate videos are copied under opaque ids so
that neither the page nor the file names tell which one is real; the key (id -> source, SADE, original file) goes to
data/answer_key.json, which the server reads and never serves. The q3 click targets are the player centres on the last
observed frame, from test.npy through the same pitch-to-pixel map as the Animator.

Only the scenes in KEEP are used for q1 and q2 (12-14: five scenes each that the team found hard to tell from the
real one, chosen by Hyunsung before the study). q3 uses every Q5_ folder.

Usage (from the project root): python sim/build_study.py [--videos ../user_study] [--whatif <whatif-simulation>]
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from build_quiz import build as build_quiz  # noqa: E402
from render import render  # noqa: E402
from whatif_path import whatif_dir  # noqa: E402

FOLDERS = {"q1": "Q3", "q2": "Q4", "q3": "Q5"}  # task id -> folder prefix of the videos
N_OBS = 10
TEAM_SIZE = 11
FILE_PATTERN = r"(?P<scene>\d+)_(?:(?P<true>true)|(?P<obs>obs)|(?P<model>\d+)_(?P<tag>\d{4}|home\d\d|away\d\d))\.mp4"


def opaque(task: str, name: str) -> str:
    return hashlib.sha256(f"ai618:{task}:{name}".encode()).hexdigest()[:8]


def last_observed_frame(video: Path, out: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{N_OBS - 1})",
            "-vsync",
            "0",
            "-frames:v",
            "1",
            str(out),
        ],
        check=True,
    )


KEEP = {"q1": (5, 160, 282, 441, 606), "q2": (123, 266, 333, 506, 743)}


def rank_scene(task: str, folder: Path, media: Path, key: dict) -> dict:
    scene = int(folder.name.split("_")[1])
    files = sorted(folder.glob("*.mp4"))
    parsed = {f: re.fullmatch(FILE_PATTERN, f.name) for f in files}
    if any(m is None or int(m["scene"]) != scene for m in parsed.values()):
        raise ValueError(f"unexpected file in {folder}: {[f.name for f, m in parsed.items() if m is None]}")
    true = [f for f, m in parsed.items() if m["true"]]
    generated = sorted((f for f, m in parsed.items() if m["model"]), key=lambda f: int(parsed[f]["tag"]))
    expected = 2 if task == "q1" else 3
    if len(true) != 1 or len(generated) != expected:
        raise ValueError(f"{folder}: expected 1 true and {expected} generated videos")

    scene_id, out = f"{task}_{scene}", media / task / str(scene)
    out.mkdir(parents=True, exist_ok=True)
    last_observed_frame(true[0], out / "poster.png")
    key[scene_id], candidates = {}, []
    for rank, f in enumerate(true + generated):
        m = parsed[f]
        if m["true"]:
            source, sade = "true", None
        else:
            sade = int(m["tag"]) / 100
            source = m["model"] if task == "q1" else ("527_min" if rank == 1 else "527_rand")
        cid = opaque(scene_id, f.name)
        shutil.copyfile(f, out / f"{cid}.mp4")
        key[scene_id][cid] = {"source": source, "sade": sade, "file": f.name}
        candidates.append({"id": cid, "video": f"media/{task}/{scene}/{cid}.mp4"})
    candidates.sort(key=lambda c: c["id"])  # the page shuffles per participant; this hides the file order
    return {
        "id": scene_id,
        "meta": {"scene": scene},
        "video": {"width": 900, "height": 600, "poster": f"media/{task}/{scene}/poster.png"},
        "candidates": candidates,
    }


def pick_scene(folder: Path, media: Path, scenes: np.ndarray, poss: np.ndarray, actions: pd.DataFrame) -> dict:
    scene = int(folder.name.split("_")[1])
    actor = int(actions.loc[scene, "certain_actor"])
    if actor == 0:
        raise ValueError(f"scene {scene} has no certain actor")
    out = media / "q3" / str(scene)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / f"{scene}_obs.mp4", out / "obs.mp4")
    last_observed_frame(out / "obs.mp4", out / "poster.png")
    with tempfile.TemporaryDirectory() as tmp:  # the pixel centres of the players, as the Animator draws them
        drawn = render(scenes[scene, :N_OBS, :, :2], poss[scene, :N_OBS], Path(tmp) / "obs.mp4")
    team = range(1, TEAM_SIZE + 1) if actor <= TEAM_SIZE else range(TEAM_SIZE + 1, 2 * TEAM_SIZE + 1)
    options = [
        {"slot": s, "x": float(drawn["players"][s - 1, 0]), "y": float(drawn["players"][s - 1, 1]), "self": s == actor}
        for s in [actor] + [s for s in team if s != actor]
    ]
    return {
        "id": f"q3_{scene}",
        "kind": "video",
        "meta": {"scene": scene},
        "fps": 5.0,
        "obs_frames": N_OBS,
        "video": {
            "obs": f"media/q3/{scene}/obs.mp4",
            "poster": f"media/q3/{scene}/poster.png",
            "width": drawn["width"],
            "height": drawn["height"],
        },
        "actor": actor,
        "options": options,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, default=ROOT.parent / "user_study")
    parser.add_argument("--whatif", type=Path, default=whatif_dir())
    args = parser.parse_args()

    data = args.whatif / "data" / "custom" / "sportec"
    scenes, poss = np.load(data / "test.npy", mmap_mode="r"), np.load(data / "test_poss.npy")
    actions = pd.read_csv(data / "test_action.csv")
    media = ROOT / "static" / "media"
    shutil.rmtree(media, ignore_errors=True)

    folders = {
        t: sorted(args.videos.glob(f"{prefix}_*"), key=lambda f: int(f.name.split("_")[1]))
        for t, prefix in FOLDERS.items()
    }
    for t, keep in KEEP.items():
        folders[t] = [f for f in folders[t] if int(f.name.split("_")[1]) in keep]
        if len(folders[t]) != len(keep):
            raise ValueError(f"{FOLDERS[t]}: expected scenes {keep}, found {[f.name for f in folders[t]]}")
    missing = [FOLDERS[t] for t, found in folders.items() if not found]
    if missing:
        raise ValueError(f"no {', '.join(missing)} folders in {args.videos}")
    key = {}
    study = {
        "version": 3,  # 3: five q1 and q2 scenes (12-14), so states saved with ten start over
        "fps": 5.0,
        "q1": [rank_scene("q1", f, media, key) for f in folders["q1"]],
        "q2": [rank_scene("q2", f, media, key) for f in folders["q2"]],
        "q3": [pick_scene(f, media, scenes, poss, actions) for f in folders["q3"]],
    }
    quiz, quiz_key = build_quiz(args.whatif)  # the two domain-knowledge quizzes, see build_quiz.py
    study.update(quiz)
    (ROOT / "static" / "data" / "study.json").write_text(
        json.dumps(study, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "answer_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    (ROOT / "data" / "quiz_key.json").write_text(json.dumps(quiz_key, indent=1), encoding="utf-8")
    for t in ("q1", "q2", "q3"):
        print(t, [s["meta"]["scene"] for s in study[t]])
    print("q3 actors", {s["meta"]["scene"]: s["actor"] for s in study["q3"]})


if __name__ == "__main__":
    main()
