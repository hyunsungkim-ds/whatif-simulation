"""Add the two domain-knowledge quizzes to static/data/study.json from whatif-simulation's animations/ (README, "유저 스터디
클립"): `select` (pass_select, who will the ball holder pass to) and `success` (pass_success, will the marked pass work).

  animations/pass_select/{order}_{scene}_query.mp4, _answer.png, option_probs.csv
  animations/pass_success/{order}_{scene}_query.mp4, _answer.png, success_probs.csv

Order 0 is the tutorial: its answer goes into study.json, since the page shows it right after the participant answers.
The answers of orders 1-5 go to data/quiz_key.json and their answer images to data/quiz/, which the server hands out
only once the participant has submitted the task (server.py, /api/quiz/answers). Videos keep 25 fps and are copied under
opaque names, so neither file names nor study.json say which order or scene a clip is.

Usage (from the project root): python sim/build_quiz.py [--whatif <whatif-simulation>]; build_study.py also calls it.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from whatif_path import whatif_dir  # noqa: E402

QUIZZES = {"select": "pass_select", "success": "pass_success"}
CLIP = re.compile(r"(?P<order>\d+)_(?P<scene>\d+)_query\.mp4")


def opaque(task: str, name: str) -> str:
    return hashlib.sha256(f"ai618:{task}:{name}".encode()).hexdigest()[:8]


def last_frame(video: Path, out: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.3", "-i", str(video), "-update", "1", str(out)],
                   check=True)


def player(player_id: str, own_team: str) -> dict:
    """away_8 -> {"team": "blue", "number": 8}: the team that has the ball is drawn blue, the other red."""
    team, number = player_id.rsplit("_", 1)
    return {"team": "blue" if team == own_team else "red", "number": int(number)}


def select_answer(rows: pd.DataFrame) -> dict:
    answer = rows[rows["is_answer"]]
    if len(answer) != 1:
        raise ValueError(f"{rows['scene'].iloc[0]}: expected one is_answer row")
    return {"receiver": int(answer["option"].iloc[0]),
            "probs": {str(int(o)): float(p) for o, p in zip(rows["option"], rows["prob"])}}


def success_answer(row: pd.Series) -> dict:
    own = row["target_id"].rsplit("_", 1)[0]
    return {"success": bool(row["success"]), "prob": float(row["prob"]),
            "receiver": player(row["receiver_id"], own)}


def build(whatif: Path) -> tuple[dict, dict]:
    """study.json entries {task: [scene]} and the answer key {scene_id: answer} of the five main problems."""
    media_root, private = ROOT / "static" / "media", ROOT / "data" / "quiz"
    shutil.rmtree(private, ignore_errors=True)
    private.mkdir(parents=True)
    study, key = {}, {}
    for task, folder in QUIZZES.items():
        source, media = whatif / "animations" / folder, media_root / task
        shutil.rmtree(media, ignore_errors=True)
        media.mkdir(parents=True)
        table = pd.read_csv(source / ("option_probs.csv" if task == "select" else "success_probs.csv"))
        scenes = []
        for clip in sorted(source.glob("*_query.mp4"), key=lambda f: int(CLIP.fullmatch(f.name)["order"])):
            order, name = int(CLIP.fullmatch(clip.name)["order"]), clip.name.removesuffix("_query.mp4")
            vid = opaque(task, clip.name)
            shutil.copyfile(clip, media / f"{vid}.mp4")
            last_frame(clip, media / f"{vid}.png")
            scene = {"id": f"{task}_{order}", "tutorial": order == 0, "meta": {"scene": name},
                     "video": {"src": f"media/{task}/{vid}.mp4", "poster": f"media/{task}/{vid}.png",
                               "width": 900, "height": 600, "fps": 25}}
            if task == "select":
                rows = table[table["scene"] == name]
                scene["passer"] = int(rows["passer"].iloc[0])
                scene["options"] = sorted(int(o) for o in rows["option"])
                answer = select_answer(rows)
            else:
                row = table[table["scene"] == name].iloc[0]
                scene["passer"], scene["target"] = int(row["passer"]), int(row["target"])
                answer = success_answer(row)
            image = clip.with_name(f"{name}_answer.png")
            if order == 0:
                aid = opaque(task, image.name)
                shutil.copyfile(image, media / f"{aid}.png")
                scene["answer"] = {**answer, "image": f"media/{task}/{aid}.png"}
            else:
                shutil.copyfile(image, private / f"{scene['id']}.png")
                key[scene["id"]] = {**answer, "image": f"data/quiz/{scene['id']}.png"}
            scenes.append(scene)
        if [s["tutorial"] for s in scenes] != [True] + [False] * (len(scenes) - 1):
            raise ValueError(f"{folder}: expected order 0 (tutorial) then 1..n")
        study[task] = scenes
    return study, key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--whatif", type=Path, default=whatif_dir())
    args = parser.parse_args()
    path = ROOT / "static" / "data" / "study.json"
    study = json.loads(path.read_text(encoding="utf-8"))
    quiz, key = build(args.whatif)
    study.update(quiz)
    path.write_text(json.dumps(study, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (ROOT / "data" / "quiz_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    for task, scenes in quiz.items():
        print(task, [s["meta"]["scene"] for s in scenes])


if __name__ == "__main__":
    main()
