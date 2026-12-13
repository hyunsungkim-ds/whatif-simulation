"""Generation service of q3 (pick the receiver): continue a test scene with its ball holder passing to the picked
teammate (or dribbling), using the action-guided JointDiff of whatif-simulation, draw it with the repo's Animator
and serve the mp4.

  POST /generate {scene_id, target, seed?}  -> {job_id}
  GET  /job/<job_id>                         -> {stage, generator, actor, target, seed, stage_ms, pick, error?, future?}
  GET  /video/<job_id>                       -> video/mp4: the 2 s observation, then the 6 s generated
  GET  /health

stage goes queued -> infer -> render -> done (or error); future (xy (30, 23, 2), poss (30,) as drawn, and ball_model
(30, 2), the ball the model generated) comes with done.

Inference follows visualize.py --target: N_MODES completions under the guide [actor, target], where actor is the
scene's certain_actor. Each is drawn with its ball rebuilt from the possessors (datatools.dataset.reconstruct_ball,
as the study's videos): held ahead of the possessor, straight and slowing down between two of them. A completion
follows if its actor really does the target (performed_targets) both as generated and as rebuilt. One that follows
is valid if its generated ball is never beyond HELD_GAP_MAX from the player its possessor label names (held_gap) and
never turns by more than LONE_TURN_MAX with no player near (lone_turn). Of the valid ones, the one whose ball the
rebuilding moves the least is drawn (the mean distance over the generated frames): its labels and its ball agree
the most, and the clip stays closest to what the model generated. If none is valid, the same among those that
follow; if none follows, the first. pick records which one, whether it follows and is valid, how many do, and how
far its ball was moved.
At most RENDER_WORKERS jobs run at once, the others wait as queued; the model runs one batch at a time.
Videos and job records stay in --out.

Usage: python sim/service.py [--port 8793] [--trial 720] [--modes 50]
Environment: WHATIF_DIR (see sim/whatif_path.py), CUDA_VISIBLE_DEVICES, SIM_THREADS (torch CPU threads, 2).
"""

import argparse
import json
import multiprocessing
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from whatif_path import whatif_dir  # noqa: E402

WHATIF = whatif_dir()

RENDER_WORKERS = 2
JOB_ID = re.compile(r"[0-9a-f]{32}\Z")
TEAM_SIZE = 11


def render_job(xy: np.ndarray, poss: np.ndarray, text: str, out_path: str) -> None:
    """Runs in a worker process: matplotlib is not thread-safe."""
    from render import render

    render(xy, poss, Path(out_path), text=text)


def guide_text(actor: int, target: int) -> str:
    """As visualize.guide_text writes an action guide under the pitch."""
    return f"{actor} dribble" if target == actor else f"{actor} → {target}"


HELD_GAP_MAX = 4.0  # metres from the ball to its possessor: beyond the 99th percentile of the real test scenes
LONE_TURN_MAX = 15.0  # degrees the ball turns with no player near: beyond the 99th percentile of the real test scenes
ALONE = 3.0  # metres to the nearest player beyond which nobody can have touched the ball
MOVING = 2.0  # m/s under which the heading of the ball is not read


def held_gap(xy: np.ndarray, poss: np.ndarray, n_obs: int) -> np.ndarray:
    """Largest distance (m) from the ball to the player its possessor label names, over the generated frames of each
    completion: xy (K, T, N, 2) in metres, poss (K, T) -> (K,)."""
    holder = xy[np.arange(len(poss))[:, None], np.arange(poss.shape[1]), np.maximum(poss, 1)]
    gap = np.linalg.norm(xy[:, :, 0] - holder, axis=-1)
    return np.where(poss > 0, gap, 0)[:, n_obs:].max(-1)


def lone_turn(xy: np.ndarray, fps: float, n_obs: int) -> np.ndarray:
    """Largest turn (degrees) of the ball of each completion at a frame, from the last observed one on, where no
    player is within ALONE and the ball is faster than MOVING before and after: xy (K, T, N, 2) in metres -> (K,)."""
    ball = xy[:, :, 0].astype(np.float64)
    step = np.diff(ball, axis=1)
    speed = np.linalg.norm(step, axis=-1) * fps
    a, b = step[:, :-1], step[:, 1:]  # into and out of the frames 1 .. T - 2
    turn = np.degrees(np.abs(np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1))))
    nearest = np.linalg.norm(xy[:, 1:-1, 1:] - ball[:, 1:-1, None], axis=-1).min(-1)
    read = (nearest > ALONE) & (speed[:, :-1] > MOVING) & (speed[:, 1:] > MOVING)
    read &= np.arange(1, ball.shape[1] - 1) >= n_obs - 1  # the turn at the last observed frame is the model's too
    return np.where(read, turn, 0).max(-1)


class Model:
    """The trained model of a trial and the test split it reads, loaded once."""

    def __init__(self, trial: int, n_modes: int):
        os.chdir(WHATIF)  # the repo reads saved/ and data/ relative to its root
        sys.path.insert(0, str(WHATIF))
        import torch

        from datatools.action_guide import performed_targets
        from datatools.config import XY_SCALE
        from datatools.dataset import heuristic_possessor, reconstruct_ball
        from inference import load_dataset, load_model

        torch.set_num_threads(int(os.environ.get("SIM_THREADS", "2")))
        self.torch, self.performed_targets, self.heuristic_possessor = torch, performed_targets, heuristic_possessor
        self.reconstruct_ball = reconstruct_ball
        self.xy_scale, self.n_modes, self.trial = XY_SCALE, n_modes, trial
        self.model, args, self.device = load_model(trial)
        if args.get("action") is not True:
            raise ValueError(f"trial {trial} is not action-guided")
        self.dataset = load_dataset(args, "test")
        self.lock = threading.Lock()
        self.n_obs = int(self.dataset.obs_mask.sum())  # observed frames are kept, the same in every completion

    def certain_actor(self, index: int) -> int:
        return int(self.dataset.actions[index, 2])

    def sample(
        self, index: int, actor: int, target: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
        """xy (T, 23, 2) in metres and poss (T,) of one completion of a test scene under the guide [actor, target],
        with the ball rebuilt from the possessors, its pick, and the ball (T, 2) the model generated for it."""
        torch = self.torch
        feats, poss, obs_mask, _ = self.dataset[index]
        guide = torch.tensor([actor, target])
        with self.lock, torch.inference_mode():
            torch.manual_seed(seed)
            batch = [
                x[None].to(self.device).repeat_interleave(self.n_modes, dim=0) for x in (feats, poss, obs_mask, guide)
            ]
            pred_xy, pred_poss = self.model.sample(*batch)
            pred_xy = pred_xy * self.xy_scale
            if not self.model.joint:
                pred_poss = torch.where(batch[2], batch[1], self.heuristic_possessor(pred_xy))  # as inference.py
            xy, poss = pred_xy.cpu().numpy(), pred_poss.cpu().numpy().astype(np.int8)  # (K, T, N, 2), (K, T)
        # The ball as it is drawn: rebuilt from the possessors, as the study's videos (inference.py --recon_ball)
        shown_xy, shown_poss = self.reconstruct_ball(xy, poss, self.dataset.fps)
        n_obs, fps, actors = self.n_obs, self.dataset.fps, np.array([actor])
        done = self.performed_targets(xy[None], poss[None], actors, fps)[0]
        done_shown = self.performed_targets(shown_xy[None], shown_poss[None], actors, fps)[0]
        followed = (done == target) & (done_shown == target)  # as generated, and still so once rebuilt
        valid = followed & (held_gap(xy, poss, n_obs) <= HELD_GAP_MAX) & (lone_turn(xy, fps, n_obs) <= LONE_TURN_MAX)
        moved = np.linalg.norm(shown_xy[:, n_obs:, 0] - xy[:, n_obs:, 0], axis=-1).mean(-1)  # (K,) by the rebuilding
        pool = np.flatnonzero(valid if valid.any() else followed)
        mode = int(pool[np.argmin(moved[pool])]) if len(pool) else 0
        pick = {
            "trial": self.trial,
            "mode": mode,
            "followed": bool(followed[mode]),
            "valid": bool(valid[mode]),
            "n_followed": int(followed.sum()),
            "n_valid": int(valid.sum()),
            "n_modes": self.n_modes,
            "select": "least_moved",
            "ball_moved": round(float(moved[mode]), 2),
            "recon_ball": True,
        }
        return shown_xy[mode], shown_poss[mode], pick, xy[mode, :, 0]


class Jobs:
    def __init__(self, scenes: dict, model: Model, out: Path):
        self.scenes, self.model, self.out = scenes, model, out
        self.jobs, self.lock = {}, threading.Lock()
        self.slots = threading.Semaphore(RENDER_WORKERS)
        self.pool = ProcessPoolExecutor(RENDER_WORKERS, mp_context=multiprocessing.get_context("spawn"))

    def submit(self, scene_id: str, target: int, seed: int) -> str:
        job_id = uuid.uuid4().hex
        scene = self.scenes[scene_id]
        job = {
            "stage": "queued",
            "generator": "model",
            "scene_id": scene_id,
            "index": scene["index"],
            "actor": scene["actor"],
            "target": target,
            "seed": seed,
            "stage_ms": {},
        }
        with self.lock:
            self.jobs[job_id] = job
        threading.Thread(target=self.run, args=(job_id,), daemon=True).start()
        return job_id

    def set(self, job_id: str, **fields) -> None:
        with self.lock:
            self.jobs[job_id].update(fields)

    def run(self, job_id: str) -> None:
        job = dict(self.jobs[job_id])
        try:
            with self.slots:
                t0 = time.perf_counter()
                self.set(job_id, stage="infer")
                xy, poss, pick, ball = self.model.sample(job["index"], job["actor"], job["target"], job["seed"])
                t1 = time.perf_counter()
                self.set(job_id, stage="render", pick=pick, stage_ms={"infer": round(1000 * (t1 - t0))})
                text = guide_text(job["actor"], job["target"])
                self.pool.submit(render_job, xy, poss, text, str(self.out / f"{job_id}.mp4")).result(timeout=120)
                t2 = time.perf_counter()
            n_obs = int(self.model.dataset.obs_mask.sum())
            future = {
                "xy": xy[n_obs:].round(2).tolist(),
                "poss": poss[n_obs:].astype(int).tolist(),
                "ball_model": ball[n_obs:].round(2).tolist(),
            }
            self.set(
                job_id,
                stage="done",
                future=future,
                stage_ms={"infer": round(1000 * (t1 - t0)), "render": round(1000 * (t2 - t1))},
            )
            with self.lock:
                record = dict(self.jobs[job_id])
            (self.out / f"{job_id}.json").write_text(json.dumps({"job_id": job_id, **record}), encoding="utf-8")
        except Exception as error:  # noqa: BLE001 - any failure ends the job, the service keeps running
            print(f"job {job_id} failed: {type(error).__name__}: {error}", flush=True)
            self.set(job_id, stage="error", error=type(error).__name__)

    def view(self, job_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return None if job is None else dict(job)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status: int, payload: dict) -> None:
        self.reply(status, json.dumps(payload).encode())

    def do_GET(self) -> None:
        jobs: Jobs = self.server.jobs
        parts = self.path.strip("/").split("/")
        if parts == ["health"]:
            return self.reply_json(200, {"ok": True, "trial": jobs.model.trial, "modes": jobs.model.n_modes})
        if len(parts) != 2 or parts[0] not in ("job", "video") or not JOB_ID.fullmatch(parts[1]):
            return self.reply_json(404, {"error": "not found"})
        if parts[0] == "job":
            job = jobs.view(parts[1])
            return self.reply_json(200, job) if job else self.reply_json(404, {"error": "unknown job"})
        video = jobs.out / f"{parts[1]}.mp4"
        if not video.is_file() or (jobs.view(parts[1]) or {"stage": "done"})["stage"] != "done":
            return self.reply_json(404, {"error": "no video"})
        self.reply(200, video.read_bytes(), "video/mp4")

    def do_POST(self) -> None:
        jobs: Jobs = self.server.jobs
        if self.path != "/generate":
            return self.reply_json(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 65536)))
            scene_id, target = body["scene_id"], body["target"]
            seed = body.get("seed", int.from_bytes(uuid.uuid4().bytes[:4], "little"))
            if scene_id not in jobs.scenes or type(target) is not int or type(seed) is not int:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.reply_json(400, {"error": "bad request"})
        actor = jobs.scenes[scene_id]["actor"]
        if (target <= TEAM_SIZE) != (actor <= TEAM_SIZE) or not 1 <= target <= 2 * TEAM_SIZE:
            return self.reply_json(400, {"error": "target must be the actor or a teammate"})
        self.reply_json(200, {"job_id": jobs.submit(scene_id, target, seed)})

    def log_message(self, fmt: str, *args) -> None:
        pass


def load_scenes(study_path: Path, model: Model) -> dict:
    """q3 scenes of study.json: id -> test index and actor, checked against the model's own certain_actor."""
    scenes = {}
    for scene in json.loads(study_path.read_text(encoding="utf-8"))["q3"]:
        index = int(scene["meta"]["scene"])
        if model.certain_actor(index) != scene["actor"]:
            raise ValueError(f"{scene['id']}: actor {scene['actor']} is not certain_actor {model.certain_actor(index)}")
        scenes[scene["id"]] = {"index": index, "actor": scene["actor"]}
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--trial", type=int, default=720)
    parser.add_argument("--modes", type=int, default=50, help="Completions per pick, of which one is drawn.")
    parser.add_argument("--study", type=Path, default=ROOT / "static" / "data" / "study.json")
    parser.add_argument("--out", type=Path, default=ROOT / "sim" / "out")
    args = parser.parse_args()
    study, out = args.study.resolve(), args.out.resolve()  # before Model changes the working directory
    out.mkdir(parents=True, exist_ok=True)
    model = Model(args.trial, args.modes)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.jobs = Jobs(load_scenes(study, model), model, out)
    print(
        f"sim service on http://{args.host}:{args.port}: trial {args.trial} on {model.device}, {args.modes} modes, "
        f"{len(server.jobs.scenes)} scenes, held gap up to {HELD_GAP_MAX} m, lone turn up to {LONE_TURN_MAX} deg",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
