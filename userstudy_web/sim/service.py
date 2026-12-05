"""Generation service of q3 (pick the receiver): continue a test scene with its ball holder passing to the picked
teammate (or dribbling), using the action-guided JointDiff of whatif-simulation, draw it with the repo's Animator
and serve the mp4.

  POST /generate {scene_id, target, seed?}  -> {job_id}
  GET  /job/<job_id>                         -> {stage, generator, actor, target, seed, stage_ms, pick, error?, future?}
  GET  /video/<job_id>                       -> video/mp4: the 2 s observation, then the 6 s generated
  GET  /health

stage goes queued -> infer -> render -> done (or error); future (pos (30, 23, 2), poss (30,)) comes with done.

Inference follows visualize.py --target: N_MODES completions under the guide [actor, target], where actor is the
scene's certain_actor. Of those whose actor really does the target (performed_targets), the medoid is drawn: the one
with the least mean distance to the others, a distance being the mean over the generated frames and the objects of
the guide (the ball, the actor and the target; ball and actor for a dribble) of the gap between their positions.
If none follows, the first is drawn. pick records which one, how many followed and how it was selected.
At most RENDER_WORKERS jobs run at once, the others wait as queued; the model runs one batch at a time.
Videos and job records stay in --out.

Usage: python sim/service.py [--port 8793] [--trial 720] [--modes 20]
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


def render_job(pos: np.ndarray, poss: np.ndarray, text: str, out_path: str) -> None:
    """Runs in a worker process: matplotlib is not thread-safe."""
    from render import render

    render(pos, poss, Path(out_path), text=text)


def guide_text(actor: int, target: int) -> str:
    """As visualize.guide_text writes an action guide under the pitch."""
    return f"{actor} dribble" if target == actor else f"{actor} → {target}"


MEDOID_MAX = 200  # beyond this many followed completions, the medoid is taken among a seeded random subset


def medoid(future: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
    """Index of the completion of future (n, T, N, 2) with the least mean distance (m) to the others, and that distance.
    The distance of two completions is the mean over frames and objects of the gap between their positions."""
    n = len(future)
    if n <= 2:
        return 0, 0.0 if n == 1 else float(np.linalg.norm(future[0] - future[1], axis=-1).mean())
    pool = np.arange(n) if n <= MEDOID_MAX else np.sort(rng.choice(n, MEDOID_MAX, replace=False))
    sub = future[pool].astype(np.float64)
    mean_dist = np.array([np.linalg.norm(sub - sub[i], axis=-1).mean(axis=(1, 2)).sum() / (len(pool) - 1)
                          for i in range(len(pool))])  # a row at a time: memory grows with n, not n^2
    best = int(np.argmin(mean_dist))
    return int(pool[best]), float(mean_dist[best])


class Model:
    """The trained model of a trial and the test split it reads, loaded once."""

    def __init__(self, trial: int, n_modes: int):
        os.chdir(WHATIF)  # the repo reads saved/ and data/ relative to its root
        sys.path.insert(0, str(WHATIF))
        import torch
        from datatools.action_guide import performed_targets
        from datatools.config import POS_SCALE
        from datatools.dataset import heuristic_possessor
        from inference import load_dataset, load_model

        torch.set_num_threads(int(os.environ.get("SIM_THREADS", "2")))
        self.torch, self.performed_targets, self.heuristic_possessor = torch, performed_targets, heuristic_possessor
        self.pos_scale, self.n_modes, self.trial = POS_SCALE, n_modes, trial
        self.model, args, self.device = load_model(trial)
        if args.get("action") is not True:
            raise ValueError(f"trial {trial} is not action-guided")
        self.dataset = load_dataset(args, "test")
        self.lock = threading.Lock()

    def certain_actor(self, index: int) -> int:
        return int(self.dataset.actions[index, 2])

    def sample(self, index: int, actor: int, target: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
        """pos (T, 23, 2) in metres and poss (T,) of one completion of a test scene under the guide [actor, target]."""
        torch = self.torch
        feats, poss, obs_mask, _ = self.dataset[index]
        guide = torch.tensor([actor, target])
        with self.lock, torch.inference_mode():
            torch.manual_seed(seed)
            batch = [x[None].to(self.device).repeat_interleave(self.n_modes, dim=0) for x in (feats, poss, obs_mask, guide)]
            pred_pos, pred_poss = self.model.sample(*batch)
            pred_pos = pred_pos * self.pos_scale
            if not self.model.joint:
                pred_poss = self.heuristic_possessor(pred_pos)
            pos, poss = pred_pos.cpu().numpy(), pred_poss.cpu().numpy().astype(np.int8)  # (K, T, N, 2), (K, T)
        done = self.performed_targets(pos[None], poss[None], np.array([actor]), self.dataset.fps)[0]
        followed = np.flatnonzero(done == target)
        mode, spread = 0, None
        if len(followed):
            n_obs = int(self.dataset.obs_mask.sum())  # observed frames are kept, the same in every completion
            objects = sorted({0, actor, target})  # slot 0 is the ball; a dribble has target == actor
            best, spread = medoid(pos[followed, n_obs:][:, :, objects], np.random.default_rng(seed))
            mode = int(followed[best])
        pick = {"trial": self.trial, "mode": mode, "followed": bool(len(followed)), "n_followed": int(len(followed)),
                "n_modes": self.n_modes, "select": "medoid",
                "medoid_dist": None if spread is None else round(spread, 2)}
        return pos[mode], poss[mode], pick


class Jobs:
    def __init__(self, scenes: dict, model: Model, out: Path):
        self.scenes, self.model, self.out = scenes, model, out
        self.jobs, self.lock = {}, threading.Lock()
        self.slots = threading.Semaphore(RENDER_WORKERS)
        self.pool = ProcessPoolExecutor(RENDER_WORKERS, mp_context=multiprocessing.get_context("spawn"))

    def submit(self, scene_id: str, target: int, seed: int) -> str:
        job_id = uuid.uuid4().hex
        scene = self.scenes[scene_id]
        job = {"stage": "queued", "generator": "model", "scene_id": scene_id, "index": scene["index"],
               "actor": scene["actor"], "target": target, "seed": seed, "stage_ms": {}}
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
                pos, poss, pick = self.model.sample(job["index"], job["actor"], job["target"], job["seed"])
                t1 = time.perf_counter()
                self.set(job_id, stage="render", pick=pick, stage_ms={"infer": round(1000 * (t1 - t0))})
                text = guide_text(job["actor"], job["target"])
                self.pool.submit(render_job, pos, poss, text, str(self.out / f"{job_id}.mp4")).result(timeout=120)
                t2 = time.perf_counter()
            n_obs = int(self.model.dataset.obs_mask.sum())
            future = {"pos": pos[n_obs:].round(2).tolist(), "poss": poss[n_obs:].astype(int).tolist()}
            self.set(job_id, stage="done", future=future,
                     stage_ms={"infer": round(1000 * (t1 - t0)), "render": round(1000 * (t2 - t1))})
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
    parser.add_argument("--modes", type=int, default=20, help="Completions per pick; the medoid of those that follow is drawn.")
    parser.add_argument("--study", type=Path, default=ROOT / "static" / "data" / "study.json")
    parser.add_argument("--out", type=Path, default=ROOT / "sim" / "out")
    args = parser.parse_args()
    study, out = args.study.resolve(), args.out.resolve()  # before Model changes the working directory
    out.mkdir(parents=True, exist_ok=True)
    model = Model(args.trial, args.modes)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.jobs = Jobs(load_scenes(study, model), model, out)
    print(f"sim service on http://{args.host}:{args.port}: trial {args.trial} on {model.device}, {args.modes} modes, "
          f"{len(server.jobs.scenes)} scenes", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
