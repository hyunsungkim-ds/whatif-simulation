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
as the study's videos): held ahead of the possessor, straight and slowing down between two of them. Of those whose
actor really does the target (performed_targets) both as generated and as rebuilt, with the generated ball near the
players the possessor labels name at the release and the reception (ball_with_holder), the medoid is drawn: the one
with the least mean distance to the others, a distance being the mean over the generated frames and the objects of
the guide (the ball, the actor and the target; ball and actor for a dribble) of the gap between their positions.
If none is valid, the first is drawn and followed is false. pick records which one, how many followed, how many
of those are valid and how it was selected.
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


def render_job(xy: np.ndarray, poss: np.ndarray, text: str, out_path: str) -> None:
    """Runs in a worker process: matplotlib is not thread-safe."""
    from render import render

    render(xy, poss, Path(out_path), text=text)


def guide_text(actor: int, target: int) -> str:
    """As visualize.guide_text writes an action guide under the pitch."""
    return f"{actor} dribble" if target == actor else f"{actor} → {target}"


HANDOVER_QUANTILE = 99  # a generated gap beyond this percentile of the real test scenes' gaps is too far


def handover_gaps(xy: np.ndarray, poss: np.ndarray, actor: int, n_obs: int) -> dict | None:
    """Ball-to-possessor gaps (m) at the moments performed_target reads, by its own frame rules: release (the actor's
    last frame with the ball), receive (the next possessor's first frame, if any) and held (the median over the actor's
    generated frames with the ball). None if the actor is not the first possessor. xy (T, N, 2), poss (T,)."""
    gap = np.linalg.norm(xy[:, 0] - xy[np.arange(len(poss)), np.maximum(poss, 1)], axis=-1)
    start = n_obs - 1
    if poss[start] not in (0, actor):  # as performed_target: skip an observed possessor letting the ball go
        let_go = poss[start]
        while start < len(poss) and poss[start] == let_go:
            start += 1
    anchor = next((t for t in range(start, len(poss)) if poss[t] > 0), None)
    if anchor is None or poss[anchor] != actor:
        return None
    receive = next((t for t in range(anchor + 1, len(poss)) if poss[t] not in (0, actor)), None)
    release = max(t for t in range(anchor, receive or len(poss)) if poss[t] == actor)
    held = [t for t in range(max(anchor, n_obs), release + 1) if poss[t] == actor]
    return {"release": float(gap[release]), "receive": None if receive is None else float(gap[receive]),
            "held": float(np.median(gap[held])) if held else None}


def ball_with_holder(gaps: dict | None, target: int, actor: int, limits: dict) -> bool:
    """Whether the ball is where the possessor labels say: performed_target reads the labels alone, so a completion can
    count as a pass to the target while the ball is far from him. A pass is checked at its release and its reception
    (by the target or the opponent who cuts it out), a dribble over the actor's frames with the ball and at a
    reception if anyone takes it. limits are the HANDOVER_QUANTILE percentiles of the same gaps in real scenes."""
    if gaps is None:
        return False
    checks = ["receive"] + (["release"] if target != actor else ["held"])
    return all(gaps[k] is None or gaps[k] <= limits[k] for k in checks)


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
        self.ball_limits = self.real_handover_limits()

    def real_handover_limits(self) -> dict:
        """HANDOVER_QUANTILE percentile of each handover gap over the test scenes whose certain actor is the actor."""
        xy, poss = self.dataset.xy.numpy() * self.xy_scale, self.dataset.poss.numpy()
        actions = self.dataset.actions.numpy()
        found = {"release": [], "receive": [], "held": []}
        for i in np.flatnonzero((actions[:, 2] > 0) & (actions[:, 2] == actions[:, 0])):
            gaps = handover_gaps(xy[i], poss[i], int(actions[i, 2]), self.n_obs) or {}
            for k, v in gaps.items():
                if v is not None:
                    found[k].append(v)
        return {k: round(float(np.percentile(v, HANDOVER_QUANTILE)), 2) for k, v in found.items()}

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
        n_obs, actors = self.n_obs, np.array([actor])
        done = self.performed_targets(xy[None], poss[None], actors, self.dataset.fps)[0]
        done_shown = self.performed_targets(shown_xy[None], shown_poss[None], actors, self.dataset.fps)[0]
        followed = np.flatnonzero(done == target)
        valid = np.array(  # followed, with the model's ball where its possessors say, and still so once rebuilt
            [
                k
                for k in followed
                if done_shown[k] == target
                and ball_with_holder(handover_gaps(xy[k], poss[k], actor, n_obs), target, actor, self.ball_limits)
            ],
            dtype=int,
        )
        mode, spread = 0, None
        if len(valid):
            objects = sorted({0, actor, target})  # slot 0 is the ball; a dribble has target == actor
            best, spread = medoid(shown_xy[valid, n_obs:][:, :, objects], np.random.default_rng(seed))
            mode = int(valid[best])
        pick = {
            "trial": self.trial,
            "mode": mode,
            "followed": bool(len(valid)),
            "n_followed": int(len(followed)),
            "n_valid": int(len(valid)),
            "n_modes": self.n_modes,
            "select": "medoid",
            "medoid_dist": None if spread is None else round(spread, 2),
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
    parser.add_argument("--modes", type=int, default=50, help="Completions per pick; the medoid of those that follow is drawn.")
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
        f"{len(server.jobs.scenes)} scenes, ball limits {model.ball_limits} m",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
