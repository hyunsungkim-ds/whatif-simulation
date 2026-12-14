#!/usr/bin/env python3
"""Small, dependency-free study server. Run from any working directory."""

import argparse
import base64
import datetime
import hashlib
import hmac
import json
import math
import mimetypes
import os
import re
import secrets
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import Request, urlopen

import study_admin

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
RESPONSES = Path(os.environ.get("RESPONSES_DIR") or ROOT / "responses").resolve()
MAX_BODY = 1024 * 1024
PID = re.compile(r"[A-Za-z0-9_-]{1,32}\Z")
LOG_LOCK = threading.Lock()
ACCOUNTS = RESPONSES / "accounts.json"
STATES = RESPONSES / "state"
SECRET = RESPONSES / ".secret"
ACCOUNT_LOCK = threading.Lock()
# Admin login. Override with ADMIN_ID / ADMIN_PASSWORD before a real study: the default is public.
ADMIN_ID = os.environ.get("ADMIN_ID", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "1234")
ADMIN_HOURS = 12
PASSWORD = re.compile(r"[0-9]{4}\Z")
MAX_FAILURES, LOCK_SECONDS = 5, 300
FAILURES = {}
# Generation service of the pick-the-receiver task (sim/service.py); unset, its endpoints answer 502.
SIM_URL = os.environ.get("SIM_URL", "").rstrip("/")
JOB_ID = re.compile(r"[0-9a-f]{32}\Z")
JOB_OWNERS = {}  # job_id -> (pid, scene_id, target) until the finished job is logged
JOB_LOCK = threading.Lock()
# Answers of the two quizzes (sim/build_quiz.py), handed out only after the participant submitted the task.
QUIZ_KEY = ROOT / "data" / "quiz_key.json"
QUIZ_TASKS = ("select", "success")


def submitted_tasks(pid):
    """Tasks with a task_submit record in the participant's log."""
    tasks = set()
    try:
        with LOG_LOCK, (RESPONSES / f"{pid}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and record.get("type") == "task_submit":
                    tasks.add(record.get("task"))
    except OSError:
        pass
    return tasks


def sim_request(path, payload=None, timeout=10):
    """Body and content type of a request to the generation service."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        SIM_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if data is None else "POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return response.read(16 * MAX_BODY), response.headers.get("Content-Type", "")


def log_generation(job_id, owner, job):
    """Keep a finished generation in responses/<pid>.generations.jsonl: the model is stochastic, so the clip a
    participant rated cannot be drawn again from the pick alone."""
    pid, scene_id, target = owner
    record = {
        "generation_id": job_id,
        "pid": pid,
        "scene_id": scene_id,
        "target": target,
        "actor": job.get("actor"),
        "seed": job.get("seed"),
        "generator": job.get("generator"),
        "pick": job.get("pick"),
        "stage_ms": job.get("stage_ms"),
        "future": job.get("future"),
        "t_server": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with LOG_LOCK:
        RESPONSES.mkdir(exist_ok=True)
        with (RESPONSES / f"{pid}.generations.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def server_secret():
    try:
        return bytes.fromhex(SECRET.read_text().strip())
    except (OSError, ValueError):
        RESPONSES.mkdir(exist_ok=True)
        value = secrets.token_bytes(32)
        SECRET.write_text(value.hex())
        SECRET.chmod(0o600)
        return value


def sign(message):
    return hmac.new(server_secret(), message.encode("utf-8"), hashlib.sha256).hexdigest()[:40]


def participant_token(pid):
    return f"{pid}.{sign('pid:' + pid)}"


def valid_participant(pid, token):
    return isinstance(token, str) and hmac.compare_digest(token, participant_token(pid))


def admin_token():
    expires = int(time.time()) + ADMIN_HOURS * 3600
    return f"admin.{expires}.{sign(f'admin:{expires}')}"


def valid_admin(header):
    token = (header or "").removeprefix("Bearer ").strip()
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "admin" or not parts[1].isdigit() or int(parts[1]) < time.time():
        return False
    return hmac.compare_digest(parts[2], sign(f"admin:{parts[1]}"))


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000).hex()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{secrets.token_hex(4)}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def read_json(path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def throttled(key):
    count, until = FAILURES.get(key, (0, 0))
    return count >= MAX_FAILURES and until > time.time()


def failed(key):
    count, until = FAILURES.get(key, (0, 0))
    count = 1 if until and until <= time.time() else count + 1
    FAILURES[key] = (count, time.time() + LOCK_SECONDS)


def prompt_hash(prompt):
    value = 2166136261
    for byte in prompt.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def valid_clip(clip, player_count):
    if not isinstance(clip, dict):
        return False
    xy, ball = clip.get("xy"), clip.get("ball")
    if not isinstance(xy, list) or len(xy) != 40 or not isinstance(ball, list) or len(xy) != len(ball):
        return False
    for rows, width in ((xy, player_count * 2), (ball, 2)):
        if any(
            not isinstance(row, list)
            or len(row) != width
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
            for row in rows
        ):
            return False
    owner = clip.get("owner")
    return owner is None or (
        isinstance(owner, list)
        and len(owner) == len(xy)
        and all(type(v) is int and -1 <= v < player_count for v in owner)
    )


def nested_clip(clip):
    """Flat rows [x0, y0, x1, y1, ...] -> [frame][player][x, y] for the generator."""
    out = {"xy": [[row[i : i + 2] for i in range(0, len(row), 2)] for row in clip["xy"]], "ball": clip["ball"]}
    if clip.get("owner") is not None:
        out["owner"] = clip["owner"]
    return out


def flat_clip(clip):
    """Accept a generator future in nested [frame][player][x, y] or flat form; return flat."""
    if not isinstance(clip, dict):
        return clip
    xy = clip.get("xy")
    if isinstance(xy, list) and xy and isinstance(xy[0], list) and xy[0] and isinstance(xy[0][0], list):
        if all(isinstance(frame, list) and all(isinstance(p, list) and len(p) == 2 for p in frame) for frame in xy):
            clip = {**clip, "xy": [[v for point in frame for v in point] for frame in xy]}
    return clip


class Handler(BaseHTTPRequestHandler):
    def json_response(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def login(self, payload):
        user, password = payload.get("id"), payload.get("password")
        user = user.strip() if isinstance(user, str) else ""
        if (
            not 1 <= len(user) <= 40
            or any(ord(ch) < 32 for ch in user)
            or not isinstance(password, str)
            or not 1 <= len(password) <= 64
            or any(ord(ch) < 32 for ch in password)
            or (user != ADMIN_ID and not PASSWORD.fullmatch(password))  # participants: 4 digits
        ):
            self.json_response(400, {"error": "invalid"})
            return
        if throttled(user):
            self.json_response(429, {"error": "locked"})
            return
        if user == ADMIN_ID:
            if hmac.compare_digest(password, ADMIN_PASSWORD):
                FAILURES.pop(user, None)
                self.json_response(200, {"role": "admin", "token": admin_token()})
            else:
                failed(user)
                self.json_response(401, {"error": "wrong_password"})
            return
        with ACCOUNT_LOCK:
            accounts = read_json(ACCOUNTS, {})
            account = accounts.get(user)
            created = account is None
            if created:
                used = {a["pid"] for a in accounts.values()}
                pid = None
                while pid is None or pid in used or (RESPONSES / f"{pid}.jsonl").exists():
                    pid = "p" + "".join(secrets.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(11))
                salt = secrets.token_bytes(16)
                account = {
                    "pid": pid,
                    "salt": salt.hex(),
                    "hash": password_hash(password, salt),
                    "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                accounts[user] = account
                try:
                    write_json(ACCOUNTS, accounts)
                    ACCOUNTS.chmod(0o600)
                except OSError:
                    self.json_response(500, {"error": "Could not save account"})
                    return
            elif not hmac.compare_digest(account["hash"], password_hash(password, bytes.fromhex(account["salt"]))):
                failed(user)
                self.json_response(401, {"error": "wrong_password"})
                return
        FAILURES.pop(user, None)
        saved = read_json(STATES / f"{account['pid']}.json", None)
        self.json_response(
            200,
            {
                "role": "participant",
                "pid": account["pid"],
                "token": participant_token(account["pid"]),
                "created": created,
                "state": saved,
            },
        )

    def cond_generate(self, pid, payload):
        scene = self.server.scenes.get(payload.get("scene_id")) if isinstance(payload.get("scene_id"), str) else None
        if scene is None or scene.get("kind") != "video":
            self.json_response(404, {"error": "Unknown scene"})
            return
        target = payload.get("target")
        if isinstance(target, bool) or target not in {option["slot"] for option in scene["options"]}:
            self.json_response(400, {"error": "Invalid target"})
            return
        if not SIM_URL:
            self.json_response(502, {"error": "Generator is not configured"})
            return
        try:
            body, _ = sim_request("/generate", {"scene_id": scene["id"], "target": target})
            job_id = json.loads(body)["job_id"]
            if not JOB_ID.fullmatch(job_id):
                raise ValueError("Invalid job id")
        except Exception as error:
            print(f"Generator failed: {type(error).__name__}: {error}", flush=True)
            self.json_response(502, {"error": "Generator request failed"})
            return
        with JOB_LOCK:
            JOB_OWNERS[job_id] = (pid, scene["id"], target)
        self.json_response(200, {"job_id": job_id})

    def quiz_answers(self, pid, payload):
        task = payload.get("task")
        if task not in QUIZ_TASKS or task not in self.server.study:
            self.json_response(404, {"error": "Unknown quiz"})
            return
        if task not in submitted_tasks(pid):
            self.json_response(403, {"error": "Submit the task first"})
            return
        answers = {}
        try:
            for scene in self.server.study[task]:
                if scene.get("tutorial"):
                    continue
                answer = dict(self.server.quiz_key[scene["id"]])
                image = (ROOT / answer.pop("image")).read_bytes()
                answer["image"] = "data:image/png;base64," + base64.b64encode(image).decode()
                answers[scene["id"]] = answer
        except (KeyError, OSError) as error:
            print(f"Quiz key incomplete: {type(error).__name__}: {error}", flush=True)
            self.json_response(500, {"error": "Answers unavailable"})
            return
        self.json_response(200, {"task": task, "answers": answers})

    def cond_job(self, job_id):
        if not JOB_ID.fullmatch(job_id) or not SIM_URL:
            self.json_response(404, {"error": "Unknown job"})
            return
        try:
            body, _ = sim_request(f"/job/{job_id}")
            job = json.loads(body)
        except Exception as error:
            print(f"Generator failed: {type(error).__name__}: {error}", flush=True)
            self.json_response(502, {"error": "Generator request failed"})
            return
        if job.get("stage") in ("done", "error"):
            with JOB_LOCK:
                owner = JOB_OWNERS.pop(job_id, None)
            if owner is not None and job["stage"] == "done":
                try:
                    log_generation(job_id, owner, job)
                except (OSError, ValueError) as error:
                    print(f"Could not save generation: {error}", flush=True)
        reply = {k: job[k] for k in ("stage", "generator", "stage_ms", "error") if k in job}
        if isinstance(job.get("pick"), dict) and "followed" in job["pick"]:
            reply["followed"] = bool(job["pick"]["followed"])  # False: none of the completions followed the pick
        self.json_response(200, reply)

    def cond_video(self, job_id):
        if not JOB_ID.fullmatch(job_id) or not SIM_URL:
            self.send_error(404)
            return
        try:
            body, content_type = sim_request(f"/video/{job_id}")
            if content_type != "video/mp4":
                raise ValueError(content_type)
        except Exception:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/health":
            self.json_response(200, {"ok": True})
            return
        if path in ("/api/admin/summary", "/api/admin/export"):
            if not valid_admin(self.headers.get("Authorization")):
                self.json_response(401, {"error": "Admin login required"})
                return
            if path == "/api/admin/summary":
                self.json_response(200, study_admin.summary(RESPONSES, ACCOUNTS, self.server.study))
                return
            body = study_admin.export(RESPONSES, ACCOUNTS, self.server.study)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            self.send_header("Content-Disposition", f'attachment; filename="soccer_study_{stamp}.xlsx"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/cond/job":
            self.cond_job(parse_qs(urlsplit(self.path).query).get("id", [""])[0])
            return
        if path.startswith("/api/cond/video/"):
            self.cond_video(path.rsplit("/", 1)[1])
            return
        if path.startswith("/api/"):
            self.json_response(404, {"error": "Unknown API"})
            return
        try:
            requested = unquote(path, errors="strict")
            target = (STATIC / requested.lstrip("/")).resolve()
            if not target.is_relative_to(STATIC.resolve()):
                raise ValueError("Invalid path")
            if target.is_dir():
                target = (target / "index.html").resolve()
            if not target.is_relative_to(STATIC.resolve()):
                raise ValueError("Invalid path")
            if not target.is_file():
                self.send_error(404)
                return
            body = target.read_bytes()
        except (ValueError, OSError, UnicodeError):
            self.send_error(404)
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix == ".js":
            content_type = "text/javascript"
        self.send_response(200)
        self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/log", "/api/generate", "/api/cond/generate", "/api/login", "/api/state", "/api/quiz/answers"):
            self.json_response(404, {"error": "Unknown API"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY or self.headers.get("Transfer-Encoding"):
                self.json_response(413 if length > MAX_BODY else 400, {"error": "Invalid body length"})
                return
            payload = json.loads(
                self.rfile.read(length), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))
            )
            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object")
            json.dumps(payload, allow_nan=False)
        except (ValueError, UnicodeError):
            self.json_response(400, {"error": "Invalid JSON body"})
            return
        if path == "/api/login":
            self.login(payload)
            return
        pid = payload.get("pid")
        if not isinstance(pid, str) or not PID.fullmatch(pid):
            self.json_response(400, {"error": "Invalid participant ID"})
            return
        if path == "/api/state":
            if not valid_participant(pid, payload.get("token")) or not isinstance(payload.get("state"), dict):
                self.json_response(403, {"error": "Invalid session"})
                return
            try:
                with LOG_LOCK:
                    write_json(
                        STATES / f"{pid}.json",
                        {
                            "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "state": payload["state"],
                        },
                    )
            except (OSError, ValueError):
                self.json_response(500, {"error": "Could not save state"})
                return
            self.json_response(200, {"ok": True})
            return
        if path == "/api/log":
            payload["t_server"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            try:
                with LOG_LOCK:
                    RESPONSES.mkdir(exist_ok=True)
                    with (RESPONSES / f"{pid}.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            except OSError:
                self.json_response(500, {"error": "Could not save response"})
                return
            self.json_response(200, {"ok": True})
            return
        if path == "/api/cond/generate":
            self.cond_generate(pid, payload)
            return
        if path == "/api/quiz/answers":
            self.quiz_answers(pid, payload)
            return
        scene = self.server.scenes.get(payload.get("scene_id")) if isinstance(payload.get("scene_id"), str) else None
        if scene is None or "mock_pool" not in scene:
            self.json_response(404, {"error": "Unknown scene"})
            return
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            self.json_response(400, {"error": "Prompt is required"})
            return
        remote = os.environ.get("GENERATOR_URL")
        if remote:
            body = json.dumps(
                {
                    "scene_id": scene["id"],
                    "prompt": prompt,
                    "fps": 10,
                    "future_frames": 40,
                    "players": scene["players"],
                    "past": nested_clip(scene["past"]),
                },
                ensure_ascii=False,
            ).encode("utf-8")
            try:
                request = Request(remote, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request, timeout=120) as response:
                    result = json.loads(response.read(MAX_BODY + 1))
                future = flat_clip(result.get("future")) if isinstance(result, dict) else None
                if not valid_clip(future, len(scene["players"])):
                    raise ValueError("Invalid future clip")
            except Exception as error:
                print(f"Generator failed: {type(error).__name__}: {error}", flush=True)
                self.json_response(502, {"error": "Generator request failed"})
                return
            generator, extra = "remote", {k: v for k, v in result.items() if k != "future"}
        else:
            pool = scene["mock_pool"]
            future = pool[prompt_hash(prompt) % len(pool)]
            time.sleep(1.2)
            generator, extra = "mock", {}
        # Keep every generated clip: a remote model is stochastic, so the rated
        # trajectory cannot be reproduced from the prompt alone.
        generation_id = uuid.uuid4().hex
        record = {
            "generation_id": generation_id,
            "pid": pid,
            "scene_id": scene["id"],
            "prompt": prompt,
            "generator": generator,
            "future": future,
            "extra": extra,
            "t_server": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        try:
            with LOG_LOCK:
                RESPONSES.mkdir(exist_ok=True)
                with (RESPONSES / f"{pid}.generations.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        except (OSError, ValueError):
            self.json_response(500, {"error": "Could not save generation"})
            return
        self.json_response(200, {"future": future, "generator": generator, "generation_id": generation_id})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with (STATIC / "data" / "study.json").open(encoding="utf-8") as stream:
        study = json.load(stream)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.scenes = {scene["id"]: scene for scene in study["q3"]}
    server.study = study
    server.quiz_key = read_json(QUIZ_KEY, {})
    RESPONSES.mkdir(exist_ok=True)
    print(f"Open http://localhost:{args.port}/", flush=True)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            lan_ip = probe.getsockname()[0]
        print(f"LAN  http://{lan_ip}:{args.port}/", flush=True)
    except OSError:
        try:
            for ip in sorted(set(socket.gethostbyname_ex(socket.gethostname())[2])):
                print(f"LAN  http://{ip}:{args.port}/", flush=True)
        except OSError:
            print("LAN address unavailable; use this machine's network address.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
