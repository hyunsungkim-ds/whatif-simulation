"""How many completions per pick q3 needs: for every option of the q3 scenes, how often none of K completions
follows the pick (the page then shows one that does not), and how long K completions take to infer.

The service (sim/service.py) draws K completions under [certain_actor, target] and shows one that follows.
Here each option is sampled --reps times with MAX_K completions; the first K of them are a draw of K completions,
so one run scores every K in KS. Rendering does not depend on K and is not timed.

Usage (from userstudy_web/): CUDA_VISIBLE_DEVICES=1 python tools/bench_modes.py [--reps 10]

Output in userstudy_web/result/:
  bench_modes_raw.csv      a row per option and repetition: n_followed among the first K, for every K
  bench_modes_summary.csv  a row per option: mean follow rate, and the share of repetitions with none followed per K
  bench_modes_latency.csv  inference time per K (median over --timing_runs)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from whatif_path import whatif_dir  # noqa: E402

WHATIF = whatif_dir()
KS = (20, 50, 100)
MAX_K = max(KS)
N_OBS = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, default=720)
    parser.add_argument("--reps", type=int, default=10, help="Repetitions of MAX_K completions per option.")
    parser.add_argument("--timing_runs", type=int, default=5)
    parser.add_argument("--study", type=Path, default=ROOT / "static" / "data" / "study.json")
    parser.add_argument("--out", type=Path, default=ROOT / "result")
    args = parser.parse_args()
    study, out = args.study.resolve(), args.out.resolve()  # before the working directory changes
    out.mkdir(parents=True, exist_ok=True)

    os.chdir(WHATIF)  # the repo reads saved/ and data/ relative to its root
    sys.path.insert(0, str(WHATIF))
    import torch
    from datatools.action_guide import performed_targets
    from datatools.config import POS_SCALE
    from inference import load_dataset, load_model

    model, train_args, device = load_model(args.trial)
    dataset = load_dataset(train_args, "test")
    actions = pd.read_csv("data/custom/sportec/test_action.csv")
    scenes = json.loads(study.read_text(encoding="utf-8"))["q3"]

    def sample(index: int, actor: int, target: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """k completions of a test scene under [actor, target], as sim/service.py draws them."""
        feats, poss, obs_mask, _ = dataset[index]
        guide = torch.tensor([actor, target])
        with torch.inference_mode():
            torch.manual_seed(seed)
            batch = [x[None].to(device).repeat_interleave(k, dim=0) for x in (feats, poss, obs_mask, guide)]
            pred_pos, pred_poss = model.sample(*batch)
        return (pred_pos * POS_SCALE).cpu().numpy(), pred_poss.cpu().numpy()

    rows = []
    for scene in scenes:
        index, actor = int(scene["meta"]["scene"]), int(scene["actor"])
        true_target = int(actions.loc[index, "target"])
        pos_obs = dataset.pos[index, N_OBS - 1].numpy() * POS_SCALE
        for option in scene["options"]:
            target = int(option["slot"])
            kind = "real" if target == true_target else ("dribble" if target == actor else "other")
            dist = 0.0 if target == actor else float(np.linalg.norm(pos_obs[target] - pos_obs[actor]))
            for rep in range(args.reps):
                seed = 1_000_000 * index + 1_000 * target + rep
                pos, poss = sample(index, actor, target, MAX_K, seed)
                followed = performed_targets(pos[None], poss[None], np.array([actor]), dataset.fps)[0] == target
                row = dict(scene=index, actor=actor, target=target, kind=kind, dist=round(dist, 1), rep=rep, seed=seed)
                row |= {f"n_followed_{k}": int(followed[:k].sum()) for k in KS}
                rows.append(row)
            last = rows[-1]
            print(f"[{index}] {actor}->{target} {kind:7s} {dist:5.1f} m | "
                  + " ".join(f"K{k} {np.mean([r[f'n_followed_{k}'] == 0 for r in rows[-args.reps:]]):.0%}" for k in KS)
                  + " none followed", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "bench_modes_raw.csv", index=False)
    keys = ["scene", "actor", "target", "kind", "dist"]
    summary = raw.groupby(keys, sort=False).apply(
        lambda g: pd.Series(
            {"follow_rate": g[f"n_followed_{MAX_K}"].sum() / (MAX_K * len(g))}
            | {f"none_{k}": (g[f"n_followed_{k}"] == 0).mean() for k in KS}
        ),
        include_groups=False,
    ).reset_index()
    summary.round(3).to_csv(out / "bench_modes_summary.csv", index=False)

    timing = []
    first = scenes[0]
    index, actor = int(first["meta"]["scene"]), int(first["actor"])
    for k in KS:
        sample(index, actor, actor, k, 0)  # warm-up
        times = []
        for run in range(args.timing_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            sample(index, actor, actor, k, run)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        timing.append({"k": k, "device": str(device), "infer_ms_median": round(1000 * float(np.median(times)))})
    pd.DataFrame(timing).to_csv(out / "bench_modes_latency.csv", index=False)

    print()
    print(summary.groupby("kind")[["follow_rate"] + [f"none_{k}" for k in KS]].mean().round(3).to_string())
    print(f"overall none followed: " + ", ".join(f"K{k} {summary[f'none_{k}'].mean():.1%}" for k in KS))
    print(pd.DataFrame(timing).to_string(index=False))
    print(out)


if __name__ == "__main__":
    main()
