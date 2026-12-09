"""Read responses/ and build the admin summary and the Excel export (stdlib only)."""

import json
import statistics
from pathlib import Path

import xlsx

TASKS = ("q1", "q2", "q3")
TASK_NAMES = {"q1": "실제 장면 맞추기 1", "q2": "실제 장면 맞추기 2", "q3": "선택 결과 시뮬레이션"}
SOURCE_COLUMNS = {"q1": ("정답", "527", "577"), "q2": ("정답", "527 최소", "527 무작위 1", "527 무작위 2")}
ANSWER_KEY = Path(__file__).resolve().parent / "data" / "answer_key.json"
RATINGS = ("follow", "realism", "useful")
RATING_NAMES = {
    "follow": "고른 대로 움직였다",
    "realism": "실제 경기에서 나올 법하다",
    "useful": "경기 분석에 쓸 만하다",
}


def source_ranks(task, key, record):
    ranks = record.get("ranks") or {cid: i for i, cid in enumerate(record.get("ranking", []), 1)}
    by_source = {info["source"]: ranks.get(cid) for cid, info in key.items()}
    if task == "q1":
        values = [by_source.get(source) for source in ("true", "527", "577")]
    else:
        random_ids = sorted(
            (cid for cid, info in key.items() if info["source"] == "527_rand"),
            key=lambda cid: (key[cid].get("sade") is None, key[cid].get("sade"), cid),
        )
        values = [by_source.get("true"), by_source.get("527_min")] + [ranks.get(cid) for cid in random_ids]
    return dict(zip(SOURCE_COLUMNS[task], values))


def seconds(ms):
    return round(ms / 1000, 1) if isinstance(ms, (int, float)) else None


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.fmean(values), 2) if values else None


def share(flags):
    flags = list(flags)
    return round(100 * sum(flags) / len(flags), 1) if flags else None


def load(responses, accounts_file):
    """Return {pid: {"id", "records"}} from responses/<pid>.jsonl files."""
    names = {}
    try:
        for account_id, account in json.loads(Path(accounts_file).read_text(encoding="utf-8")).items():
            names[account["pid"]] = account_id
    except (OSError, ValueError, KeyError, TypeError):
        pass
    people = {}
    for path in sorted(Path(responses).glob("*.jsonl")):
        if path.name.endswith(".generations.jsonl"):
            continue
        records = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
        if not records:
            continue
        pid = path.stem
        named = next((r.get("name") for r in records if r.get("name")), None)
        people[pid] = {"id": names.get(pid) or named or pid, "records": records}
    return people


def item_number(record):
    if isinstance(record.get("item_number"), int):
        return record["item_number"]
    order = (record.get("study_order") or {}).get(record.get("task")) or []
    return order.index(record.get("scene_id")) + 1 if record.get("scene_id") in order else None


def is_submission(record):
    return record.get("task") in TASKS and record.get("type", "submit") == "submit"


def latest_submissions(records):
    """{(task, scene_id): last submission record} plus submission counts."""
    # Scene records in a confirmed task batch supersede legacy per-scene revisions.
    final_ids = {
        f"{record['record_id']}:{scene_id}"
        for record in records if record.get("type") == "task_submit" and record.get("record_id")
        for scene_id in record.get("scene_ids", [])
    }

    def priority(record):
        return (record.get("record_id") in final_ids, record.get("revision") or 0, record.get("t_client") or "")

    latest, counts = {}, {}
    for record in records:
        if not is_submission(record):
            continue
        key = (record["task"], record.get("scene_id"))
        counts[key] = counts.get(key, 0) + 1
        previous = latest.get(key)
        if previous is None or priority(record) >= priority(previous):
            latest[key] = record
    return latest, counts


def item_times(records):
    """Largest accumulated item time seen in submit, visit or exit records."""
    times = {}

    def keep(task, scene_id, value):
        if task in TASKS and isinstance(value, (int, float)):
            times[(task, scene_id)] = max(times.get((task, scene_id), 0), value)

    for record in records:
        if record.get("type") in ("submit", "visit", None) and record.get("task") in TASKS:
            keep(record["task"], record.get("scene_id"), record.get("t_item_ms"))
        if record.get("task") == "exit" or record.get("type") == "exit":
            for task, scenes in (record.get("item_times") or {}).items():
                for scene_id, value in (scenes or {}).items():
                    keep(task, scene_id, value)
    return times


def ranking_text(record):
    order = record.get("display_order") or []
    ranking = record.get("ranking") or []
    letters = {cid: chr(65 + i) for i, cid in enumerate(order)}
    return " · ".join(
        [f"{i}위 {letters.get(cid, cid)}" for i, cid in enumerate(ranking, 1)]
        + [f"확신 {record.get('confidence', '?')}"]
    )


def targets_text(record):
    return " → ".join(str(slot) for slot in record.get("targets") or [])


def answer_text(record):
    task = record.get("task")
    if task in SOURCE_COLUMNS:
        return ranking_text(record)
    ratings = record.get("ratings") or {}
    return f"선택 {targets_text(record) or '—'} · 평가 " + " · ".join(str(ratings.get(k, "")) for k in RATINGS)


def build(people, study, answer_key_path=None):
    """Return (participants, sheets dict of rows, stats) for the admin page and Excel."""
    participants, q3_rows, raw_rows = [], [], []
    rank_rows = {task: [] for task in SOURCE_COLUMNS}
    try:
        key = json.loads(Path(answer_key_path or ANSWER_KEY).read_text(encoding="utf-8"))
    except FileNotFoundError:
        key = {}
    per_scene = {task: {} for task in TASKS}
    task_sizes = {task: len(study.get(task, [])) for task in TASKS}
    for pid, person in people.items():
        records = person["records"]
        latest, counts = latest_submissions(records)
        times = item_times(records)
        consent = next((r for r in records if r.get("task") == "consent"), None)
        stamps = sorted(r.get("t_server") or r.get("t_client") or "" for r in records)
        done = {task: sum(1 for (t, _) in latest if t == task) for task in TASKS}
        participants.append(
            {
                "id": person["id"],
                "pid": pid,
                "consent": (consent or {}).get("agreed_at"),
                "first": stamps[0] if stamps else None,
                "last": stamps[-1] if stamps else None,
                "complete": all(done[t] >= task_sizes[t] for t in TASKS),
                "done": done,
                "total_s": seconds(sum(times.values())),
            }
        )
        for record in records:
            if is_submission(record):
                raw_rows.append(
                    [
                        person["id"],
                        TASK_NAMES[record["task"]],
                        item_number(record),
                        record.get("scene_id"),
                        record.get("revision"),
                        seconds(record.get("t_item_ms")),
                        record.get("t_client"),
                        answer_text(record),
                    ]
                )
        for (task, scene_id), record in sorted(
            latest.items(), key=lambda kv: (TASKS.index(kv[0][0]), item_number(kv[1]) or 0)
        ):
            base = [
                person["id"],
                item_number(record),
                scene_id,
                counts[(task, scene_id)],
                seconds(times.get((task, scene_id), record.get("t_item_ms"))),
            ]
            stats = per_scene[task].setdefault(scene_id, [])
            if task in SOURCE_COLUMNS:
                ranks = source_ranks(task, key.get(scene_id, {}), record)
                rank_rows[task].append(
                    base + [ranks.get(col) or "?" for col in SOURCE_COLUMNS[task]] + [record.get("confidence")]
                )
                stats.append(ranks)
            else:
                generations = [g for g in record.get("generations") or [] if isinstance(g, dict)]
                last = next((g for g in reversed(generations) if g.get("ok")), {})
                ratings = record.get("ratings") or {}
                q3_rows.append(
                    base
                    + [targets_text(record), len(generations), last.get("generation_id")]
                    + [ratings.get(k) for k in RATINGS]
                )
                stats.append(ratings)
    participants.sort(key=lambda p: p["first"] or "")

    summary_rows = [["과제", "장면", "응답 수", "지표", "값"]]
    stats_json = {task: [] for task in TASKS}
    for task in TASKS:
        for scene in study.get(task, []):
            items = per_scene[task].get(scene["id"], [])
            if task in SOURCE_COLUMNS:
                metrics = {f"{col} 평균 순위": mean(r.get(col) for r in items) for col in SOURCE_COLUMNS[task]}
                metrics["정답을 1위로 고른 비율(%)"] = share(r["정답"] == 1 for r in items if r.get("정답"))
                if items and not key.get(scene["id"]):
                    metrics = dict.fromkeys(metrics, "?")
            else:
                metrics = {f"{RATING_NAMES[k]} 평균(1-7)": mean(r.get(k) for r in items) for k in RATINGS}
            stats_json[task].append({"scene_id": scene["id"], "n": len(items), "metrics": metrics})
            for name, value in metrics.items():
                summary_rows.append([TASK_NAMES[task], scene["id"], len(items), name, value])

    head = ["참가자", "장면 번호", "scene_id", "제출 횟수", "걸린 시간(초)"]
    sheets = [
        ("요약", summary_rows),
        (
            "참가자",
            [
                ["참가자", "pid", "동의 시각", "첫 기록", "마지막 기록", "모든 장면 제출"]
                + [f"{TASK_NAMES[t]} 완료(/{task_sizes[t]})" for t in TASKS]
                + ["총 시간(초)"]
            ]
            + [
                [p["id"], p["pid"], p["consent"], p["first"], p["last"], "예" if p["complete"] else "아니오"]
                + [p["done"][t] for t in TASKS]
                + [p["total_s"]]
                for p in participants
            ],
        ),
        *(
            (task.upper(), [head + list(columns) + ["확신"]] + rank_rows[task])
            for task, columns in SOURCE_COLUMNS.items()
        ),
        ("Q3", [head + ["선택한 선수", "생성 횟수", "generation_id"] + [RATING_NAMES[k] for k in RATINGS]] + q3_rows),
        (
            "전체 제출 기록",
            [["참가자", "과제", "장면 번호", "scene_id", "revision", "걸린 시간(초)", "제출 시각", "응답"]] + raw_rows,
        ),
    ]
    return participants, sheets, stats_json


def summary(responses, accounts_file, study, answer_key_path=None):
    participants, _, stats = build(load(responses, accounts_file), study, answer_key_path)
    return {"participants": participants, "stats": stats, "sizes": {task: len(study.get(task, [])) for task in TASKS}}


def export(responses, accounts_file, study, answer_key_path=None):
    _, sheets, _ = build(load(responses, accounts_file), study, answer_key_path)
    return xlsx.workbook(sheets)
