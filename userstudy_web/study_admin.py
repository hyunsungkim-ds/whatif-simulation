"""Read responses/ and build the admin summary and the Excel export (stdlib only)."""

import json
import statistics
from pathlib import Path

import xlsx

QUIZZES = ("select", "success")
QUIZ_SHEETS = ("Q1 패스 선택", "Q2 패스 성공")
RANK_SHEETS = {"q1": "Q3 실제 장면 1", "q2": "Q4 실제 장면 2"}  # numbered as in the repo README
TASKS = (*QUIZZES, "q1", "q2", "q3")
TASK_NAMES = {
    "select": "패스 선택 예측",
    "success": "패스 성공 예측",
    "q1": "실제 장면 맞추기 1",
    "q2": "실제 장면 맞추기 2",
    "q3": "선택 결과 시뮬레이션",
    "survey": "최종 설문",
}
SOURCE_COLUMNS = {"q1": ("정답", "527", "577"), "q2": ("정답", "527 최소", "527 무작위 1", "527 무작위 2")}
ANSWER_KEY = Path(__file__).resolve().parent / "data" / "answer_key.json"
QUIZ_KEY = ANSWER_KEY.with_name("quiz_key.json")
# Q5 since 12-13: three picks per scene, two 1-5 answers about the latest result of each (record field "choices").
# Records before that rated the scene once on follow, realism and useful (1-7 before 12-11, 1-5 after).
RATINGS = ("follow", "realism")
OLD_RATINGS = ("follow", "realism", "useful")
RATING_SCALE = 5
RATING_NAMES = {"follow": "지시 이행", "realism": "현실감"}
# The final survey after Q5: three required 1-5 ratings, then four required free-text answers (since 12-14;
# the earlier version with useful/trust/variety/wait was never submitted in the study).
SURVEY_RATINGS = ("ease", "waitTime", "helpful")
SURVEY_TEXTS = ("strengths", "variation", "awkward", "improve")
SURVEY_NAMES = {
    "ease": "이해 쉬움",
    "waitTime": "대기 시간",
    "helpful": "평가에 도움",
    "strengths": "유용한 점",
    "variation": "결과가 매번 다른 점",
    "awkward": "어색한 부분",
    "improve": "개선할 점",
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


def pick_text(pick):
    ratings = pick.get("ratings") or {}
    player = f"{pick.get('target')}{' 드리블' if pick.get('dribble') else ''}"
    return f"{player} (" + "·".join(str(ratings.get(k, "-")) for k in RATINGS) + ")"


def answer_text(record):
    task = record.get("task")
    if task == "select":
        return f"파랑 {record.get('choice')}"
    if task == "success":
        return "성공" if record.get("success") else "실패"
    if task in SOURCE_COLUMNS:
        return ranking_text(record)
    if task == "survey":
        ratings = record.get("ratings") or {}
        return "평가 " + " · ".join(str(ratings.get(k, "")) for k in SURVEY_RATINGS)
    if "choices" in record:
        return "선택 " + " · ".join(pick_text(pick) for pick in record["choices"] if isinstance(pick, dict))
    ratings = record.get("ratings") or {}
    return f"선택 {targets_text(record) or '—'} · 평가 " + " · ".join(str(ratings.get(k, "")) for k in OLD_RATINGS)


def latest_survey(records):
    surveys = [r for r in records if r.get("task") == "survey" and r.get("type") == "submit"]
    return max(surveys, key=lambda r: r.get("t_client") or "", default=None)


def problems(study, task):
    return [scene for scene in study.get(task, []) if not scene.get("tutorial")]


def quiz_batch(records, task, ids):
    """Only score item records belonging to the last confirmed batch."""
    batch, marker = {}, None
    for record in reversed(records):
        if record.get("task") != task:
            continue
        if record.get("type") == "task_submit":
            if marker is None:
                marker = record
            elif not marker.get("record_id"):
                break
            continue
        if marker is None or record.get("type") != "submit":
            continue
        sid = record.get("scene_id")
        if sid not in ids or sid in batch:
            continue
        if marker.get("record_id") and record.get("record_id") != f"{marker['record_id']}:{sid}":
            continue
        batch[sid] = record
    if not marker or not ids or len(batch) != len(ids) or set(marker.get("scene_ids", ids)) != set(ids):
        return {}, {}
    if task == "success":
        ranks = marker.get("ranks") or {}
        if {ranks.get(sid) for sid in ids} != set(range(1, len(ids) + 1)):
            return {}, {}
    return batch, marker


def score_quiz(task, ids, batch, ranks, key):
    points, model_ranks = {}, {}
    weight = concordant = 0
    for i, sid in enumerate(ids):
        answer, record = key[sid], batch[sid]
        if task == "select":
            actual = answer["probs"][str(answer["receiver"])]
            chosen = answer["probs"].get(str(record["choice"]), 0)
            ratio = chosen / actual if actual > 0 else float(chosen > 0)
            points[sid] = 20 if record["choice"] == answer["receiver"] else min(1, ratio) * 20
        else:
            points[sid] = 10 if record["success"] == answer["success"] else 0
            model_ranks[sid] = 1 + sum(key[other]["prob"] > answer["prob"] for other in ids)
            for other in ids[i + 1:]:
                diff = answer["prob"] - key[other]["prob"]
                weight += abs(diff)
                if diff * (ranks[other] - ranks[sid]) > 0:
                    concordant += abs(diff)
    rank_score = concordant / weight if weight else 1
    total = sum(points.values()) + (50 * rank_score if task == "success" else 0)
    return points, model_ranks, rank_score, total


def build(people, study, answer_key_path=None, quiz_key_path=None):
    """Return (participants, sheets dict of rows, stats) for the admin page and Excel."""
    participants, q3_rows, raw_rows, survey_rows, surveys = [], [], [], [], []
    rank_rows = {task: [] for task in SOURCE_COLUMNS}
    try:
        key = json.loads(Path(answer_key_path or ANSWER_KEY).read_text(encoding="utf-8"))
    except FileNotFoundError:
        key = {}
    quiz_key = json.loads(Path(quiz_key_path or QUIZ_KEY).read_text(encoding="utf-8"))
    quiz_rows = {task: [] for task in QUIZZES}
    per_scene = {task: {} for task in TASKS}
    task_sizes = {task: len(problems(study, task)) for task in TASKS}
    for pid, person in people.items():
        records = person["records"]
        latest, counts = latest_submissions(records)
        times = item_times(records)
        consent = next((r for r in records if r.get("task") == "consent"), None)
        stamps = sorted(r.get("t_server") or r.get("t_client") or "" for r in records)
        done = {task: sum(1 for (t, _) in latest if t == task) for task in TASKS}
        survey = latest_survey(records)
        if survey:
            surveys.append(survey)
            text = survey.get("text") or {}
            survey_rows.append(
                [person["id"], pid, survey.get("t_client")]
                + [(survey.get("ratings") or {}).get(k) if k in SURVEY_RATINGS else text.get(k) for k in SURVEY_NAMES]
            )
        for task in QUIZZES:
            ids = [scene["id"] for scene in problems(study, task)]
            batch, marker = quiz_batch(records, task, ids)
            done[task] = len(batch)
            if not batch:
                continue
            ranks = marker.get("ranks", {})
            points, model_ranks, rank_score, total = score_quiz(task, ids, batch, ranks, quiz_key)
            for number, sid in enumerate(ids, 1):
                actual, record = quiz_key[sid], batch[sid]
                row = [pid, person["id"], number]
                metrics = {"점수": points[sid], "과제 총점": total}
                if task == "select":
                    choice, receiver = record["choice"], actual["receiver"]
                    row += [choice, receiver, actual["probs"].get(str(choice), 0),
                            actual["probs"][str(receiver)], points[sid], total]
                else:
                    row += [record["success"], actual["success"], record["success"] == actual["success"],
                            ranks[sid], actual["prob"], model_ranks[sid], points[sid], rank_score, total]
                    metrics["순위 점수(50점)"] = 50 * rank_score
                quiz_rows[task].append(row)
                per_scene[task].setdefault(sid, []).append(metrics)
        participants.append(
            {
                "id": person["id"],
                "pid": pid,
                "consent": (consent or {}).get("agreed_at"),
                "first": stamps[0] if stamps else None,
                "last": stamps[-1] if stamps else None,
                "complete": all(done[t] >= task_sizes[t] for t in TASKS) and survey is not None,
                "done": {**done, "survey": int(survey is not None)},
                "total_s": seconds(sum(times.values())),
            }
        )
        for record in records:
            if is_submission(record) or (record.get("task") == "survey" and record.get("type") == "submit"):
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
            if task in QUIZZES:
                continue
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
                scale = record.get("rating_scale", 7)  # records before 12-11 rated 1-7 and carry no rating_scale
                if "choices" not in record:  # one row per scene before 12-13, left out of the means
                    last = next((g for g in reversed(generations) if g.get("ok")), {})
                    ratings = record.get("ratings") or {}
                    q3_rows.append(
                        base + [None, targets_text(record), None, None, len(generations), last.get("generation_id")]
                        + [ratings.get(k) for k in RATINGS] + [scale]
                    )
                    continue
                picks = [pick for pick in record["choices"] if isinstance(pick, dict)]
                for pick in picks:
                    ratings = pick.get("ratings") or {}
                    tries = sum(1 for g in generations if g.get("target") == pick.get("target"))
                    q3_rows.append(
                        base
                        + [pick.get("choice"), pick.get("target"), "예" if pick.get("dribble") else "아니오", tries,
                           len(generations), pick.get("generation_id")]
                        + [ratings.get(k) for k in RATINGS] + [scale]
                    )
                stats.append([pick.get("ratings") or {} for pick in picks])
    participants.sort(key=lambda p: p["first"] or "")

    summary_rows = [["과제", "장면", "응답 수", "지표", "값"]]
    stats_json = {task: [] for task in TASKS}
    for task in TASKS:
        for scene in problems(study, task):
            items = per_scene[task].get(scene["id"], [])
            if task in QUIZZES:
                columns = ["점수", "과제 총점"] + (["순위 점수(50점)"] if task == "success" else [])
                metrics = {f"평균 {col}": mean(r[col] for r in items) for col in columns}
            elif task in SOURCE_COLUMNS:
                metrics = {f"{col} 평균 순위": mean(r.get(col) for r in items) for col in SOURCE_COLUMNS[task]}
                metrics["정답을 1위로 고른 비율(%)"] = share(r["정답"] == 1 for r in items if r.get("정답"))
                if items and not key.get(scene["id"]):
                    metrics = dict.fromkeys(metrics, "?")
            else:
                picks = [ratings for scene_picks in items for ratings in scene_picks]
                metrics = {
                    f"{RATING_NAMES[k]} 평균(1-{RATING_SCALE})": mean(r.get(k) for r in picks) for k in RATINGS
                }
                metrics["평가한 결과 수"] = len(picks)
            stats_json[task].append({"scene_id": scene["id"], "n": len(items), "metrics": metrics})
            for name, value in metrics.items():
                summary_rows.append([TASK_NAMES[task], scene["id"], len(items), name, value])

    survey_metrics = {
        f"{SURVEY_NAMES[k]} 평균(1-{RATING_SCALE})": mean((r.get("ratings") or {}).get(k) for r in surveys)
        for k in SURVEY_RATINGS
    }
    stats_json["survey"] = [{"scene_id": "survey", "n": len(surveys), "metrics": survey_metrics}]
    for name, value in survey_metrics.items():
        summary_rows.append([TASK_NAMES["survey"], "survey", len(surveys), name, value])

    head = ["참가자", "장면 번호", "scene_id", "제출 횟수", "걸린 시간(초)"]
    sheets = [
        ("요약", summary_rows),
        (
            "참가자",
            [
                ["참가자", "pid", "동의 시각", "첫 기록", "마지막 기록", "모든 장면 제출"]
                + [f"{TASK_NAMES[t]} 완료(/{task_sizes[t]})" for t in TASKS]
                + ["최종 설문 제출", "총 시간(초)"]
            ]
            + [
                [p["id"], p["pid"], p["consent"], p["first"], p["last"], "예" if p["complete"] else "아니오"]
                + [p["done"][t] for t in TASKS]
                + ["예" if p["done"]["survey"] else "아니오", p["total_s"]]
                for p in participants
            ],
        ),
        (QUIZ_SHEETS[0], [["pid", "name", "problem", "choice", "answer", "p_choice", "p_answer", "points", "task total"]]
         + quiz_rows["select"]),
        (QUIZ_SHEETS[1], [["pid", "name", "problem", "answer", "actual", "correct", "rank", "model_prob",
                         "model_rank", "points", "rank_score", "task total"]] + quiz_rows["success"]),
        *(
            (RANK_SHEETS[task], [head + list(columns) + ["확신"]] + rank_rows[task])
            for task, columns in SOURCE_COLUMNS.items()
        ),
        (
            "Q5 선택 결과",
            [
                head
                + ["선택 번호", "선택한 선수", "드리블", "이 선수 생성 횟수", "장면 생성 횟수", "평가한 generation_id"]
                + [RATING_NAMES[k] for k in RATINGS]
                + ["척도"]
            ]
            + q3_rows,
        ),
        ("최종 설문", [["참가자", "pid", "제출 시각"] + list(SURVEY_NAMES.values())] + survey_rows),
        (
            "전체 제출 기록",
            [["참가자", "과제", "장면 번호", "scene_id", "revision", "걸린 시간(초)", "제출 시각", "응답"]] + raw_rows,
        ),
    ]
    return participants, sheets, stats_json


def summary(responses, accounts_file, study, answer_key_path=None, quiz_key_path=None):
    participants, sheets, stats = build(load(responses, accounts_file), study, answer_key_path, quiz_key_path)
    return {
        "participants": participants, "stats": stats,
        "sizes": {**{task: len(problems(study, task)) for task in TASKS}, "survey": 1},
        "quiz_sheets": {name: rows for name, rows in sheets if name in QUIZ_SHEETS},
    }


def export(responses, accounts_file, study, answer_key_path=None, quiz_key_path=None):
    _, sheets, _ = build(load(responses, accounts_file), study, answer_key_path, quiz_key_path)
    return xlsx.workbook(sheets)
