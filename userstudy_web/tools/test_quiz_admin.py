"""Run with python3 tools/test_quiz_admin.py. All response files are temporary."""
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import study_admin as admin


def check_export():
    study = json.loads((ROOT / "static/data/study.json").read_text())
    key = json.loads(admin.QUIZ_KEY.read_text())
    records = []
    for batch in ("old", "final"):
        for task in admin.QUIZZES:
            ids = [scene["id"] for scene in study[task] if not scene["tutorial"]]
            ordered = sorted(ids, key=lambda sid: key[sid].get("prob", 0), reverse=True)
            if batch == "old":
                ordered.reverse()
            ranks = {sid: i for i, sid in enumerate(ordered, 1)}
            marker = f"{batch}:task_submit:{task}"
            for i, sid in enumerate(ids, 1):
                if task == "select":
                    answer = {"choice": 6 if i == 1 or batch == "old" else key[sid]["receiver"]}
                else:
                    answer = {"success": key[sid]["success"] if batch == "final" else not key[sid]["success"]}
                records.append(dict(type="submit", task=task, scene_id=sid, item_number=i,
                                    record_id=f"{marker}:{sid}", **answer))
            records.append(dict(type="task_submit", task=task, record_id=marker, scene_ids=ids, ranks=ranks))
    # An unconfirmed retry after the marker must not replace a confirmed answer.
    records.append({**records[-2], "success": not records[-2]["success"]})
    with tempfile.TemporaryDirectory() as tmp:
        responses = Path(tmp) / "responses"
        responses.mkdir()
        accounts = Path(tmp) / "accounts.json"
        accounts.write_text(json.dumps({"Test": {"pid": "quiz-test"}}))
        (responses / "quiz-test.jsonl").write_text("\n".join(map(json.dumps, records)))
        summary = admin.summary(responses, accounts, study)
        assert summary["participants"][0]["done"]["select"] == 5
        assert summary["sizes"]["success"] == 5
        select, success = (summary["quiz_sheets"][name] for name in admin.QUIZ_SHEETS)
        assert len(select) == len(success) == 6
        assert select[1][:5] == ["quiz-test", "Test", 1, 6, 8]
        assert math.isclose(select[1][-2], 20 * 0.0613 / 0.927)
        assert math.isclose(select[5][-1], 80 + select[1][-2])
        assert all(row[-2:] == [1, 100] for row in success[1:])
        with ZipFile(io.BytesIO(admin.export(responses, accounts, study))) as workbook:
            sheets = ET.fromstring(workbook.read("xl/workbook.xml")).findall(".//{*}sheet")
            names = [sheet.get("name") for sheet in sheets]
            for name in admin.QUIZ_SHEETS:
                index = names.index(name) + 1
                rows = ET.fromstring(workbook.read(f"xl/worksheets/sheet{index}.xml")).findall(".//{*}row")
                assert len(rows) == 6
            assert {*admin.RANK_SHEETS.values(), "Q5 선택 결과"} <= set(names)
    print("PASS: temporary participant export, latest confirmed batch, both quiz sheets and summary")


def check_q3_and_survey():
    study = json.loads((ROOT / "static/data/study.json").read_text())
    q3_ids = [scene["id"] for scene in study["q3"]]
    picks = [
        {"choice": 1, "target": 9, "dribble": False, "generation_id": "g2", "ratings": {"follow": 5, "realism": 4}},
        {"choice": 2, "target": 7, "dribble": True, "generation_id": "g3", "ratings": {"follow": 2, "realism": 2}},
        {"choice": 3, "target": 4, "dribble": False, "generation_id": "g4", "ratings": {"follow": 3, "realism": 3}},
    ]
    generations = [{"target": t, "generation_id": g, "ok": True} for t, g in ((9, "g1"), (9, "g2"), (7, "g3"), (4, "g4"))]
    records = [
        # A Q5 record from before 12-13 (one set of three ratings) stays visible but out of the means.
        dict(type="submit", task="q3", scene_id=q3_ids[0], item_number=1, revision=1, record_id="old:q3",
             targets=[9], generations=generations[:1], ratings={"follow": 1, "realism": 1, "useful": 1}, rating_scale=5,
             t_client="2026-12-12T00:00:00Z"),
        dict(type="submit", task="q3", scene_id=q3_ids[0], item_number=1, revision=1, record_id="new:q3",
             targets=[9, 9, 7, 4], generations=generations, choices=picks, rating_scale=5, t_client="2026-12-14T00:00:00Z"),
        dict(type="submit", task="survey", ratings={"ease": 4, "waitTime": 2, "helpful": 5}, rating_scale=5,
             text={"strengths": "빠르다", "variation": "그렇다", "awkward": "공이 꺾였다", "improve": "속도"},
             t_client="2026-12-14T00:10:00Z"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        responses = Path(tmp) / "responses"
        responses.mkdir()
        accounts = Path(tmp) / "accounts.json"
        accounts.write_text(json.dumps({"Test": {"pid": "q3-test"}}))
        (responses / "q3-test.jsonl").write_text("\n".join(map(json.dumps, records)))
        participants, sheets, stats = admin.build(admin.load(responses, accounts), study)
        sheets = dict(sheets)
        q5 = sheets["Q5 선택 결과"]
        assert q5[0][5:] == ["선택 번호", "선택한 선수", "드리블", "이 선수 생성 횟수", "장면 생성 횟수", "평가한 generation_id",
                             "지시 이행", "현실감", "척도"]
        assert [row[5:] for row in q5[1:]] == [
            [1, 9, "아니오", 2, 4, "g2", 5, 4, 5],
            [2, 7, "예", 1, 4, "g3", 2, 2, 5],
            [3, 4, "아니오", 1, 4, "g4", 3, 3, 5],
        ], q5
        scene = next(s for s in stats["q3"] if s["scene_id"] == q3_ids[0])
        assert scene["n"] == 1 and scene["metrics"] == {
            "지시 이행 평균(1-5)": round((5 + 2 + 3) / 3, 2), "현실감 평균(1-5)": 3, "평가한 결과 수": 3}, scene
        assert stats["survey"] == [{"scene_id": "survey", "n": 1, "metrics": {
            "이해 쉬움 평균(1-5)": 4, "대기 시간 평균(1-5)": 2, "평가에 도움 평균(1-5)": 5}}]
        assert sheets["최종 설문"] == [
            ["참가자", "pid", "제출 시각", "이해 쉬움", "대기 시간", "평가에 도움", "유용한 점", "결과가 매번 다른 점",
             "어색한 부분", "개선할 점"],
            ["Test", "q3-test", "2026-12-14T00:10:00Z", 4, 2, 5, "빠르다", "그렇다", "공이 꺾였다", "속도"],
        ]
        assert participants[0]["done"]["survey"] == 1 and not participants[0]["complete"]
        raw = [row[-1] for row in sheets["전체 제출 기록"][1:]]
        assert raw == ["선택 9 · 평가 1 · 1 · 1", "선택 9 (5·4) · 7 드리블 (2·2) · 4 (3·3)", "평가 4 · 2 · 5"], raw
        assert admin.summary(responses, accounts, study)["sizes"]["survey"] == 1
        admin.export(responses, accounts, study)
    print("PASS: Q5 rows per pick, old Q5 records out of the means, survey sheet, survey means and raw rows")


def check_rank_score():
    ids = list("abcde")
    key = {sid: {"prob": 1 - i / 8, "success": True} for i, sid in enumerate(ids)}
    ranks = dict(zip(ids, [2, 1, 3, 4, 5]))
    _, _, score, total = admin.score_quiz("success", ids, key, ranks, key)
    assert score == 0.95 and total == 97.5
    for answer in key.values():
        answer["prob"] = 0.5
    assert admin.score_quiz("success", ids, key, ranks, key)[-1] == 100
    print("PASS: weighted rank agreement and equal probabilities")


if __name__ == "__main__":
    check_export()
    check_q3_and_survey()
    check_rank_score()
