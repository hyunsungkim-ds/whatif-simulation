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
    check_rank_score()
