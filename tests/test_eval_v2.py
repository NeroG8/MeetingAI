import argparse
import json
from pathlib import Path

import pytest

from meetingai import eval_visual as visual
from meetingai import evaluation
from meetingai.errors import MeetingAIError
from meetingai.eval_agent import SCENARIOS, agent_report
from meetingai.models import Event, Rect


def _evaluate(*values):
    parser = argparse.ArgumentParser()
    evaluation.add_arguments(parser)
    return evaluation.execute(parser.parse_args(values))[0]


def _trial(**options):
    trial = {
        "variant": "C",
        "model": "test-model",
        "protocol": "blind-v1",
        "cache": "cold",
        "task": "t1",
        "scenario": "T07",
        "requirements": ["R1", "R2"],
        "width": 1920,
        "height": 1080,
        "duration_ms": 240000,
        "preprocess_ms": 1000,
        "flashes": {"expected": 2, "hits": 1, "false": 1},
        "rounds": [
            {
                "covered": ["R1"],
                "errors": 1,
                "elapsed_ms": 3000,
                "tokens": 200,
                "images": 3,
                "look_calls": 1,
                "cost_usd": 0.002,
            },
            {
                "covered": ["R1", "R2"],
                "errors": 0,
                "elapsed_ms": 1500,
                "tokens": 100,
                "images": 1,
                "look_calls": 0,
                "cost_usd": 0.001,
            },
        ],
    }
    trial.update(options)
    return trial


def test_manual_scores_include_retries_and_unresolved_cost():
    failed = _trial(task="t2")
    failed["rounds"][-1]["errors"] = 1
    warm = _trial(cache="warm")
    warm["rounds"][0]["tokens"] = None
    warm["rounds"][1]["cost_usd"] = None
    warm["rounds"][1]["covered"] = []
    report = agent_report([_trial(), failed, warm])
    assert len(SCENARIOS) == 12
    cold = report["summary"]["cold"]
    assert cold["first_accuracy"] == 0 and cold["first_error_rate"] == 1
    assert cold["first_recall"] == 0.5 and cold["correct"] == 1 and cold["unresolved"] == 1
    assert cold["tokens_per_correct"] == 600 and cold["usd_per_correct"] == 0.006
    assert cold["ms_per_correct"] == 11000 and cold["correction_rounds"] == 2
    assert cold["correction_tokens"] == 200 and cold["images"] == 8 and cold["look_calls"] == 2
    assert cold["flash_recall"] == 0.5 and cold["false_per_minute"] == 0.25
    assert cold["timing_4min_1080p"]["budget_ms"] == 25000
    group = report["summary"]["warm"]
    assert group["timing_4min_1080p"]["budget_ms"] == 1000
    assert group["tokens"] is None and group["cost_usd"] is None
    assert group["ms_per_correct"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"scenario": "T13"},
        {"scenario": "T11"},
        {"cache": "hot"},
        {"requirements": ["R1", "R1"]},
        {"width": False},
        {"duration_ms": 0},
        {"flashes": {"hits": 3, "expected": 2, "false": 0}},
        {"rounds": []},
    ],
)
def test_invalid_agent_tasks(change):
    with pytest.raises(MeetingAIError):
        agent_report([_trial(**change)])


@pytest.mark.parametrize(
    "change",
    [
        {"covered": ["R1", "R1"]},
        {"covered": ["R3"]},
        {"elapsed_ms": 0},
        {"tokens": False},
        {"cost_usd": float("nan")},
        {"errors": -1},
        {"invented": False},
        {"invented": -1},
        {"covered": ["R1", "R2"], "errors": 0},
    ],
)
def test_invalid_rounds(change):
    row = _trial()
    row["rounds"][0].update(change)
    with pytest.raises(MeetingAIError):
        agent_report([row])


def test_jsonl_pairing_and_reports_never_overwrite():
    for variant in ("A", "C"):
        row = _trial(variant=variant)
        row["rounds"][0]["tokens"] = 290 if variant == "C" else 200
        row["extra_private_data"] = "not in output"
        file = Path(f"{variant}.jsonl")
        file.write_text(json.dumps(row), encoding="utf-8-sig")
        _evaluate("run", "--agent-log", str(file), "--out", f"{variant}.json")
    assert "not in output" not in Path("A.json").read_text()
    report = _evaluate("compare", "C.json", "A.json")
    relative = report["relative_to_A"]["C"]["cold"]
    assert relative["token_ratio"] == 1.3 and relative["standard_within_1.3x"]
    with pytest.raises(MeetingAIError):
        _evaluate("compare", "A.json", "A.json")
    with pytest.raises(MeetingAIError):
        _evaluate("run", "--agent-log", "A.jsonl", "--out", "C.json")
    with pytest.raises(MeetingAIError):
        agent_report([_trial(), _trial()])
    with pytest.raises(MeetingAIError):
        evaluation._compare(
            [agent_report([_trial()]), agent_report([_trial(variant="A", task="t2")])]
        )


def test_cli_json_log_accepts_unknown_charges_and_rejects_ambiguous_counts(cli):
    row = _trial()
    row["rounds"][0]["cost_usd"] = None
    path = Path("graded.jsonl")
    path.write_text(json.dumps(row))
    code, out, _ = cli("eval", "run", "--agent-log", path, "--json")
    assert code == 0 and json.loads(out)["summary"]["cold"]["usd_per_correct"] is None
    path.write_text(json.dumps(row).replace('"errors": 1', '"errors": 0, "errors": 1'))
    code, out, _ = cli("eval", "run", "--agent-log", path, "--json")
    assert code == 2 and json.loads(out)["error"]["code"] == "invalid_args"


def test_flash_matching_is_spatial_one_to_one_and_separate_from_coverage():
    flash = visual.Flash(1000, 500, (0, 0, 96, 54))
    clip = visual.Clip("sample", 5, (flash,))
    event = Event("E1", "flash", 1000, 1500, Rect(0, 0, 10, 10))
    wrong = Event("E2", "flash", 1000, 1500, Rect(80, 80, 10, 10))
    rows, extra = visual._score(clip, [event, event, wrong], [1500], [])
    assert extra == 2 and rows[0]["detected"] and not rows[0]["covered"]
    rows, extra = visual._score(clip, [wrong], [], [{"times_ms": [1250], "box": (0, 0, 96, 54)}])
    assert extra == 1 and rows[0]["planned_detail"] and not rows[0]["detected"]
    rows, extra = visual._score(clip, None, [1200], [])
    assert extra is None and rows[0]["detected"] is None and rows[0]["overview"]


def test_real_ffmpeg_fixture_runs_and_v2_cannot_be_labeled_v1(monkeypatch):
    clip = visual.Clip("single", 6, (visual.Flash(1500, 500, (32, 44, 230, 128)),))
    monkeypatch.setattr(visual, "CLIPS", (clip,))
    with pytest.raises(MeetingAIError):
        _evaluate("run", "--variant", "A")
    result = _evaluate("run", "--variant", "C")
    assert result["summary"]["detected"] == 1
    assert result["summary"]["evidence_hits"] == 1
    assert result["summary"]["analysis_ms"] > 0
    assert "tokens" not in result["summary"]
    assert not Path("home/runs").exists()


def test_unrequested_changes_are_separate_from_missed_or_wrong_details():
    row = _trial()
    row["rounds"][0].update(covered=["R1", "R2"], errors=0, invented=2)
    row["rounds"][1].update(invented=0)
    other = _trial(task="t2")
    other["rounds"][0]["invented"] = 0
    group = agent_report([row, other])["summary"]["cold"]
    assert group["first_correct"] == 0 and group["correct"] == 2
    assert group["first_errors"] == 3 and group["first_error_rate"] == 1.0
    assert group["first_invented"] == 2 and group["first_invented_tasks"] == 1
    assert group["first_invented_rate"] == 0.5
    del other["rounds"][0]["invented"]
    group = agent_report([row, other])["summary"]["cold"]
    assert group["first_invented"] is None and group["first_invented_rate"] is None
