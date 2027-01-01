"""Strict, offline scoring of human-graded agent responses. No calls to an LLM."""

from __future__ import annotations

import math
from statistics import median

from .errors import MeetingAIError

SCENARIOS = {
    "T01": "Static screen with long narration",
    "T02": "Gameplay bug",
    "T03": "300 ms popup",
    "T04": "UI error over a moving background",
    "T05": "Mouse pointing",
    "T06": "Chinese narration with English names",
    "T07": "Multiple requests",
    "T08": "Code error",
    "T09": "Model animation",
    "T10": "Silent demonstration",
    "T11": "Walkthrough longer than ten minutes",
    "T12": "Speaker corrects an earlier request",
}
VARIANTS = {"A": "v1", "B": "selection", "C": "standard", "D": "deep", "E": "15-second sampling"}


def _require(condition, message):
    if not condition:
        raise MeetingAIError("invalid_args", message)


def _count(value):
    return type(value) is int and 0 <= value <= 10**15


def _ids(items):
    return (
        isinstance(items, list)
        and all(isinstance(x, str) and x.strip() for x in items)
        and len(items) == len(set(items))
    )


def _validate(row, i):
    msg = f"Agent record {i}: "
    _require(isinstance(row, dict), msg + "expected an object.")
    for key in ("task", "scenario", "model", "protocol", "cache", "variant"):
        value = row.get(key)
        _require(
            isinstance(value, str) and value.strip() == value and value, msg + f"invalid {key}."
        )
    _require(
        row["variant"] in VARIANTS
        and row["scenario"] in SCENARIOS
        and row["cache"] in ("cold", "warm"),
        msg + "unknown variant, scenario or cache.",
    )
    for k in ("width", "height", "duration_ms", "preprocess_ms"):
        _require(_count(row.get(k)) and row[k] > 0, msg + f"invalid {k}.")
    if row["scenario"] == "T11":
        _require(row["duration_ms"] > 600000, msg + "T11 requires more than 10 minutes.")
    required = row.get("requirements")
    _require(_ids(required) and required, msg + "requirements must be distinct IDs.")
    if row["scenario"] == "T07":
        _require(len(required) > 1, msg + "T07 requires multiple requests.")
    flashes = row.get("flashes")
    if flashes is not None:
        _require(
            isinstance(flashes, dict)
            and all(_count(flashes.get(x)) for x in ("expected", "hits", "false"))
            and flashes["hits"] <= flashes["expected"],
            msg + "invalid flash counts.",
        )
    attempts = row.get("rounds")
    _require(isinstance(attempts, list) and attempts, msg + "missing graded rounds.")
    for j, attempt in enumerate(attempts, 1):
        why = msg + f"round {j}: "
        _require(isinstance(attempt, dict), why + "expected an object.")
        seen = attempt.get("covered")
        _require(
            _ids(seen) and set(seen) <= set(required),
            why + "covered must be a subset of requirements.",
        )
        for k in ("errors", "elapsed_ms", "images", "look_calls"):
            _require(_count(attempt.get(k)), why + f"invalid {k}.")
        if "invented" in attempt:
            _require(_count(attempt["invented"]), why + "invalid invented.")
        _require(attempt["elapsed_ms"] > 0, why + "elapsed_ms must be positive.")
        _require(j == len(attempts) or not _correct(row, attempt), why + "stop once correct.")
        tokens = attempt.get("tokens")
        _require(
            tokens is None or _count(tokens) and tokens > 0, why + "use positive tokens or null."
        )
        cost = attempt.get("cost_usd")
        _require(
            cost is None
            or type(cost) in (float, int)
            and 0 <= cost <= 10**12
            and math.isfinite(cost),
            why + "use nonnegative cost_usd or null.",
        )


def _correct(row, attempt):
    return (
        len(attempt["covered"]) == len(row["requirements"])
        and attempt["errors"] == 0
        and not attempt.get("invented")
    )


def ratio(n, d):
    return round(n / d, 6) if n is not None and d else None


def _total(attempts, key):
    values = [a.get(key) for a in attempts]
    return None if None in values else sum(values)


def _aggregate(rows):
    n = len(rows)
    first = [r["rounds"][0] for r in rows]
    extra_tasks = (
        sum(bool(a["invented"]) for a in first) if all("invented" in a for a in first) else None
    )
    all_rounds = [a for r in rows for a in r["rounds"]]
    corrections = [a for r in rows for a in r["rounds"][1:]]
    success = sum(_correct(r, r["rounds"][-1]) for r in rows)
    initial = sum(_correct(r, r["rounds"][0]) for r in rows)
    found = sum(len(a["covered"]) for a in first)
    expected = sum(len(r["requirements"]) for r in rows)
    prep = sum(r["preprocess_ms"] for r in rows)
    elapsed = prep + _total(all_rounds, "elapsed_ms")
    tokens, usd = _total(all_rounds, "tokens"), _total(all_rounds, "cost_usd")
    scenes = sorted({r["scenario"] for r in rows})
    flash_hits, flash_n, false_per_minute = None, None, None
    if all(r.get("flashes") is not None for r in rows):
        flash_hits = sum(r["flashes"]["hits"] for r in rows)
        flash_n = sum(r["flashes"]["expected"] for r in rows)
        false_per_minute = ratio(
            sum(r["flashes"]["false"] for r in rows) * 60000, sum(r["duration_ms"] for r in rows)
        )
    timings = [
        r["preprocess_ms"]
        for r in rows
        if (r["width"], r["height"]) == (1920, 1080) and 235000 <= r["duration_ms"] <= 245000
    ]
    budget = 25000 if rows[0]["cache"] == "cold" else 1000
    return {
        "tasks": n,
        "scenarios": scenes,
        "missing_scenarios": sorted(set(SCENARIOS) - set(scenes)),
        "first_correct": initial,
        "first_accuracy": ratio(initial, n),
        "requirements": expected,
        "first_covered": found,
        "first_recall": ratio(found, expected),
        "first_errors": sum(a["errors"] + a.get("invented", 0) for a in first),
        "first_error_rate": ratio(sum(bool(a["errors"] or a.get("invented")) for a in first), n),
        "first_invented": _total(first, "invented"),
        "first_invented_tasks": extra_tasks,
        "first_invented_rate": ratio(extra_tasks, n),
        "correct": success,
        "unresolved": n - success,
        "correction_rounds": len(corrections),
        "correction_ms": _total(corrections, "elapsed_ms"),
        "correction_tokens": _total(corrections, "tokens"),
        "correction_usd": _total(corrections, "cost_usd"),
        "images": _total(all_rounds, "images"),
        "look_calls": _total(all_rounds, "look_calls"),
        "preprocess_ms": prep,
        "first_response_ms": prep + _total(first, "elapsed_ms"),
        "total_ms": elapsed,
        "tokens": tokens,
        "cost_usd": usd,
        "ms_per_correct": ratio(elapsed, success),
        "tokens_per_correct": ratio(tokens, success),
        "usd_per_correct": ratio(usd, success),
        "flash_hits": flash_hits,
        "flash_expected": flash_n,
        "flash_recall": ratio(flash_hits, flash_n),
        "false_per_minute": false_per_minute,
        "timing_4min_1080p": {
            "tasks": len(timings),
            "median_ms": median(timings) if timings else None,
            "max_ms": max(timings, default=None),
            "budget_ms": budget,
        },
        "sample_targets": {
            "first_accuracy_90pct": initial * 100 >= 90 * n,
            "first_recall_95pct": found * 100 >= 95 * expected,
            "flash_recall_90pct": flash_hits * 10 >= 9 * flash_n if flash_n else None,
            "4min_1080p_within_budget": max(timings) <= budget if timings else None,
        },
    }


def agent_report(rows, variant=None):
    _require(isinstance(rows, list) and rows, "Expected at least one agent record.")
    keys = set()
    groups = {}
    for i, row in enumerate(rows, 1):
        _validate(row, i)
        variant = variant or row["variant"]
        _require(variant == row["variant"], "Use one variant per agent report.")
        _require(
            (row["model"], row["protocol"]) == (rows[0]["model"], rows[0]["protocol"]),
            "Keep model and protocol fixed within each report.",
        )
        key = (row["task"], row["cache"])
        _require(
            key not in keys, "Duplicate task/cache pair. Give repeated trials distinct task IDs."
        )
        keys.add(key)
        groups.setdefault(row["cache"], []).append(row)
    # Pairing metadata only. Do not copy responses, video paths or transcripts.
    pairs = sorted(
        [
            [
                r["task"],
                r["cache"],
                r["scenario"],
                sorted(r["requirements"]),
                r["width"],
                r["height"],
                r["duration_ms"],
                (r.get("flashes") or {}).get("expected"),
            ]
            for r in rows
        ]
    )
    return {
        "kind": "agent",
        "suite": "manual-v1",
        "variant": variant,
        "model": rows[0]["model"],
        "protocol": rows[0]["protocol"],
        "pairs": pairs,
        "summary": {k: _aggregate(v) for k, v in groups.items()},
        "scope": "Human-scored tasks. Targets describe this sample only. Null means not measured or no denominator.",
    }
