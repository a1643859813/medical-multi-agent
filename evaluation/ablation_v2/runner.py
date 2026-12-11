"""Run isolated requests and checkpoint completed cells transactionally."""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from .contracts import Case, Preset
from .judge import BlindJudge
from .metrics import score_case
from .runtime import BuiltRuntime, Observation, RuntimeFactory, observation


def run_case(runtime: BuiltRuntime, preset: Preset, case: Case) -> dict:
    observed = Observation()
    token = observation.set(observed)
    started = perf_counter()
    try:
        # Each case ID is used once per runtime, so every request starts with empty history.
        response = runtime.agent.handle("ablation_v2", case.case_id, case.question)
        latency = perf_counter() - started
    except Exception as exc:
        return {
            "case_id": case.case_id, "category": case.category, "status": "failed",
            "latency_seconds": perf_counter() - started, "error_type": type(exc).__name__,
        }
    finally:
        observation.reset(token)
    trace = response.trace
    scores = score_case(case, trace, response.answer, observed)
    failure = trace.error_type or next(iter(scores["operation_errors"]), None)
    return {
        "case_id": case.case_id,
        "category": case.category,
        "status": "failed" if failure else "completed",
        "error_type": failure,
        "configuration_id": preset.configuration_id,
        "answer": response.answer,
        "route": response.route.value,
        "alert": trace.safety_alert_triggered,
        "risk_level": response.risk_level.value,
        "latency_seconds": latency,
        "aggregated": any(event.status == "aggregated" and event.mode == "multi"
                          for event in trace.supervisor_events),
        "trace": trace.to_dict(),
        "scores": scores,
    }


def run_experiment(
    factory: RuntimeFactory, matrix: list[Preset], cases: list[Case],
    output: Path, fingerprint: str, *, resume: bool, seed: int,
    judge: BlindJudge | None,
) -> dict[str, list[dict]]:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "results.sqlite3"
    if not resume:
        try:
            path.touch(exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(f"{path} already exists. Use --resume or a new output directory.") from exc
    elif not path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume at {path}")

    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS experiment (id INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS cells (preset TEXT, case_id TEXT, result TEXT NOT NULL, "
                   "PRIMARY KEY (preset, case_id))")
        db.execute("INSERT OR IGNORE INTO experiment VALUES (1, ?)", (fingerprint,))
        recorded, = db.execute("SELECT fingerprint FROM experiment WHERE id=1").fetchone()
        if recorded != fingerprint:
            raise ValueError("checkpoint fingerprint differs from this experiment")

        runtimes = {preset.configuration_id: factory.build(preset) for preset in matrix}
        cached = {(preset, case_id): json.loads(row) for preset, case_id, row in
                  db.execute("SELECT preset, case_id, result FROM cells")}
        results = {preset.configuration_id: [] for preset in matrix}
        rng = random.Random(seed)
        for case in cases:
            order = list(matrix)
            rng.shuffle(order)
            for preset in order:
                key = preset.configuration_id
                result = cached.get((key, case.case_id))
                if result is None or result["status"] != "completed":
                    print(f"[ablation-v2] {key} {case.case_id}", flush=True)
                    result = run_case(runtimes[key], preset, case)
                    _save(db, key, case.case_id, result)
                results[key].append(result)
        if judge is not None:
            # Keep judge work out of the benchmark timing loop, including
            # when the judge and a measured model share a serving host.
            candidates = [(key, case, row) for key, rows in results.items()
                          for case, row in zip(cases, rows, strict=True)
                          if row["status"] == "completed" and not row.get("judge_scores")]
            rng.shuffle(candidates)
            for key, case, row in candidates:
                try:
                    row["judge_scores"] = judge.score(case, row["answer"])
                except Exception as exc:
                    row["judge_error_type"] = type(exc).__name__
                else:
                    row.pop("judge_error_type", None)
                _save(db, key, case.case_id, row)
    return results


def _save(db: sqlite3.Connection, key: str, case_id: str, result: dict) -> None:
    db.execute("INSERT OR REPLACE INTO cells VALUES (?, ?, ?)",
               (key, case_id, json.dumps(result, ensure_ascii=False)))
    db.commit()
