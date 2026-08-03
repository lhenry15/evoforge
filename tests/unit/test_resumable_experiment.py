"""Long-running experiment isolation, retries, resume, and persistence."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from evoforge.benchmark import _attempt_wrapper
from evoforge.benchmark.execution import (
    ExperimentAttemptStatus,
    ExperimentManifest,
    ExperimentUnit,
    ExperimentUnitStatus,
    ResumableExperimentRunner,
)


def _manifest(*units: ExperimentUnit) -> ExperimentManifest:
    return ExperimentManifest(
        experiment_id="longrun-test",
        metadata={"frozen": True},
        units=list(units),
    )


def _python_unit(
    unit_id: str,
    code: str,
    *,
    timeout_seconds: float = 2.0,
    max_retries: int = 0,
) -> ExperimentUnit:
    return ExperimentUnit(
        unit_id=unit_id,
        argv=[sys.executable, "-c", code],
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )


def _result(output_dir: Path, unit_id: str) -> dict:
    manifest = json.loads((output_dir / "manifest.json").read_text())
    lines = [
        json.loads(line)
        for line in (output_dir / "results.jsonl").read_text().splitlines()
    ]
    assert all(line["manifest_digest"] == manifest["digest"] for line in lines)
    return next(line for line in lines if line["unit_id"] == unit_id)


def test_attempt_wrapper_uses_pid_without_getpgrp(monkeypatch) -> None:
    monkeypatch.delattr(_attempt_wrapper.os, "getpgrp", raising=False)
    monkeypatch.setattr(_attempt_wrapper.os, "getpid", lambda: 1234)

    assert _attempt_wrapper._process_group_id() == 1234


def test_attempt_wrapper_checks_parent_liveness_on_windows(monkeypatch) -> None:
    monkeypatch.setattr(_attempt_wrapper.os, "name", "nt")
    monkeypatch.setattr(_attempt_wrapper.os, "getppid", lambda: 9999)

    assert _attempt_wrapper._parent_is_alive(os.getpid()) is True


def test_attempt_wrapper_retries_transient_windows_journal_lock(
    monkeypatch,
    tmp_path: Path,
) -> None:
    journal_path = tmp_path / "attempt.json"
    journal_path.write_text(
        json.dumps(
            {
                "state": "starting",
                "pid": None,
                "process_group_id": None,
                "integrity_digest": None,
            }
        ),
        encoding="utf-8",
    )
    real_replace = os.replace
    attempts = 0

    def flaky_replace(source: str | Path, destination: str | Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("transient scanner lock")
        real_replace(source, destination)

    monkeypatch.setattr(_attempt_wrapper.os, "name", "nt")
    monkeypatch.setattr(_attempt_wrapper.os, "replace", flaky_replace)

    _attempt_wrapper._write_running_journal(journal_path)

    assert attempts == 2
    assert json.loads(journal_path.read_text())["state"] == "running"


def test_runner_reuses_successful_units_without_reexecution(
    tmp_path: Path,
) -> None:
    counter = tmp_path / "counter.txt"
    code = (
        "import json, pathlib; "
        f"p=pathlib.Path({str(counter)!r}); "
        "n=int(p.read_text())+1 if p.exists() else 1; "
        "p.write_text(str(n)); "
        "print(json.dumps({'execution': n}))"
    )
    manifest = _manifest(_python_unit("case-a", code))
    runner = ResumableExperimentRunner(tmp_path / "run")

    first = runner.run(manifest)
    second = runner.run(manifest)

    assert first.n_succeeded == 1
    assert second.n_reused == 1
    assert counter.read_text() == "1"
    assert _result(tmp_path / "run", "case-a")["payload"] == {
        "execution": 1
    }


def test_sanitized_environment_supports_network_runtime(tmp_path: Path) -> None:
    manifest = _manifest(
        _python_unit(
            "network-runtime",
            "import asyncio, json, socket; print(json.dumps({'ok': True}))",
        )
    )

    summary = ResumableExperimentRunner(tmp_path / "run").run(manifest)

    assert summary.n_succeeded == 1


def test_unrelated_environment_changes_do_not_break_resume(
    monkeypatch,
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        _python_unit(
            "case-a",
            "import json; print(json.dumps({'done': True}))",
        )
    )
    runner = ResumableExperimentRunner(tmp_path / "run")
    monkeypatch.setenv("EVOFORGE_UNRELATED_TEST_VALUE", "first")
    runner.run(manifest)
    monkeypatch.setenv("EVOFORGE_UNRELATED_TEST_VALUE", "second")

    summary = runner.run(manifest)

    assert summary.n_reused == 1


def test_runner_retries_failed_attempt_and_records_history(
    tmp_path: Path,
) -> None:
    code = (
        "import json, os, sys; "
        "attempt=int(os.environ['EVOFORGE_ATTEMPT']); "
        "sys.exit(7) if attempt == 1 else "
        "print(json.dumps({'attempt': attempt}))"
    )
    manifest = _manifest(
        _python_unit("retry-case", code, max_retries=1)
    )

    summary = ResumableExperimentRunner(tmp_path / "run").run(manifest)
    result = _result(tmp_path / "run", "retry-case")

    assert summary.n_succeeded == 1
    assert result["status"] == ExperimentUnitStatus.SUCCEEDED.value
    assert result["attempts"] == 2
    assert [
        item["status"] for item in result["attempt_history"]
    ] == [
        ExperimentAttemptStatus.FAILED.value,
        ExperimentAttemptStatus.SUCCEEDED.value,
    ]
    assert result["payload"] == {"attempt": 2}


def test_runner_enforces_hard_timeout(tmp_path: Path) -> None:
    manifest = _manifest(
        _python_unit(
            "slow-case",
            "import time; time.sleep(1)",
            timeout_seconds=0.05,
        )
    )

    summary = ResumableExperimentRunner(
        tmp_path / "run",
        terminate_grace_seconds=0.1,
    ).run(manifest)
    result = _result(tmp_path / "run", "slow-case")

    assert summary.n_timed_out == 1
    assert result["status"] == ExperimentUnitStatus.TIMED_OUT.value
    assert result["attempt_history"][0]["status"] == (
        ExperimentAttemptStatus.TIMED_OUT.value
    )
    assert Path(result["attempt_history"][0]["stdout_path"]).exists()


def test_timeout_terminates_descendant_processes(tmp_path: Path) -> None:
    sentinel = tmp_path / "orphan.txt"
    child_code = (
        "import pathlib, time; "
        "time.sleep(0.3); "
        f"pathlib.Path({str(sentinel)!r}).write_text('orphaned')"
    )
    parent_code = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "time.sleep(1)"
    )
    manifest = _manifest(
        _python_unit(
            "process-tree",
            parent_code,
            timeout_seconds=0.05,
        )
    )

    ResumableExperimentRunner(
        tmp_path / "run",
        terminate_grace_seconds=0.1,
    ).run(manifest)
    time.sleep(0.4)

    assert not sentinel.exists()


def test_successful_parent_cannot_leave_descendants(tmp_path: Path) -> None:
    sentinel = tmp_path / "successful-orphan.txt"
    child_code = (
        "import pathlib, time; "
        "time.sleep(0.3); "
        f"pathlib.Path({str(sentinel)!r}).write_text('orphaned')"
    )
    parent_code = (
        "import json, subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "print(json.dumps({'done': True}))"
    )

    summary = ResumableExperimentRunner(
        tmp_path / "run",
        terminate_grace_seconds=0.1,
    ).run(_manifest(_python_unit("successful-parent", parent_code)))
    time.sleep(0.4)

    assert summary.n_succeeded == 1
    assert not sentinel.exists()


def test_detached_descendant_pipe_cannot_hang_runner(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "detached-child.pid"
    child_code = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(os.getpid())); "
        "time.sleep(5)"
    )
    parent_code = (
        "import json, subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}], "
        "start_new_session=True); "
        "print(json.dumps({'done': True}))"
    )
    started = time.monotonic()

    summary = ResumableExperimentRunner(
        tmp_path / "run",
        terminate_grace_seconds=0.05,
    ).run(
        _manifest(
            _python_unit(
                "detached-child",
                parent_code,
                max_retries=1,
            )
        )
    )
    elapsed = time.monotonic() - started
    result = _result(tmp_path / "run", "detached-child")

    assert elapsed < 1.0
    assert summary.n_succeeded == 1
    assert result["attempts"] == 1
    assert result["attempt_history"][0]["containment_breach"] is False
    assert result["payload"] == {"done": True}
    if child_pid_path.exists():
        assert not ResumableExperimentRunner._process_group_exists(
            int(child_pid_path.read_text())
        )


def test_runner_rejects_manifest_changes_on_resume(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    runner = ResumableExperimentRunner(output_dir)
    runner.run(
        _manifest(
            _python_unit(
                "case-a",
                "import json; print(json.dumps({'version': 1}))",
            )
        )
    )

    changed = _manifest(
        _python_unit(
            "case-a",
            "import json; print(json.dumps({'version': 2}))",
        )
    )
    with pytest.raises(ValueError, match="different experiment manifest"):
        runner.run(changed)


def test_runner_rejects_manifest_reordering(tmp_path: Path) -> None:
    first = _python_unit(
        "first",
        "import json; print(json.dumps({'id': 1}))",
    )
    second = _python_unit(
        "second",
        "import json; print(json.dumps({'id': 2}))",
    )
    runner = ResumableExperimentRunner(tmp_path / "run")
    runner.run(_manifest(first, second))

    with pytest.raises(ValueError, match="different experiment manifest"):
        runner.run(_manifest(second, first))


def test_runner_rejects_corrupted_stored_manifest(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    manifest = _manifest(
        _python_unit(
            "case-a",
            "import json; print(json.dumps({'version': 1}))",
        )
    )
    runner = ResumableExperimentRunner(output_dir)
    runner.run(manifest)
    stored_path = output_dir / "manifest.json"
    stored = json.loads(stored_path.read_text())
    stored["created_at"] = "2000-01-01T00:00:00+00:00"
    stored_path.write_text(json.dumps(stored))

    with pytest.raises(ValueError, match="corrupted experiment manifest"):
        runner.run(manifest)


def test_runner_rejects_corrupted_result(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    manifest = _manifest(
        _python_unit(
            "case-a",
            "import json; print(json.dumps({'value': 1}))",
        )
    )
    runner = ResumableExperimentRunner(output_dir)
    runner.run(manifest)
    result_path = next((output_dir / "units").glob("*.json"))
    result = json.loads(result_path.read_text())
    result["payload"]["value"] = 99
    result_path.write_text(json.dumps(result))

    with pytest.raises(ValueError, match="integrity check"):
        runner.run(manifest)


def test_runner_rejects_corrupted_attempt_log(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    manifest = _manifest(
        _python_unit(
            "case-a",
            "import json; print(json.dumps({'value': 1}))",
        )
    )
    runner = ResumableExperimentRunner(output_dir)
    runner.run(manifest)
    result = _result(output_dir, "case-a")
    Path(result["attempt_history"][0]["stdout_path"]).write_text("tampered")

    with pytest.raises(ValueError, match="corrupted log"):
        runner.run(manifest)


def test_runner_rejects_concurrent_execution(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    manifest = _manifest(
        _python_unit(
            "slow-case",
            (
                "import json, time; time.sleep(0.3); "
                "print(json.dumps({'done': True}))"
            ),
        )
    )
    first = ResumableExperimentRunner(
        output_dir,
        heartbeat_interval_seconds=0.02,
    )
    errors: list[BaseException] = []

    def execute() -> None:
        try:
            first.run(manifest)
        except BaseException as exc:  # pragma: no cover - assertion aid
            errors.append(exc)

    thread = threading.Thread(target=execute)
    thread.start()
    deadline = time.time() + 1.0
    while not (output_dir / ".run.lock").exists() and time.time() < deadline:
        time.sleep(0.01)

    with pytest.raises(RuntimeError, match="already locked"):
        ResumableExperimentRunner(output_dir).run(manifest)
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert errors == []
    assert (output_dir / ".run.lock").exists()


def test_atomic_write_retries_transient_windows_replace(
    monkeypatch,
    tmp_path: Path,
) -> None:
    runner = ResumableExperimentRunner(tmp_path / "run")
    runner._prepare_directories()
    target = runner.output_dir / "result.json"
    real_replace = os.replace
    attempts = 0

    def flaky_replace(source: str | Path, destination: str | Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("transient scanner lock")
        real_replace(source, destination)

    monkeypatch.setattr("evoforge.benchmark.execution.os.name", "nt")
    monkeypatch.setattr("evoforge.benchmark.execution.os.replace", flaky_replace)

    runner._atomic_write_json(target, {"ok": True})

    assert attempts == 2
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}


def test_runner_recovers_stale_same_host_lock(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    (output_dir / ".run.lock").write_text(
        json.dumps(
            {
                "pid": 999_999_999,
                "hostname": socket.gethostname(),
                "created_at": "2000-01-01T00:00:00+00:00",
            }
        )
    )
    manifest = _manifest(
        _python_unit(
            "case-a",
            "import json; print(json.dumps({'done': True}))",
        )
    )

    summary = ResumableExperimentRunner(output_dir).run(manifest)

    assert summary.n_succeeded == 1
    owner = json.loads((output_dir / ".run.lock").read_text())
    assert owner["pid"] == os.getpid()


def test_heartbeat_updates_while_unit_is_running(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    manifest = _manifest(
        _python_unit(
            "heartbeat-case",
            (
                "import json, time; time.sleep(0.25); "
                "print(json.dumps({'done': True}))"
            ),
        )
    )
    runner = ResumableExperimentRunner(
        output_dir,
        heartbeat_interval_seconds=0.02,
    )
    errors: list[BaseException] = []

    def execute() -> None:
        try:
            runner.run(manifest)
        except BaseException as exc:  # pragma: no cover - assertion aid
            errors.append(exc)

    thread = threading.Thread(target=execute)
    thread.start()
    heartbeat_path = output_dir / "heartbeat.json"
    deadline = time.time() + 1.0
    while not heartbeat_path.exists() and time.time() < deadline:
        time.sleep(0.01)
    first_update = json.loads(heartbeat_path.read_text())["updated_at"]
    time.sleep(0.08)
    second_update = json.loads(heartbeat_path.read_text())["updated_at"]
    assert thread.is_alive()
    assert second_update != first_update
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert errors == []


def test_runner_limits_json_payload_size(tmp_path: Path) -> None:
    manifest = _manifest(
        _python_unit(
            "verbose-case",
            "import json; print(json.dumps({'text': 'x' * 1000}))",
        )
    )

    summary = ResumableExperimentRunner(
        tmp_path / "run",
        max_payload_bytes=100,
    ).run(manifest)
    result = _result(tmp_path / "run", "verbose-case")

    assert summary.n_failed == 1
    assert "payload limit" in result["parse_error"]


def test_runner_caps_subprocess_logs_during_execution(tmp_path: Path) -> None:
    manifest = _manifest(
        _python_unit(
            "noisy-case",
            "import sys; sys.stdout.write('x' * 10000)",
        )
    )

    summary = ResumableExperimentRunner(
        tmp_path / "run",
        max_stdout_bytes=100,
        terminate_grace_seconds=0.1,
    ).run(manifest)
    result = _result(tmp_path / "run", "noisy-case")
    stdout_path = Path(result["attempt_history"][0]["stdout_path"])

    assert summary.n_failed == 1
    assert result["attempt_history"][0]["output_overflow"] is True
    assert stdout_path.stat().st_size == 100


def test_invalid_utf8_is_recorded_as_attempt_failure(tmp_path: Path) -> None:
    manifest = _manifest(
        _python_unit(
            "binary-case",
            "import sys; sys.stdout.buffer.write(b'\\xff')",
        )
    )

    summary = ResumableExperimentRunner(tmp_path / "run").run(manifest)
    result = _result(tmp_path / "run", "binary-case")

    assert summary.n_failed == 1
    assert "valid UTF-8" in result["parse_error"]


def test_results_jsonl_is_sorted_atomic_and_collision_safe(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        _python_unit(
            "a/b",
            "import json; print(json.dumps({'id': 'slash'}))",
        ),
        _python_unit(
            "a?b",
            "import json; print(json.dumps({'id': 'question'}))",
        ),
    )
    output_dir = tmp_path / "run"

    summary = ResumableExperimentRunner(
        output_dir,
        max_workers=2,
    ).run(manifest)
    lines = [
        json.loads(line)
        for line in Path(summary.aggregate_jsonl).read_text().splitlines()
    ]

    assert [line["unit_id"] for line in lines] == ["a/b", "a?b"]
    assert len(list((output_dir / "units").glob("*.json"))) == 2
    assert not list(output_dir.rglob("*.tmp"))
    heartbeat = json.loads(Path(summary.heartbeat).read_text())
    assert heartbeat["state"] == "completed"
    assert heartbeat["pending"] == 0
    assert heartbeat["experiment_id"] == "longrun-test"


def test_resume_reconciles_and_terminates_interrupted_attempt(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "run"
    sentinel = tmp_path / "interrupted-orphan.txt"
    target_code = (
        "import pathlib, time; "
        "time.sleep(0.5); "
        f"pathlib.Path({str(sentinel)!r}).write_text('orphaned')"
    )
    runner_code = (
        "from evoforge.benchmark.execution import "
        "ExperimentManifest, ExperimentUnit, ResumableExperimentRunner; "
        f"unit=ExperimentUnit(unit_id='crash-case', "
        f"argv=[{sys.executable!r}, '-c', {target_code!r}], "
        "timeout_seconds=5, max_retries=0); "
        "manifest=ExperimentManifest(experiment_id='longrun-test', "
        "metadata={'frozen': True}, units=[unit]); "
        f"ResumableExperimentRunner({str(output_dir)!r}, "
        "terminate_grace_seconds=0.1).run(manifest)"
    )
    runner_process = subprocess.Popen(
        [sys.executable, "-c", runner_code],
        cwd=Path.cwd(),
        env=dict(os.environ),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    attempts_dir = output_dir / "attempts"
    deadline = time.time() + 2.0
    journal_path: Path | None = None
    while time.time() < deadline:
        journals = list(attempts_dir.glob("*.json")) if attempts_dir.exists() else []
        if journals:
            journal = json.loads(journals[0].read_text())
            if journal["state"] in {"running", "acknowledged"}:
                journal_path = journals[0]
                break
        time.sleep(0.01)
    assert journal_path is not None
    runner_process.terminate()
    runner_process.wait(timeout=2)

    manifest = _manifest(
        _python_unit(
            "crash-case",
            target_code,
            timeout_seconds=5,
        )
    )
    summary = ResumableExperimentRunner(
        output_dir,
        terminate_grace_seconds=0.1,
    ).run(manifest)
    time.sleep(0.6)
    result = _result(output_dir, "crash-case")

    assert summary.n_failed == 1
    assert result["attempt_history"][0]["status"] == (
        ExperimentAttemptStatus.INTERRUPTED.value
    )
    assert not sentinel.exists()
    assert not journal_path.exists()
