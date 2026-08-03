"""Process-isolated, resumable execution for long-running experiments."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import json
import math
import os
import platform
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt
else:
    import fcntl


def _lock_file(handle: Any) -> None:
    if os.name == "nt":
        handle.seek(0)
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write("\0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError from exc
        return
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle: Any) -> None:
    if os.name == "nt":
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


_DEFAULT_INHERITED_ENV_KEYS = [
    "ALL_PROXY",
    "APPDATA",
    "CONDA_PREFIX",
    "CURL_CA_BUNDLE",
    "DYLD_LIBRARY_PATH",
    "HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LD_LIBRARY_PATH",
    "LOCALAPPDATA",
    "NO_PROXY",
    "PATH",
    "PYTHONPATH",
    "REQUESTS_CA_BUNDLE",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "TZ",
    "USERPROFILE",
    "VIRTUAL_ENV",
    "WINDIR",
]


class ExperimentUnit(BaseModel):
    """One independently retryable experiment shard."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str
    argv: list[str]
    timeout_seconds: float = Field(
        default=900.0,
        gt=0,
        allow_inf_nan=False,
    )
    max_retries: int = Field(default=1, ge=0)
    cwd: Optional[str] = None
    env: Optional[dict[str, str]] = None
    inherit_env_keys: list[str] = Field(
        default_factory=lambda: list(_DEFAULT_INHERITED_ENV_KEYS)
    )
    environment_sha256: Optional[str] = None
    expect_json: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("unit_id")
    @classmethod
    def _validate_unit_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("unit_id must be non-empty.")
        return value

    @field_validator("argv")
    @classmethod
    def _validate_argv(cls, value: list[str]) -> list[str]:
        if not value or not value[0]:
            raise ValueError("argv must contain an executable.")
        return value

    @field_validator("inherit_env_keys")
    @classmethod
    def _validate_inherit_env_keys(cls, value: list[str]) -> list[str]:
        if any(not key.strip() for key in value):
            raise ValueError("Inherited environment keys must be non-empty.")
        if len(value) != len(set(value)):
            raise ValueError("Inherited environment keys must be unique.")
        return value


class ExperimentManifest(BaseModel):
    """Frozen protocol for one long-running experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    protocol_version: str = "1"
    units: list[ExperimentUnit]
    metadata: dict[str, Any] = Field(default_factory=dict)
    execution: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now)
    digest: Optional[str] = None
    integrity_digest: Optional[str] = None

    @field_validator("units")
    @classmethod
    def _validate_units(cls, units: list[ExperimentUnit]) -> list[ExperimentUnit]:
        if not units:
            raise ValueError("An experiment manifest requires at least one unit.")
        unit_ids = [unit.unit_id for unit in units]
        if len(set(unit_ids)) != len(unit_ids):
            raise ValueError("Experiment unit IDs must be unique.")
        return units

    def computed_digest(self) -> str:
        """Hash the execution semantics while ignoring creation time."""

        payload = self.model_dump(
            mode="json",
            exclude={"created_at", "digest", "integrity_digest"},
        )
        return sha256(_canonical_bytes(payload)).hexdigest()

    def with_digest(self) -> "ExperimentManifest":
        return self.model_copy(update={"digest": self.computed_digest()})

    def computed_integrity_digest(self) -> str:
        """Hash every persisted field except the integrity hash itself."""

        payload = self.model_dump(mode="json", exclude={"integrity_digest"})
        return sha256(_canonical_bytes(payload)).hexdigest()

    def with_integrity_digest(self) -> "ExperimentManifest":
        return self.model_copy(
            update={"integrity_digest": self.computed_integrity_digest()}
        )


class ExperimentAttemptStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    INTERRUPTED = "interrupted"


class ExperimentUnitStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class ExperimentAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(ge=1)
    attempt_id: str
    status: ExperimentAttemptStatus
    started_at: str
    ended_at: str
    duration_seconds: float = Field(ge=0)
    exit_code: Optional[int] = None
    timed_out: bool = False
    output_overflow: bool = False
    containment_breach: bool = False
    stdout_tail: str = ""
    stderr_tail: str = ""
    stdout_path: str
    stderr_path: str
    stdout_sha256: str
    stderr_sha256: str


class ExperimentUnitResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    manifest_digest: str
    unit_id: str
    status: ExperimentUnitStatus
    attempts: int = Field(ge=1)
    started_at: str
    ended_at: str
    duration_seconds: float = Field(ge=0)
    payload: Any = None
    parse_error: Optional[str] = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    attempt_history: list[ExperimentAttempt] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    integrity_digest: Optional[str] = None

    def computed_integrity_digest(self) -> str:
        payload = self.model_dump(mode="json", exclude={"integrity_digest"})
        return sha256(_canonical_bytes(payload)).hexdigest()

    def with_integrity_digest(self) -> "ExperimentUnitResult":
        return self.model_copy(
            update={"integrity_digest": self.computed_integrity_digest()}
        )


class ExperimentRunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    manifest_digest: str
    output_dir: str
    aggregate_jsonl: str
    heartbeat: str
    n_units: int
    n_succeeded: int
    n_failed: int
    n_timed_out: int
    n_reused: int = 0

    @property
    def complete(self) -> bool:
        return self.n_units == self.n_succeeded + self.n_failed + self.n_timed_out

    @property
    def results_jsonl(self) -> str:
        """Backward-compatible name for the deterministic aggregate."""

        return self.aggregate_jsonl


class _AttemptJournal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    manifest_digest: str
    unit_id: str
    attempt: int
    attempt_id: str
    started_at: str
    state: str
    hostname: str
    pid: Optional[int] = None
    process_group_id: Optional[int] = None
    process_start_token: Optional[str] = None
    stdout_path: str
    stderr_path: str
    integrity_digest: Optional[str] = None

    def computed_integrity_digest(self) -> str:
        payload = self.model_dump(mode="json", exclude={"integrity_digest"})
        return sha256(_canonical_bytes(payload)).hexdigest()

    def with_integrity_digest(self) -> "_AttemptJournal":
        return self.model_copy(
            update={"integrity_digest": self.computed_integrity_digest()}
        )


@dataclass(frozen=True)
class _ResultIndex:
    path: Path
    status: ExperimentUnitStatus
    attempts: int


@dataclass(frozen=True)
class _AttemptOutcome:
    attempt: ExperimentAttempt
    payload: Any
    parse_error: Optional[str]
    journal_path: Path


@dataclass
class _StreamCapture:
    path: Path
    limit_bytes: int
    bytes_seen: int = 0
    overflow: bool = False
    error: Optional[str] = None


class ResumableExperimentRunner:
    """Execute a frozen manifest with bounded, atomic, resumable units."""

    _TAIL_BYTES = 4000
    _POLL_SECONDS = 0.02

    def __init__(
        self,
        output_dir: str | Path,
        max_workers: int = 1,
        heartbeat_interval_seconds: float = 15.0,
        terminate_grace_seconds: float = 2.0,
        max_payload_bytes: int = 5_000_000,
        max_stdout_bytes: int = 5_000_000,
        max_stderr_bytes: int = 5_000_000,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1.")
        if (
            not math.isfinite(heartbeat_interval_seconds)
            or heartbeat_interval_seconds <= 0
        ):
            raise ValueError("heartbeat_interval_seconds must be positive.")
        if (
            not math.isfinite(terminate_grace_seconds)
            or terminate_grace_seconds <= 0
        ):
            raise ValueError("terminate_grace_seconds must be positive.")
        if max_payload_bytes < 1:
            raise ValueError("max_payload_bytes must be positive.")
        if max_stdout_bytes < 1 or max_stderr_bytes < 1:
            raise ValueError("Output limits must be positive.")
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.results_dir = self.output_dir / "units"
        self.logs_dir = self.output_dir / "logs"
        self.attempts_dir = self.output_dir / "attempts"
        self.manifest_path = self.output_dir / "manifest.json"
        self.aggregate_path = self.output_dir / "results.jsonl"
        self.heartbeat_path = self.output_dir / "heartbeat.json"
        self.lock_path = self.output_dir / ".run.lock"
        self.max_workers = max_workers
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.terminate_grace_seconds = terminate_grace_seconds
        self.max_payload_bytes = max_payload_bytes
        self.max_stdout_bytes = max_stdout_bytes
        self.max_stderr_bytes = max_stderr_bytes

    def run(self, manifest: ExperimentManifest) -> ExperimentRunSummary:
        """Run incomplete units and reuse only verified completed results."""

        self._prepare_directories()
        with self._run_lock():
            prepared = self._prepare_manifest(manifest)
            frozen = self._freeze_manifest(prepared)
            result_index = self._load_result_index(frozen)
            result_index = self._recover_interrupted_attempts(
                frozen,
                result_index,
            )
            states = {
                unit_id: index.status.value
                for unit_id, index in result_index.items()
            }
            state_lock = threading.Lock()
            stop_heartbeat = threading.Event()
            heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                args=(frozen, states, state_lock, stop_heartbeat),
                name=f"evoforge-heartbeat-{frozen.experiment_id}",
                daemon=True,
            )
            self._write_heartbeat(frozen, states, "running")
            heartbeat_thread.start()
            n_reused = sum(
                self._is_reusable(unit, result_index.get(unit.unit_id))
                for unit in frozen.units
            )
            try:
                pending = [
                    unit
                    for unit in frozen.units
                    if not self._is_reusable(unit, result_index.get(unit.unit_id))
                ]
                self._execute_pending(
                    frozen,
                    pending,
                    result_index,
                    states,
                    state_lock,
                )
            finally:
                stop_heartbeat.set()
                heartbeat_thread.join(
                    timeout=max(1.0, self.heartbeat_interval_seconds * 2)
                )

            self._write_aggregate(frozen, result_index)
            self._write_heartbeat(frozen, states, "completed")
            return self._summary(frozen, result_index, n_reused)

    def _prepare_directories(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.attempts_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_manifest(self, manifest: ExperimentManifest) -> ExperimentManifest:
        units = [self._resolve_unit(unit) for unit in manifest.units]
        wrapper_path = Path(__file__).with_name("_attempt_wrapper.py")
        source_digest = sha256()
        source_digest.update(Path(__file__).read_bytes())
        source_digest.update(wrapper_path.read_bytes())
        execution = {
            "runner_schema_version": 2,
            "runner_source_sha256": source_digest.hexdigest(),
            "max_workers": self.max_workers,
            "terminate_grace_seconds": self.terminate_grace_seconds,
            "max_payload_bytes": self.max_payload_bytes,
            "max_stdout_bytes": self.max_stdout_bytes,
            "max_stderr_bytes": self.max_stderr_bytes,
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
        }
        return manifest.model_copy(
            update={
                "units": units,
                "execution": execution,
                "digest": None,
                "integrity_digest": None,
            }
        )

    def _resolve_unit(self, unit: ExperimentUnit) -> ExperimentUnit:
        cwd = Path(unit.cwd or Path.cwd()).expanduser().resolve()
        environment = self._effective_environment(unit)
        executable = unit.argv[0]
        resolved_executable: Optional[str]
        if os.path.sep in executable:
            executable_path = Path(executable).expanduser()
            if not executable_path.is_absolute():
                executable_path = cwd / executable_path
            resolved_executable = str(executable_path.resolve())
        else:
            resolved_executable = shutil.which(
                executable,
                path=environment.get("PATH"),
            )
            if resolved_executable is None:
                raise ValueError(
                    f"Executable {executable!r} for unit {unit.unit_id!r} "
                    "could not be resolved."
                )
        environment_digest = sha256(
            _canonical_bytes(sorted(environment.items()))
        ).hexdigest()
        return unit.model_copy(
            update={
                "argv": [resolved_executable, *unit.argv[1:]],
                "cwd": str(cwd),
                "environment_sha256": environment_digest,
            }
        )

    def _freeze_manifest(
        self,
        manifest: ExperimentManifest,
    ) -> ExperimentManifest:
        expected = manifest.with_digest()
        if self.manifest_path.exists():
            stored = ExperimentManifest.model_validate_json(
                self.manifest_path.read_text(encoding="utf-8")
            )
            if (
                stored.integrity_digest is None
                or stored.integrity_digest != stored.computed_integrity_digest()
                or stored.digest is None
                or stored.digest != stored.computed_digest()
            ):
                raise ValueError(
                    "The output directory contains a corrupted experiment manifest."
                )
            if stored.digest != expected.digest:
                raise ValueError(
                    "The output directory is already bound to a different "
                    "experiment manifest or execution environment."
                )
            return stored
        frozen = expected.with_integrity_digest()
        self._atomic_write_json(self.manifest_path, frozen.model_dump(mode="json"))
        return frozen

    def _load_result_index(
        self,
        manifest: ExperimentManifest,
    ) -> dict[str, _ResultIndex]:
        expected_units = {unit.unit_id: unit for unit in manifest.units}
        result_index: dict[str, _ResultIndex] = {}
        for path in sorted(self.results_dir.glob("*.json")):
            result = ExperimentUnitResult.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            unit = expected_units.get(result.unit_id)
            if unit is None:
                raise ValueError(
                    f"Result artifact {path} references unknown unit "
                    f"{result.unit_id!r}."
                )
            expected_path = self._result_path(unit.unit_id)
            if path != expected_path:
                raise ValueError(
                    f"Result artifact for {unit.unit_id!r} is stored at an "
                    "unexpected path."
                )
            self._validate_result(result, manifest, unit, expected_path)
            result_index[result.unit_id] = _ResultIndex(
                path=expected_path,
                status=result.status,
                attempts=result.attempts,
            )
        return result_index

    def _load_result(
        self,
        manifest: ExperimentManifest,
        unit: ExperimentUnit,
        index: _ResultIndex,
    ) -> ExperimentUnitResult:
        result = ExperimentUnitResult.model_validate_json(
            index.path.read_text(encoding="utf-8")
        )
        self._validate_result(result, manifest, unit, index.path)
        return result

    def _validate_result(
        self,
        result: ExperimentUnitResult,
        manifest: ExperimentManifest,
        unit: ExperimentUnit,
        path: Path,
    ) -> None:
        if (
            result.integrity_digest is None
            or result.integrity_digest != result.computed_integrity_digest()
        ):
            raise ValueError(f"Result artifact {path} failed its integrity check.")
        if result.experiment_id != manifest.experiment_id:
            raise ValueError(f"Result artifact {path} has the wrong experiment ID.")
        if result.manifest_digest != manifest.digest:
            raise ValueError(f"Result artifact {path} has the wrong manifest digest.")
        if result.unit_id != unit.unit_id:
            raise ValueError(f"Result artifact {path} has the wrong unit ID.")
        if result.attempts != len(result.attempt_history):
            raise ValueError(
                f"Result artifact {path} has inconsistent attempt counts."
            )
        if result.attempts > unit.max_retries + 1:
            raise ValueError(f"Result artifact {path} exceeds the retry budget.")
        expected_numbers = list(range(1, result.attempts + 1))
        actual_numbers = [
            attempt.attempt for attempt in result.attempt_history
        ]
        if actual_numbers != expected_numbers:
            raise ValueError(
                f"Result artifact {path} has non-sequential attempts."
            )
        attempt_ids = [
            attempt.attempt_id for attempt in result.attempt_history
        ]
        if len(attempt_ids) != len(set(attempt_ids)):
            raise ValueError(f"Result artifact {path} repeats attempt IDs.")

        for attempt in result.attempt_history:
            self._validate_attempt_logs(attempt, path)
            if attempt.timed_out != (
                attempt.status == ExperimentAttemptStatus.TIMED_OUT
            ):
                raise ValueError(
                    f"Result artifact {path} has inconsistent timeout state."
                )
            if (
                attempt.status == ExperimentAttemptStatus.SUCCEEDED
                and attempt.exit_code != 0
            ):
                raise ValueError(
                    f"Result artifact {path} records an invalid successful attempt."
                )
            if (
                attempt.containment_breach
                and attempt.status != ExperimentAttemptStatus.FAILED
            ):
                raise ValueError(
                    f"Result artifact {path} has invalid containment state."
                )

        last_attempt = result.attempt_history[-1]
        expected_status = self._unit_status(last_attempt.status)
        if result.status != expected_status:
            raise ValueError(
                f"Result artifact {path} has an inconsistent terminal status."
            )
        if result.stdout_tail != last_attempt.stdout_tail:
            raise ValueError(f"Result artifact {path} has a stale stdout tail.")
        if result.stderr_tail != last_attempt.stderr_tail:
            raise ValueError(f"Result artifact {path} has a stale stderr tail.")
        if result.started_at != result.attempt_history[0].started_at:
            raise ValueError(f"Result artifact {path} has a stale start time.")
        if result.ended_at != last_attempt.ended_at:
            raise ValueError(f"Result artifact {path} has a stale end time.")
        if result.status == ExperimentUnitStatus.SUCCEEDED:
            if result.parse_error is not None:
                raise ValueError(
                    f"Successful result artifact {path} has a parse error."
                )
            if unit.expect_json and result.payload is None:
                raise ValueError(
                    f"Successful result artifact {path} has no JSON payload."
                )
        elif result.payload is not None:
            raise ValueError(
                f"Unsuccessful result artifact {path} contains a payload."
            )

    def _validate_attempt_logs(
        self,
        attempt: ExperimentAttempt,
        result_path: Path,
    ) -> None:
        for log_path_text, expected_digest in (
            (attempt.stdout_path, attempt.stdout_sha256),
            (attempt.stderr_path, attempt.stderr_sha256),
        ):
            log_path = Path(log_path_text)
            try:
                log_path.resolve().relative_to(self.logs_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Result artifact {result_path} references a log outside "
                    "the experiment directory."
                ) from exc
            if not log_path.is_file():
                raise ValueError(
                    f"Result artifact {result_path} references a missing log."
                )
            if _sha256_file(log_path) != expected_digest:
                raise ValueError(
                    f"Result artifact {result_path} references a corrupted log."
                )

    def _recover_interrupted_attempts(
        self,
        manifest: ExperimentManifest,
        result_index: dict[str, _ResultIndex],
    ) -> dict[str, _ResultIndex]:
        units = {unit.unit_id: unit for unit in manifest.units}
        for journal_path in sorted(self.attempts_dir.glob("*.json")):
            journal = self._load_journal(journal_path)
            unit = units.get(journal.unit_id)
            if unit is None:
                raise ValueError(
                    f"Attempt journal {journal_path} references an unknown unit."
                )
            if (
                journal.experiment_id != manifest.experiment_id
                or journal.manifest_digest != manifest.digest
            ):
                raise ValueError(
                    f"Attempt journal {journal_path} belongs to another manifest."
                )
            previous_index = result_index.get(unit.unit_id)
            previous = (
                self._load_result(manifest, unit, previous_index)
                if previous_index is not None
                else None
            )
            previous_attempts = previous.attempts if previous else 0
            if journal.attempt <= previous_attempts:
                if previous is None:
                    raise ValueError(
                        f"Attempt journal {journal_path} has invalid history."
                    )
                known = previous.attempt_history[journal.attempt - 1]
                if known.attempt_id != journal.attempt_id:
                    raise ValueError(
                        f"Attempt journal {journal_path} conflicts with a "
                        "completed attempt."
                    )
                journal_path.unlink()
                continue
            if journal.attempt != previous_attempts + 1:
                raise ValueError(
                    f"Attempt journal {journal_path} creates an attempt gap."
                )
            if journal.hostname != socket.gethostname():
                raise RuntimeError(
                    f"Interrupted attempt {journal.attempt_id} belongs to host "
                    f"{journal.hostname}; refusing to duplicate it."
                )
            if (
                journal.pid is not None
                and journal.process_group_id is not None
                and journal.process_start_token is not None
                and self._process_start_token(journal.pid)
                == journal.process_start_token
            ):
                self._terminate_process_group(journal.process_group_id)

            stdout_path = self._validated_journal_log_path(
                journal.stdout_path,
                journal_path,
            )
            stderr_path = self._validated_journal_log_path(
                journal.stderr_path,
                journal_path,
            )
            started = datetime.fromisoformat(journal.started_at)
            ended_at = _utc_now()
            duration = max(
                0.0,
                (datetime.fromisoformat(ended_at) - started).total_seconds(),
            )
            interrupted = ExperimentAttempt(
                attempt=journal.attempt,
                attempt_id=journal.attempt_id,
                status=ExperimentAttemptStatus.INTERRUPTED,
                started_at=journal.started_at,
                ended_at=ended_at,
                duration_seconds=duration,
                stdout_tail=self._tail(stdout_path),
                stderr_tail=self._tail(stderr_path),
                stdout_path=str(stdout_path),
                stderr_path=str(stderr_path),
                stdout_sha256=_sha256_file(stdout_path),
                stderr_sha256=_sha256_file(stderr_path),
            )
            history = [
                *(previous.attempt_history if previous else []),
                interrupted,
            ]
            recovered = ExperimentUnitResult(
                experiment_id=manifest.experiment_id,
                manifest_digest=manifest.digest or "",
                unit_id=unit.unit_id,
                status=ExperimentUnitStatus.FAILED,
                attempts=journal.attempt,
                started_at=history[0].started_at,
                ended_at=ended_at,
                duration_seconds=sum(
                    attempt.duration_seconds for attempt in history
                ),
                parse_error="The runner stopped before this attempt completed.",
                stdout_tail=interrupted.stdout_tail,
                stderr_tail=interrupted.stderr_tail,
                attempt_history=history,
                metadata=unit.metadata,
            )
            persisted = self._persist_result(recovered)
            journal_path.unlink()
            result_index[unit.unit_id] = _ResultIndex(
                path=self._result_path(unit.unit_id),
                status=persisted.status,
                attempts=persisted.attempts,
            )
        return result_index

    def _load_journal(self, path: Path) -> _AttemptJournal:
        journal = _AttemptJournal.model_validate_json(
            path.read_text(encoding="utf-8")
        )
        if (
            journal.integrity_digest is None
            or journal.integrity_digest != journal.computed_integrity_digest()
        ):
            raise ValueError(f"Attempt journal {path} failed its integrity check.")
        return journal

    def _validated_journal_log_path(
        self,
        path_text: str,
        journal_path: Path,
    ) -> Path:
        path = Path(path_text)
        try:
            path.resolve().relative_to(self.logs_dir)
        except ValueError as exc:
            raise ValueError(
                f"Attempt journal {journal_path} references an external log."
            ) from exc
        if not path.exists():
            path.touch(exist_ok=False)
        return path

    def _execute_pending(
        self,
        manifest: ExperimentManifest,
        pending: list[ExperimentUnit],
        result_index: dict[str, _ResultIndex],
        states: dict[str, str],
        state_lock: threading.Lock,
    ) -> None:
        units = iter(pending)
        futures: dict[Future[ExperimentUnitResult], ExperimentUnit] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for _ in range(self.max_workers):
                unit = next(units, None)
                if unit is None:
                    break
                self._submit_unit(
                    executor,
                    futures,
                    manifest,
                    unit,
                    result_index,
                    states,
                    state_lock,
                )

            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    unit = futures.pop(future)
                    result = future.result()
                    result_index[unit.unit_id] = _ResultIndex(
                        path=self._result_path(unit.unit_id),
                        status=result.status,
                        attempts=result.attempts,
                    )
                    with state_lock:
                        states[unit.unit_id] = result.status.value
                        heartbeat_states = dict(states)
                    self._write_heartbeat(
                        manifest,
                        heartbeat_states,
                        "running",
                    )
                    next_unit = next(units, None)
                    if next_unit is not None:
                        self._submit_unit(
                            executor,
                            futures,
                            manifest,
                            next_unit,
                            result_index,
                            states,
                            state_lock,
                        )

    def _submit_unit(
        self,
        executor: ThreadPoolExecutor,
        futures: dict[Future[ExperimentUnitResult], ExperimentUnit],
        manifest: ExperimentManifest,
        unit: ExperimentUnit,
        result_index: dict[str, _ResultIndex],
        states: dict[str, str],
        state_lock: threading.Lock,
    ) -> None:
        previous_index = result_index.get(unit.unit_id)
        previous = (
            self._load_result(manifest, unit, previous_index)
            if previous_index is not None
            else None
        )
        with state_lock:
            states[unit.unit_id] = "running"
        future = executor.submit(self._run_unit, manifest, unit, previous)
        futures[future] = unit

    def _is_reusable(
        self,
        unit: ExperimentUnit,
        index: _ResultIndex | None,
    ) -> bool:
        if index is None:
            return False
        if index.status == ExperimentUnitStatus.SUCCEEDED:
            return True
        return index.attempts >= unit.max_retries + 1

    def _run_unit(
        self,
        manifest: ExperimentManifest,
        unit: ExperimentUnit,
        previous: ExperimentUnitResult | None,
    ) -> ExperimentUnitResult:
        history = list(previous.attempt_history) if previous else []
        payload = previous.payload if previous else None
        parse_error = previous.parse_error if previous else None
        final_status = previous.status if previous else ExperimentUnitStatus.FAILED
        max_attempts = unit.max_retries + 1
        start_attempt = len(history) + 1

        for attempt_number in range(start_attempt, max_attempts + 1):
            outcome = self._run_attempt(
                manifest,
                unit,
                attempt_number,
            )
            history.append(outcome.attempt)
            payload = outcome.payload
            parse_error = outcome.parse_error
            final_status = self._unit_status(outcome.attempt.status)
            result = ExperimentUnitResult(
                experiment_id=manifest.experiment_id,
                manifest_digest=manifest.digest or "",
                unit_id=unit.unit_id,
                status=final_status,
                attempts=len(history),
                started_at=history[0].started_at,
                ended_at=history[-1].ended_at,
                duration_seconds=sum(item.duration_seconds for item in history),
                payload=(
                    payload
                    if final_status == ExperimentUnitStatus.SUCCEEDED
                    else None
                ),
                parse_error=parse_error,
                stdout_tail=history[-1].stdout_tail,
                stderr_tail=history[-1].stderr_tail,
                attempt_history=history,
                metadata=unit.metadata,
            )
            persisted = self._persist_result(result)
            outcome.journal_path.unlink()
            if final_status == ExperimentUnitStatus.SUCCEEDED:
                return persisted
            if outcome.attempt.containment_breach:
                return persisted

        return self._persist_result(
            ExperimentUnitResult(
                experiment_id=manifest.experiment_id,
                manifest_digest=manifest.digest or "",
                unit_id=unit.unit_id,
                status=final_status,
                attempts=len(history),
                started_at=history[0].started_at,
                ended_at=history[-1].ended_at,
                duration_seconds=sum(item.duration_seconds for item in history),
                payload=None,
                parse_error=parse_error,
                stdout_tail=history[-1].stdout_tail,
                stderr_tail=history[-1].stderr_tail,
                attempt_history=history,
                metadata=unit.metadata,
            )
        )

    def _run_attempt(
        self,
        manifest: ExperimentManifest,
        unit: ExperimentUnit,
        attempt_number: int,
    ) -> _AttemptOutcome:
        started_at = _utc_now()
        started_monotonic = time.monotonic()
        attempt_id = uuid.uuid4().hex
        safe_unit_id = self._safe_id(unit.unit_id)
        stdout_path = (
            self.logs_dir
            / f"{safe_unit_id}-attempt-{attempt_number:04d}-{attempt_id}.stdout.log"
        )
        stderr_path = (
            self.logs_dir
            / f"{safe_unit_id}-attempt-{attempt_number:04d}-{attempt_id}.stderr.log"
        )
        stdout_path.touch(exist_ok=False)
        stderr_path.touch(exist_ok=False)
        journal_path = self.attempts_dir / f"{attempt_id}.json"
        journal = _AttemptJournal(
            experiment_id=manifest.experiment_id,
            manifest_digest=manifest.digest or "",
            unit_id=unit.unit_id,
            attempt=attempt_number,
            attempt_id=attempt_id,
            started_at=started_at,
            state="starting",
            hostname=socket.gethostname(),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
        ).with_integrity_digest()
        self._atomic_write_json(
            journal_path,
            journal.model_dump(mode="json"),
            create_only=True,
        )

        environment = self._effective_environment(unit)
        environment_digest = sha256(
            _canonical_bytes(sorted(environment.items()))
        ).hexdigest()
        if environment_digest != unit.environment_sha256:
            raise RuntimeError(
                f"Environment changed after manifest freeze for {unit.unit_id!r}."
            )
        environment.update(
            {
                "EVOFORGE_ATTEMPT": str(attempt_number),
                "EVOFORGE_ATTEMPT_ID": attempt_id,
                "EVOFORGE_EXPERIMENT_ID": manifest.experiment_id,
                "EVOFORGE_MANIFEST_DIGEST": manifest.digest or "",
                "EVOFORGE_UNIT_ID": unit.unit_id,
            }
        )

        stdout_capture = _StreamCapture(stdout_path, self.max_stdout_bytes)
        stderr_capture = _StreamCapture(stderr_path, self.max_stderr_bytes)
        wrapper_path = Path(__file__).with_name("_attempt_wrapper.py")
        wrapper_argv = [
            sys.executable,
            str(wrapper_path),
            str(journal_path),
            str(os.getpid()),
            *unit.argv,
        ]
        process: subprocess.Popen[bytes] | None = None
        timed_out = False
        containment_breach = False
        process_group_options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        try:
            process = subprocess.Popen(
                wrapper_argv,
                cwd=unit.cwd,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **process_group_options,
            )
            process_group_id = self._acknowledge_wrapper(journal_path, process)
            if process.stdout is None or process.stderr is None:
                raise RuntimeError("Subprocess output pipes were not created.")
            timed_out, containment_breach = self._capture_process_output(
                process,
                stdout_capture,
                stderr_capture,
                started_monotonic + unit.timeout_seconds,
                process_group_id,
            )
        except (OSError, RuntimeError) as exc:
            if process is not None:
                self._terminate_process_group(process.pid, process)
                process.wait()
                if process.stdout is not None:
                    process.stdout.close()
                if process.stderr is not None:
                    process.stderr.close()
            return self._failed_attempt_outcome(
                attempt_number=attempt_number,
                attempt_id=attempt_id,
                started_at=started_at,
                started_monotonic=started_monotonic,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                journal_path=journal_path,
                error=f"Could not execute subprocess: {exc}",
            )

        ended_at = _utc_now()
        duration = time.monotonic() - started_monotonic
        stdout_tail = self._tail(stdout_path)
        stderr_tail = self._tail(stderr_path)
        exit_code = process.returncode if process is not None else None
        payload: Any = None
        parse_error: Optional[str] = None
        output_overflow = stdout_capture.overflow or stderr_capture.overflow
        capture_errors = [
            capture.error
            for capture in (stdout_capture, stderr_capture)
            if capture.error is not None
        ]

        if timed_out:
            status = ExperimentAttemptStatus.TIMED_OUT
            parse_error = (
                f"Subprocess exceeded timeout of {unit.timeout_seconds} seconds."
            )
        elif capture_errors:
            status = ExperimentAttemptStatus.FAILED
            parse_error = "; ".join(capture_errors)
        elif output_overflow:
            status = ExperimentAttemptStatus.FAILED
            parse_error = "Subprocess output exceeded the configured log limit."
        elif exit_code != 0:
            status = ExperimentAttemptStatus.FAILED
            parse_error = f"Subprocess exited with code {exit_code}."
        elif unit.expect_json:
            payload, parse_error = self._parse_json_payload(stdout_path)
            status = (
                ExperimentAttemptStatus.SUCCEEDED
                if parse_error is None
                else ExperimentAttemptStatus.FAILED
            )
        else:
            status = ExperimentAttemptStatus.SUCCEEDED

        attempt = ExperimentAttempt(
            attempt=attempt_number,
            attempt_id=attempt_id,
            status=status,
            started_at=started_at,
            ended_at=ended_at,
            duration_seconds=duration,
            exit_code=exit_code,
            timed_out=timed_out,
            output_overflow=output_overflow,
            containment_breach=containment_breach,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            stdout_sha256=_sha256_file(stdout_path),
            stderr_sha256=_sha256_file(stderr_path),
        )
        return _AttemptOutcome(
            attempt=attempt,
            payload=payload,
            parse_error=parse_error,
            journal_path=journal_path,
        )

    def _failed_attempt_outcome(
        self,
        *,
        attempt_number: int,
        attempt_id: str,
        started_at: str,
        started_monotonic: float,
        stdout_path: Path,
        stderr_path: Path,
        journal_path: Path,
        error: str,
    ) -> _AttemptOutcome:
        attempt = ExperimentAttempt(
            attempt=attempt_number,
            attempt_id=attempt_id,
            status=ExperimentAttemptStatus.FAILED,
            started_at=started_at,
            ended_at=_utc_now(),
            duration_seconds=time.monotonic() - started_monotonic,
            stdout_tail=self._tail(stdout_path),
            stderr_tail=self._tail(stderr_path),
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            stdout_sha256=_sha256_file(stdout_path),
            stderr_sha256=_sha256_file(stderr_path),
        )
        return _AttemptOutcome(
            attempt=attempt,
            payload=None,
            parse_error=error,
            journal_path=journal_path,
        )

    def _acknowledge_wrapper(
        self,
        path: Path,
        process: subprocess.Popen[bytes],
    ) -> int:
        deadline = time.monotonic() + min(5.0, self.terminate_grace_seconds + 1.0)
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    "Attempt wrapper exited before acknowledging containment."
                )
            try:
                journal = self._load_journal(path)
            except OSError:
                time.sleep(0.01)
                continue
            if (
                journal.state == "running"
                and journal.pid is not None
                and journal.process_group_id == journal.pid
            ):
                process_start_token = self._process_start_token(journal.pid)
                if process_start_token is None:
                    raise RuntimeError(
                        "Could not verify the attempt wrapper process identity."
                    )
                acknowledged = journal.model_copy(
                    update={
                        "state": "acknowledged",
                        "process_start_token": process_start_token,
                        "integrity_digest": None,
                    }
                ).with_integrity_digest()
                self._atomic_write_json(
                    path,
                    acknowledged.model_dump(mode="json"),
                )
                return journal.pid
            time.sleep(0.01)
        raise RuntimeError("Attempt wrapper did not become ready in time.")

    def _capture_process_output(
        self,
        process: subprocess.Popen[bytes],
        stdout_capture: _StreamCapture,
        stderr_capture: _StreamCapture,
        deadline: float,
        process_group_id: int,
    ) -> tuple[bool, bool]:
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("Subprocess output pipes were not created.")
        if os.name == "nt":
            return self._capture_process_output_windows(
                process,
                stdout_capture,
                stderr_capture,
                deadline,
                process_group_id,
            )
        timed_out = False
        containment_breach = False
        selector = selectors.DefaultSelector()
        streams = {
            process.stdout: stdout_capture,
            process.stderr: stderr_capture,
        }
        output_handles = {
            process.stdout: stdout_capture.path.open("ab"),
            process.stderr: stderr_capture.path.open("ab"),
        }
        for stream, capture in streams.items():
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, capture)

        cleanup_deadline: float | None = None
        try:
            while selector.get_map():
                now = time.monotonic()
                process_running = process.poll() is None
                capture_failed = any(
                    capture.error is not None for capture in streams.values()
                )
                output_overflow = any(
                    capture.overflow for capture in streams.values()
                )
                if process_running and (
                    capture_failed or output_overflow or now >= deadline
                ):
                    timed_out = now >= deadline and not (
                        capture_failed or output_overflow
                    )
                    self._terminate_process_group(process_group_id, process)
                    cleanup_deadline = time.monotonic() + self.terminate_grace_seconds
                elif not process_running and cleanup_deadline is None:
                    process.wait()
                    self._terminate_process_group(process_group_id)
                    cleanup_deadline = time.monotonic() + self.terminate_grace_seconds

                for key, _ in selector.select(timeout=self._POLL_SECONDS):
                    selected_stream = cast(BinaryIO, key.fileobj)
                    selected_capture = cast(_StreamCapture, key.data)
                    try:
                        chunk = os.read(selected_stream.fileno(), 64 * 1024)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        selected_capture.error = (
                            f"Could not capture subprocess output: {exc}"
                        )
                        selector.unregister(selected_stream)
                        selected_stream.close()
                        continue
                    if not chunk:
                        selector.unregister(selected_stream)
                        selected_stream.close()
                        continue
                    selected_capture.bytes_seen += len(chunk)
                    output = output_handles[selected_stream]
                    remaining = max(
                        0,
                        selected_capture.limit_bytes - output.tell(),
                    )
                    if remaining:
                        output.write(chunk[:remaining])
                    if len(chunk) > remaining:
                        selected_capture.overflow = True

                if (
                    cleanup_deadline is not None
                    and time.monotonic() >= cleanup_deadline
                    and selector.get_map()
                ):
                    for key in list(selector.get_map().values()):
                        selected_stream = cast(BinaryIO, key.fileobj)
                        selected_capture = cast(_StreamCapture, key.data)
                        selected_capture.error = (
                            "A descendant retained an output pipe after "
                            "process-tree cleanup."
                        )
                        containment_breach = True
                        selector.unregister(selected_stream)
                        selected_stream.close()
        finally:
            selector.close()
            for output in output_handles.values():
                output.flush()
                os.fsync(output.fileno())
                output.close()
            for stream in streams:
                if not stream.closed:
                    stream.close()
        if process.poll() is None:
            self._terminate_process_group(process_group_id, process)
        process.wait()
        return timed_out, containment_breach

    def _capture_process_output_windows(
        self,
        process: subprocess.Popen[bytes],
        stdout_capture: _StreamCapture,
        stderr_capture: _StreamCapture,
        deadline: float,
        process_group_id: int,
    ) -> tuple[bool, bool]:
        if process.stdout is None or process.stderr is None:
            raise RuntimeError("Subprocess output pipes were not created.")
        streams = {
            process.stdout: stdout_capture,
            process.stderr: stderr_capture,
        }

        def capture_stream(stream: BinaryIO, capture: _StreamCapture) -> None:
            try:
                with capture.path.open("ab") as output:
                    while True:
                        chunk = stream.read(64 * 1024)
                        if not chunk:
                            break
                        capture.bytes_seen += len(chunk)
                        remaining = max(0, capture.limit_bytes - output.tell())
                        if remaining:
                            output.write(chunk[:remaining])
                        if len(chunk) > remaining:
                            capture.overflow = True
                    output.flush()
                    os.fsync(output.fileno())
            except (OSError, ValueError) as exc:
                capture.error = f"Could not capture subprocess output: {exc}"
            finally:
                stream.close()

        readers = [
            threading.Thread(
                target=capture_stream,
                args=(stream, capture),
                daemon=True,
            )
            for stream, capture in streams.items()
        ]
        for reader in readers:
            reader.start()

        timed_out = False
        while process.poll() is None:
            capture_failed = any(
                capture.error is not None for capture in streams.values()
            )
            output_overflow = any(
                capture.overflow for capture in streams.values()
            )
            if capture_failed or output_overflow or time.monotonic() >= deadline:
                timed_out = time.monotonic() >= deadline and not (
                    capture_failed or output_overflow
                )
                self._terminate_process_group(process_group_id, process)
                break
            time.sleep(self._POLL_SECONDS)
        process.wait()
        self._terminate_process_group(process_group_id)

        containment_breach = False
        cleanup_deadline = time.monotonic() + self.terminate_grace_seconds
        for reader in readers:
            reader.join(max(0.0, cleanup_deadline - time.monotonic()))
        for stream, capture, reader in zip(
            streams.keys(),
            streams.values(),
            readers,
        ):
            if reader.is_alive():
                capture.error = (
                    "A descendant retained an output pipe after "
                    "process-tree cleanup."
                )
                containment_breach = True
                stream.close()
        return timed_out, containment_breach

    def _parse_json_payload(self, stdout_path: Path) -> tuple[Any, Optional[str]]:
        payload_size = stdout_path.stat().st_size
        if payload_size > self.max_payload_bytes:
            return (
                None,
                f"JSON output exceeded the {self.max_payload_bytes}-byte "
                "payload limit.",
            )
        try:
            text = stdout_path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            return None, f"Subprocess output was not valid UTF-8: {exc}"
        try:
            return json.loads(text), None
        except json.JSONDecodeError as exc:
            return None, f"stdout did not contain valid JSON: {exc}"

    def _persist_result(
        self,
        result: ExperimentUnitResult,
    ) -> ExperimentUnitResult:
        signed = result.model_copy(
            update={"integrity_digest": None}
        ).with_integrity_digest()
        self._atomic_write_json(
            self._result_path(result.unit_id),
            signed.model_dump(mode="json"),
        )
        return signed

    def _write_aggregate(
        self,
        manifest: ExperimentManifest,
        result_index: dict[str, _ResultIndex],
    ) -> None:
        tmp_path = self.aggregate_path.with_name(
            f".{self.aggregate_path.name}.{uuid.uuid4().hex}.tmp"
        )
        units = {unit.unit_id: unit for unit in manifest.units}
        with tmp_path.open("xb") as handle:
            for unit_id in sorted(result_index):
                index = result_index[unit_id]
                result = self._load_result(
                    manifest,
                    units[unit_id],
                    index,
                )
                line = _canonical_bytes(result.model_dump(mode="json"))
                handle.write(line + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self.aggregate_path)
        self._fsync_directory(self.aggregate_path.parent)

    def _write_heartbeat(
        self,
        manifest: ExperimentManifest,
        states: dict[str, str],
        state: str,
    ) -> None:
        values = list(states.values())
        payload = {
            "experiment_id": manifest.experiment_id,
            "manifest_digest": manifest.digest,
            "state": state,
            "updated_at": _utc_now(),
            "completed": sum(
                value
                in {
                    ExperimentUnitStatus.SUCCEEDED.value,
                    ExperimentUnitStatus.FAILED.value,
                    ExperimentUnitStatus.TIMED_OUT.value,
                }
                for value in values
            ),
            "succeeded": values.count(ExperimentUnitStatus.SUCCEEDED.value),
            "failed": values.count(ExperimentUnitStatus.FAILED.value),
            "timed_out": values.count(ExperimentUnitStatus.TIMED_OUT.value),
            "running": values.count("running"),
            "pending": len(manifest.units)
            - sum(
                value
                in {
                    ExperimentUnitStatus.SUCCEEDED.value,
                    ExperimentUnitStatus.FAILED.value,
                    ExperimentUnitStatus.TIMED_OUT.value,
                }
                for value in values
            ),
            "total": len(manifest.units),
        }
        self._atomic_write_json(self.heartbeat_path, payload)

    def _heartbeat_loop(
        self,
        manifest: ExperimentManifest,
        states: dict[str, str],
        state_lock: threading.Lock,
        stop_event: threading.Event,
    ) -> None:
        while not stop_event.wait(self.heartbeat_interval_seconds):
            with state_lock:
                snapshot = dict(states)
            self._write_heartbeat(manifest, snapshot, "running")

    def _summary(
        self,
        manifest: ExperimentManifest,
        result_index: dict[str, _ResultIndex],
        n_reused: int,
    ) -> ExperimentRunSummary:
        statuses = [index.status for index in result_index.values()]
        return ExperimentRunSummary(
            experiment_id=manifest.experiment_id,
            manifest_digest=manifest.digest or "",
            output_dir=str(self.output_dir),
            aggregate_jsonl=str(self.aggregate_path),
            heartbeat=str(self.heartbeat_path),
            n_units=len(manifest.units),
            n_succeeded=statuses.count(ExperimentUnitStatus.SUCCEEDED),
            n_failed=statuses.count(ExperimentUnitStatus.FAILED),
            n_timed_out=statuses.count(ExperimentUnitStatus.TIMED_OUT),
            n_reused=n_reused,
        )

    def _effective_environment(self, unit: ExperimentUnit) -> dict[str, str]:
        environment = {
            key: os.environ[key]
            for key in unit.inherit_env_keys
            if key in os.environ
        }
        if unit.env:
            environment.update(unit.env)
        return environment

    def _result_path(self, unit_id: str) -> Path:
        return self.results_dir / f"{self._safe_id(unit_id)}.json"

    @staticmethod
    def _safe_id(unit_id: str) -> str:
        cleaned = "".join(
            char if char.isalnum() or char in "-_." else "_" for char in unit_id
        )
        prefix = (cleaned or "unit")[:80]
        suffix = sha256(unit_id.encode("utf-8")).hexdigest()[:12]
        return f"{prefix}-{suffix}"

    @staticmethod
    def _unit_status(
        status: ExperimentAttemptStatus,
    ) -> ExperimentUnitStatus:
        if status == ExperimentAttemptStatus.SUCCEEDED:
            return ExperimentUnitStatus.SUCCEEDED
        if status == ExperimentAttemptStatus.TIMED_OUT:
            return ExperimentUnitStatus.TIMED_OUT
        return ExperimentUnitStatus.FAILED

    @classmethod
    def _tail(cls, path: Path) -> str:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - cls._TAIL_BYTES))
            return handle.read().decode("utf-8", errors="replace")

    def _terminate_process_group(
        self,
        process_group_id: int,
        process: subprocess.Popen[bytes] | None = None,
    ) -> None:
        if not self._signal_process_group(
            process_group_id,
            signal.SIGTERM,
            process,
        ):
            return
        deadline = time.monotonic() + self.terminate_grace_seconds
        while time.monotonic() < deadline:
            if process is not None:
                process.poll()
            if not self._process_group_exists(process_group_id):
                return
            time.sleep(0.05)
        self._signal_process_group(
            process_group_id,
            getattr(signal, "SIGKILL", signal.SIGTERM),
            process,
        )

    @staticmethod
    def _signal_process_group(
        process_group_id: int,
        signal_number: signal.Signals,
        process: subprocess.Popen[bytes] | None,
    ) -> bool:
        if os.name == "nt":
            if process is not None and process.poll() is not None:
                return False
            completed = subprocess.run(
                [
                    "taskkill",
                    "/PID",
                    str(process_group_id),
                    "/T",
                    "/F",
                ],
                check=False,
                capture_output=True,
                timeout=5.0,
            )
            return completed.returncode == 0
        for retry in range(3):
            try:
                os.killpg(process_group_id, signal_number)
                return True
            except ProcessLookupError:
                return False
            except PermissionError:
                if process is not None and process.poll() is not None:
                    return False
                if retry == 2:
                    raise
                time.sleep(0.01)
        return False

    @staticmethod
    def _process_group_exists(process_group_id: int) -> bool:
        if os.name == "nt":
            process_query_limited_information = 0x1000
            still_active = 259
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [
                wintypes.HANDLE,
                wintypes.LPDWORD,
            ]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(
                process_query_limited_information,
                False,
                process_group_id,
            )
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD()
                return bool(
                    kernel32.GetExitCodeProcess(
                        handle,
                        ctypes.byref(exit_code),
                    )
                    and exit_code.value == still_active
                )
            finally:
                kernel32.CloseHandle(handle)
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    @staticmethod
    def _process_start_token(pid: int) -> Optional[str]:
        if os.name == "nt":
            process_query_limited_information = 0x1000
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetProcessTimes.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
            ]
            kernel32.GetProcessTimes.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(
                process_query_limited_information,
                False,
                pid,
            )
            if not handle:
                return None
            try:
                creation = wintypes.FILETIME()
                exit_time = wintypes.FILETIME()
                kernel_time = wintypes.FILETIME()
                user_time = wintypes.FILETIME()
                if not kernel32.GetProcessTimes(
                    handle,
                    ctypes.byref(creation),
                    ctypes.byref(exit_time),
                    ctypes.byref(kernel_time),
                    ctypes.byref(user_time),
                ):
                    return None
                ticks = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
                return str(ticks)
            finally:
                kernel32.CloseHandle(handle)
        ps_path = shutil.which("ps")
        if ps_path is None:
            return None
        try:
            completed = subprocess.run(
                [ps_path, "-o", "lstart=", "-p", str(pid)],
                check=False,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        token = completed.stdout.strip()
        if completed.returncode != 0 or not token:
            return None
        return token

    @contextmanager
    def _run_lock(self) -> Iterator[None]:
        descriptor = os.open(
            self.lock_path,
            os.O_RDWR | os.O_CREAT,
            0o600,
        )
        handle = os.fdopen(descriptor, "r+", encoding="utf-8")
        acquired = False
        try:
            try:
                _lock_file(handle)
                acquired = True
            except BlockingIOError:
                try:
                    handle.seek(0)
                    owner = handle.read() or "owner metadata unavailable"
                except OSError:
                    owner = "owner metadata unavailable"
                raise RuntimeError(
                    f"Experiment output directory is already locked: {owner}"
                ) from None
            handle.seek(0)
            handle.truncate()
            json.dump(
                {
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "created_at": _utc_now(),
                },
                handle,
                sort_keys=True,
            )
            handle.flush()
            os.fsync(handle.fileno())
            yield
        finally:
            try:
                if acquired:
                    _unlock_file(handle)
            finally:
                handle.close()

    def _atomic_write_json(
        self,
        path: Path,
        payload: Any,
        *,
        create_only: bool = False,
    ) -> None:
        if create_only and path.exists():
            raise FileExistsError(path)
        tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with tmp_path.open("x", encoding="utf-8") as handle:
                json.dump(
                    payload,
                    handle,
                    sort_keys=True,
                    indent=2,
                    ensure_ascii=True,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            if create_only and path.exists():
                raise FileExistsError(path)
            for attempt in range(5):
                try:
                    os.replace(tmp_path, path)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
            self._fsync_directory(path.parent)
        finally:
            tmp_path.unlink(missing_ok=True)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
