"""Internal process wrapper that durably records an attempt before exec."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("read_operation_count", ctypes.c_ulonglong),
        ("write_operation_count", ctypes.c_ulonglong),
        ("other_operation_count", ctypes.c_ulonglong),
        ("read_transfer_count", ctypes.c_ulonglong),
        ("write_transfer_count", ctypes.c_ulonglong),
        ("other_transfer_count", ctypes.c_ulonglong),
    ]


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("per_process_user_time_limit", ctypes.c_longlong),
        ("per_job_user_time_limit", ctypes.c_longlong),
        ("limit_flags", wintypes.DWORD),
        ("minimum_working_set_size", ctypes.c_size_t),
        ("maximum_working_set_size", ctypes.c_size_t),
        ("active_process_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority_class", wintypes.DWORD),
        ("scheduling_class", wintypes.DWORD),
    ]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("basic_limit_information", _BasicLimitInformation),
        ("io_info", _IoCounters),
        ("process_memory_limit", ctypes.c_size_t),
        ("job_memory_limit", ctypes.c_size_t),
        ("peak_process_memory_used", ctypes.c_size_t),
        ("peak_job_memory_used", ctypes.c_size_t),
    ]


def _run_windows_target(command: list[str]) -> int:
    job_object_extended_limit_information = 9
    job_object_limit_kill_on_job_close = 0x00002000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
    ]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    process: subprocess.Popen[bytes] | None = None
    try:
        limits = _ExtendedLimitInformation()
        limits.basic_limit_information.limit_flags = (
            job_object_limit_kill_on_job_close
        )
        if not kernel32.SetInformationJobObject(
            job,
            job_object_extended_limit_information,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        process = subprocess.Popen(command, env=os.environ)
        if not kernel32.AssignProcessToJobObject(job, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        return process.wait()
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        kernel32.CloseHandle(job)


def _process_group_id() -> int:
    get_process_group = getattr(os, "getpgrp", None)
    return get_process_group() if get_process_group is not None else os.getpid()


def _parent_is_alive(parent_pid: int) -> bool:
    if os.name != "nt":
        return os.getppid() == parent_pid
    process_query_limited_information = 0x1000
    still_active = 259
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, wintypes.LPDWORD]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        parent_pid,
    )
    if not handle:
        return False
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(
            handle,
            ctypes.byref(exit_code),
        ):
            return False
        return exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _parent_is_stably_dead(parent_pid: int) -> bool:
    for attempt in range(3):
        if _parent_is_alive(parent_pid):
            return False
        if attempt < 2:
            time.sleep(0.01)
    return True


def _canonical_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _write_running_journal(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(
        {
            "state": "running",
            "pid": os.getpid(),
            "process_group_id": _process_group_id(),
            "integrity_digest": None,
        }
    )
    integrity_payload = {
        key: value for key, value in payload.items() if key != "integrity_digest"
    }
    payload["integrity_digest"] = sha256(
        _canonical_bytes(integrity_payload)
    ).hexdigest()
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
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
    for attempt in range(5):
        try:
            os.replace(tmp_path, path)
            break
        except PermissionError:
            if os.name != "nt" or attempt == 4:
                raise
            time.sleep(0.02 * (attempt + 1))


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(
            "usage: _attempt_wrapper.py JOURNAL PARENT_PID COMMAND [ARG ...]"
        )
    journal_path = Path(sys.argv[1])
    parent_pid = int(sys.argv[2])
    command = sys.argv[3:]
    if _parent_is_stably_dead(parent_pid):
        raise SystemExit("runner exited before attempt startup")
    _write_running_journal(journal_path)
    while True:
        if _parent_is_stably_dead(parent_pid):
            raise SystemExit("runner exited before attempt acknowledgement")
        try:
            payload = json.loads(journal_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            time.sleep(0.01)
            continue
        if payload.get("state") == "acknowledged":
            break
        time.sleep(0.01)
    if os.name == "nt":
        raise SystemExit(_run_windows_target(command))
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
