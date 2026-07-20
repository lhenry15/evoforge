"""Internal process wrapper that durably records an attempt before exec."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import uuid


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
            "process_group_id": os.getpgrp(),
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
    os.replace(tmp_path, path)


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(
            "usage: _attempt_wrapper.py JOURNAL PARENT_PID COMMAND [ARG ...]"
        )
    journal_path = Path(sys.argv[1])
    parent_pid = int(sys.argv[2])
    command = sys.argv[3:]
    if os.getppid() != parent_pid:
        raise SystemExit("runner exited before attempt startup")
    _write_running_journal(journal_path)
    while True:
        if os.getppid() != parent_pid:
            raise SystemExit("runner exited before attempt acknowledgement")
        payload = json.loads(journal_path.read_text(encoding="utf-8"))
        if payload.get("state") == "acknowledged":
            break
        time.sleep(0.01)
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
