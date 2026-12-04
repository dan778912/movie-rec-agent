"""Durable, identity-bound progress for long offline Service B runs."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.retrieval.online import canonical

PROGRESS_SCHEMA = "service-b-offline-progress-v1"


class ProgressError(ValueError):
    """Progress cannot be created or resumed without risking mixed evidence."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, payload):
    """Durably replace one file; a failed replace never publishes a partial record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    data = payload if isinstance(payload, bytes) else canonical(payload)
    try:
        with temporary.open("xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


class ProgressStore:
    """One atomic record per attempted user plus an auditable attempt journal."""

    def __init__(self, root, identity, *, resume=False):
        self.root = Path(root)
        self.records_dir = self.root / "progress" / "users"
        self.identity_path = self.root / "progress_identity.json"
        self.attempts_path = self.root / "progress_attempts.json"
        self.events_path = self.root / "progress_events.json"
        self.active_path = self.root / "progress_active_attempt.json"
        self.identity = dict(identity)
        if self.identity.get("schema_version") != PROGRESS_SCHEMA:
            raise ProgressError("Progress identity has the wrong schema")
        if resume:
            if not self.root.is_dir() or not self.identity_path.is_file():
                raise ProgressError("Resume requires an existing progress-enabled output directory")
            existing = json.loads(self.identity_path.read_text(encoding="utf-8"))
            if existing != self.identity:
                raise ProgressError("Progress identity mismatch; refusing to mix run inputs or settings")
            self.records_dir.mkdir(parents=True, exist_ok=True)
            self._close_interrupted_attempt()
        else:
            self.root.mkdir(parents=True, exist_ok=False)
            self.records_dir.mkdir(parents=True)
            atomic_write(self.identity_path, self.identity)
            atomic_write(self.attempts_path, [])
            atomic_write(self.events_path, [])
        self.attempt_id = uuid.uuid4().hex
        self.active = {"attempt_id": self.attempt_id, "started_at": _now(),
                       "resumed": bool(resume), "process_id": os.getpid(), "current_user_id": None}
        atomic_write(self.active_path, self.active)

    def _read_list(self, path):
        if not path.exists():
            return []
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise ProgressError(f"Malformed progress journal: {path.name}")
        return value

    def _close_interrupted_attempt(self):
        if not self.active_path.exists():
            return
        active = json.loads(self.active_path.read_text(encoding="utf-8"))
        attempts = self._read_list(self.attempts_path)
        if not any(item.get("attempt_id") == active.get("attempt_id") for item in attempts):
            attempts.append({**active, "finished_at": _now(), "outcome": "interrupted"})
            atomic_write(self.attempts_path, attempts)
        self.active_path.unlink()

    def records(self):
        found = {}
        for path in sorted(self.records_dir.glob("user-*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("schema_version") != PROGRESS_SCHEMA:
                raise ProgressError(f"Malformed user progress record: {path.name}")
            uid = record.get("user_id")
            if type(uid) is not int or uid in found or record.get("status") not in ("completed", "failed"):
                raise ProgressError(f"Invalid or duplicate user progress record: {path.name}")
            found[uid] = record
        return found

    def set_current_user(self, user_id):
        self.active["current_user_id"] = user_id
        atomic_write(self.active_path, self.active)

    def commit_user(self, record):
        uid = record.get("user_id")
        if type(uid) is not int or record.get("status") not in ("completed", "failed"):
            raise ProgressError("User progress needs an integer user_id and completed/failed status")
        target = self.records_dir / f"user-{uid}.json"
        if target.exists():
            raise ProgressError(f"User {uid} already has a committed progress record")
        atomic_write(target, {"schema_version": PROGRESS_SCHEMA, **record})
        self.active["current_user_id"] = None
        atomic_write(self.active_path, self.active)

    def event(self, kind, **details):
        events = self._read_list(self.events_path)
        events.append({"attempt_id": self.attempt_id, "at": _now(), "kind": kind, **details})
        atomic_write(self.events_path, events)

    def finish(self, outcome, **details):
        attempts = self._read_list(self.attempts_path)
        if not any(item.get("attempt_id") == self.attempt_id for item in attempts):
            attempts.append({**self.active, "finished_at": _now(), "outcome": outcome, **details})
            atomic_write(self.attempts_path, attempts)
        if self.active_path.exists():
            self.active_path.unlink()
