"""JSONL traces: one file per run, one event per line.

Traces are the debugging record, the evaluation input and, later, the SFT training data, so they
hold everything needed to reconstruct a run: the configuration, every model call with its token
counts and latency, every tool call with its full output, and the final conversation.
"""

import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

Event = dict[str, Any]


def new_run_id() -> str:
    """A sortable, unique ID: UTC timestamp plus a random suffix."""
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"


class Tracer:
    """Records agent events to a JSONL file and/or passes them to a listener."""

    def __init__(
        self,
        path: Path | None = None,
        listener: Callable[[Event], None] | None = None,
        run_id: str | None = None,
    ):
        self.run_id = run_id or new_run_id()
        self.path = path
        self.listener = listener
        self._start = time.monotonic()
        self._file: TextIO | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")

    @classmethod
    def to_dir(cls, directory: Path, listener: Callable[[Event], None] | None = None) -> "Tracer":
        run_id = new_run_id()
        return cls(directory / f"{run_id}.jsonl", listener, run_id)

    def emit(self, event: str, **fields: Any) -> None:
        record: Event = {
            "event": event,
            "run_id": self.run_id,
            "t": round(time.monotonic() - self._start, 3),
            **fields,
        }
        if self._file is not None:
            # Flushing each line keeps the trace usable even if the run crashes.
            self._file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._file.flush()
        if self.listener is not None:
            self.listener(record)

    def record(self, event: Event) -> None:
        """Write an event recorded elsewhere, e.g. by a remote agent, under this trace's run ID.

        Its own fields, ``t`` included, are kept; only ``run_id`` is set to this trace's."""
        record = {**event, "run_id": self.run_id}
        if self._file is not None:
            self._file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._file.flush()
        if self.listener is not None:
            self.listener(record)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "Tracer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_trace(path: Path) -> list[Event]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
