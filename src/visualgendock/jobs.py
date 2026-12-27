"""A single-worker generation queue for desktop clients."""

from __future__ import annotations

import threading
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

_IMAGE_MODES = {"txt2img", "img2img", "inpaint"}
_VIDEO_MODES = {"txt2vid", "img2vid"}
_TERMINAL_STATES = {"cancelled", "succeeded", "failed"}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class _Job:
    request: dict[str, Any]
    info: dict[str, Any]
    cancel: threading.Event = field(default_factory=threading.Event)
    future: Future[None] | None = None


class JobQueue:
    """Run image and video requests one at a time with cancellable job records."""

    def __init__(self, *, history_limit: int = 100) -> None:
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="generation")
        self._closed = False
        self._history_limit = history_limit
        self._jobs: dict[str, _Job] = {}

    def submit(self, request: dict[str, Any]) -> str:
        mode = request.get("mode")
        if not isinstance(mode, str) or mode not in _IMAGE_MODES | _VIDEO_MODES:
            raise ValueError("Unsupported generation mode")
        job_id = uuid4().hex
        job = _Job(
            request=deepcopy(request),
            info={
                "id": job_id,
                "mode": mode,
                "prompt": request.get("prompt", ""),
                "model": request.get("model", ""),
                "output": request.get("output", ""),
                "status": "queued",
                "progress": 0,
                "message": "Queued",
                "error": None,
                "created_at": _now(),
                "started_at": None,
                "finished_at": None,
            },
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("The job queue is closed")
            self._jobs[job_id] = job
            job.future = self._executor.submit(self._run, job)
        return job_id

    def snapshot(self) -> list[dict[str, Any]]:
        """Return an independent snapshot with the newest jobs first."""
        with self._lock:
            return deepcopy([job.info for job in reversed(self._jobs.values())])

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return deepcopy(job.info) if job is not None else None

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._cancel(job) if job is not None else False

    def close(self, wait: bool = True) -> None:
        """Stop accepting work and ask active work to cancel."""
        with self._lock:
            self._closed = True
            for job in list(self._jobs.values()):
                self._cancel(job)
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def _cancel(self, job: _Job) -> bool:
        status = job.info["status"]
        if status == "queued":
            job.cancel.set()
            if job.future is not None:
                job.future.cancel()
            self._finish(job, "cancelled", "Cancelled")
        elif status == "running":
            job.cancel.set()
            job.info.update(status="cancelling", message="Cancelling")
        else:
            return False
        return True

    def _finish(self, job: _Job, status: str, message: str, *, error: str | None = None) -> None:
        job.info.update(status=status, message=message, error=error, finished_at=_now())
        job.request.clear()
        finished = [
            job_id
            for job_id, entry in self._jobs.items()
            if entry.info["status"] in _TERMINAL_STATES
        ]
        for job_id in finished[: -self._history_limit]:
            del self._jobs[job_id]

    def _run(self, job: _Job) -> None:
        with self._lock:
            if job.cancel.is_set():
                return
            job.info.update(status="running", message="Starting", started_at=_now())

        def progress(percent: int, message: str) -> None:
            with self._lock:
                if job.info["status"] == "running":
                    job.info.update(
                        progress=max(job.info["progress"], min(100, int(percent))),
                        message=message,
                    )

        try:
            if job.info["mode"] in _IMAGE_MODES:
                from .images import generate
            else:
                from .video import generate
            output = generate(job.request, progress, job.cancel)
        except CancelledError:
            with self._lock:
                self._finish(job, "cancelled", "Cancelled")
        # Keep failures from optional backends visible in the job record.
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if job.cancel.is_set():
                    self._finish(job, "cancelled", "Cancelled")
                else:
                    self._finish(
                        job,
                        "failed",
                        "Generation failed",
                        error=str(exc) or type(exc).__name__,
                    )
        else:
            with self._lock:
                job.info.update(output=output, progress=100)
                self._finish(job, "succeeded", "Complete")
