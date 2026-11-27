"""Append-only TensorBoard and JSONL metrics for baseline runs."""
from __future__ import annotations

from pathlib import Path
import json
import math
import time
from typing import Any, Mapping

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


STREAM_FILES = {
    "train": "train.jsonl",
    "env": "env.jsonl",
    "episode": "episodes.jsonl",
    "resources": "resources.jsonl",
    "eval": "evaluation.jsonl",
}


def _finite_scalar(value: Any) -> float:
    if isinstance(value, bool):
        value = float(value)
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Metric value is not scalar: {value!r}") from exc
    if not math.isfinite(value):
        raise FloatingPointError(f"NaN/Inf metric rejected: {value!r}")
    return value


class BaselineLogger:
    """Write the same scalar values to TensorBoard and raw JSONL."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.tensorboard_dir = self.run_dir / "tensorboard"
        self.metrics_dir = self.run_dir / "metrics"
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.writer = EventFileWriter(str(self.tensorboard_dir))
        self.files = {
            stream: (self.metrics_dir / filename).open("a", encoding="utf-8")
            for stream, filename in STREAM_FILES.items()
        }

    @staticmethod
    def _tag(stream: str, name: str) -> str:
        if "/" in name:
            return name
        if stream == "eval":
            return f"eval/{name}"
        return f"{stream}/{name}"

    def log(self, stream: str, step: int, metrics: Mapping[str, Any]) -> None:
        if stream not in STREAM_FILES:
            raise ValueError(f"Unknown metric stream: {stream!r}")
        step = int(step)
        values = {str(name): _finite_scalar(value) for name, value in metrics.items()}
        if not values:
            return
        timestamp = time.time()
        record = {"wall_time": timestamp, "step": step, "values": values}
        handle = self.files[stream]
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        for name, value in values.items():
            event = Event(
                wall_time=timestamp,
                step=step,
                summary=Summary(value=[Summary.Value(tag=self._tag(stream, name), simple_value=value)]),
            )
            self.writer.add_event(event)

    def flush(self) -> None:
        self.writer.flush()
        for handle in self.files.values():
            handle.flush()

    def close(self) -> None:
        self.flush()
        self.writer.close()
        for handle in self.files.values():
            handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
