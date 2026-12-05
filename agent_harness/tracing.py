"""Per-run JSONL trace + one-line console log per event."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("agent_harness")


class Tracer:
    def __init__(self, run_id: str, trace_dir: str):
        self.run_id = run_id
        self.path = Path(trace_dir) / f"{run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[dict] = []

    def event(self, type: str, **data) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id, "type": type, **data}
        self.events.append(record)
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        summary = " ".join(f"{k}={v}" for k, v in data.items() if k not in ("output", "args", "usage"))
        logger.info("[%s] %s %s", self.run_id[:8], type, summary[:200])
