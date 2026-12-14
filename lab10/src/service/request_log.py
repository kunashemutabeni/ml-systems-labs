# Appends one JSON line per /predict request to logs/requests.jsonl.

import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class RequestLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # requests run in a thread pool

    def log(self, *, input_hash, prediction, confidence, latency_ms, mean_pixel, model_version):
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": input_hash,
            "prediction": prediction,
            "confidence": round(confidence, 6),
            "latency_ms": round(latency_ms, 4),
            # not asked for by the manual, but the drift check needs a summary of the input
            "mean_pixel": round(mean_pixel, 6),
            "model_version": model_version,
        }
        line = json.dumps(record) + "\n"
        with self._lock, self.path.open("a") as f:
            f.write(line)
