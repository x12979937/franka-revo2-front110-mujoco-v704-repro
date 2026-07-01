from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .conventions import SCHEMA_VERSION


class EpisodeWriter:
    def __init__(self, out_dir: str | Path, meta: dict[str, Any]):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta)
        self.meta.setdefault("schema_version", SCHEMA_VERSION)
        self.events: list[dict[str, Any]] = []
        self.buffers: dict[str, list[Any]] = {}

    def add_event(self, event: str, t: float, **kwargs: Any) -> None:
        rec = {"t": float(t), "event": event}
        rec.update(kwargs)
        self.events.append(rec)

    def append(self, **arrays: Any) -> None:
        for k, v in arrays.items():
            self.buffers.setdefault(k, []).append(np.asarray(v))

    def copy_manifest(self, path: str | Path, name: str | None = None) -> None:
        src = Path(path)
        if src.exists():
            shutil.copy2(src, self.out_dir / (name or src.name))

    def close(self, summary: dict[str, Any] | None = None) -> dict[str, str]:
        if summary:
            self.meta["summary"] = summary
        (self.out_dir / "meta.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")
        with (self.out_dir / "events.jsonl").open("w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        npz_payload = {}
        for k, values in self.buffers.items():
            try:
                npz_payload[k] = np.stack(values)
            except ValueError:
                npz_payload[k] = np.asarray(values, dtype=object)
        np.savez_compressed(self.out_dir / "trajectory.npz", **npz_payload)
        return {
            "meta": str(self.out_dir / "meta.json"),
            "events": str(self.out_dir / "events.jsonl"),
            "trajectory": str(self.out_dir / "trajectory.npz"),
        }
