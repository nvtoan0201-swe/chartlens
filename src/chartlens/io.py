"""JSONL input/output. Writes are append-only and flushed per record so runs can resume."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Iterator

log = logging.getLogger("chartlens")


def read_jsonl(path: str | Path, *, strict: bool = False) -> Iterator[dict]:
    """Yield records; skips a malformed line (e.g. truncated by a Colab disconnect)."""
    with open(path, "rb") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                if strict:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
                log.warning("Skipping malformed line %d in %s", lineno, path)
                continue
            yield row


def write_jsonl(path: str | Path, records: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, record: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def completed_ids(path: str | Path, config: str | None = None) -> set[str]:
    """Question ids already present in an output file (the resume checkpoint)."""
    if not Path(path).exists():
        return set()
    done = set()
    for row in read_jsonl(path):
        if config is not None and row.get("config") != config:
            raise ValueError(f"{path}: different configuration, use a new run name")
        qid = str(row["id"] if "id" in row else row["qid"])
        if qid in done:
            raise ValueError(f"{path}: duplicate id {qid}")
        done.add(qid)
    return done


def recover_last_record(path: Path) -> None:
    """Save an interrupted final write separately before resuming JSONL output."""
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("r+b") as f:
        f.seek(-1, 2)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        line = f.read().rsplit(b"\n", 1)[-1]
        try:
            json.loads(line)
        except ValueError:
            with path.with_suffix(".partial").open("ab") as backup:
                backup.write(line + b"\n")
            f.truncate(f.tell() - len(line))
            log.warning("Recovered interrupted final record in %s", path)
        else:
            f.write(b"\n")
