"""JSONL input/output. Writes are append-only and flushed per record so runs can resume."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Iterator

log = logging.getLogger("chartlens")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield records; skips a malformed line (e.g. truncated by a Colab disconnect)."""
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log.warning("Skipping malformed line %d in %s", lineno, path)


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


def completed_ids(path: str | Path) -> set[str]:
    """Question ids already present in an output file (the resume checkpoint)."""
    if not Path(path).exists():
        return set()
    return {str(r["qid"]) for r in read_jsonl(path) if "qid" in r}
