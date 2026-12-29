"""Experiment runner shared by all configurations: run directory, logging,
checkpoint/resume, per-question timing and error capture, and run summary."""

from __future__ import annotations

import json
import logging
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Callable

import yaml

from chartlens.io import append_jsonl, completed_ids, read_jsonl
from chartlens.model.remote import ServerUnavailable
from chartlens.schema import RECORD_DEFAULTS, Sample

log = logging.getLogger("chartlens")

PREDICTIONS = "predictions.jsonl"


def start_run(run_dir: str | Path, cfg: dict) -> Path:
    """Create the run directory, set up logging and seeds, snapshot config and environment.

    Refuses to resume a run whose model settings or seed differ from the saved snapshot,
    so one predictions file never mixes two setups.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(run_dir / "run.log")

    snapshot = run_dir / "config.yaml"
    if snapshot.exists():
        old = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
        for key in ("model", "seed"):
            if old.get(key) != cfg.get(key):
                raise SystemExit(
                    f"{run_dir}: '{key}' differs from the saved run config. "
                    "Use a new --run-name or delete the run directory."
                )
        log.info("Resuming run in %s", run_dir)
    snapshot.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    _seed_everything(cfg.get("seed", 0))
    return run_dir


def run_pipeline(
    pipeline: Callable[[Sample], dict],
    name: str,
    samples: list[Sample],
    run_dir: str | Path,
    limit: int | None = None,
    model=None,
    dataset: str | None = None,
) -> dict:
    """Run `pipeline` on each sample not yet in predictions.jsonl, appending one record each.
    If `model` is given, its generation time per question is recorded as `model_time_s`."""
    out = Path(run_dir) / PREDICTIONS
    done = completed_ids(out)
    todo = [s for s in samples if s.qid not in done]
    if limit is not None:
        todo = todo[:limit]
    log.info("%s: %d samples, %d done, %d to run", name, len(samples), len(done), len(todo))

    for i, sample in enumerate(todo, 1):
        start = time.perf_counter()
        model_time0 = model.total_model_time_s if model is not None else None
        try:
            result = pipeline(sample)
        except ServerUnavailable as e:
            raise SystemExit(f"Stopped at qid={sample.qid}, not recorded: {e}. "
                             "Redeploy the server and run the same command to resume.") from e
        except Exception as e:  # keep going; one bad sample must not kill a long run
            oom = type(e).__name__ == "OutOfMemoryError"
            if oom:
                empty_cuda_cache()
            log.exception("qid=%s failed", sample.qid)
            result = {"stop_reason": "oom" if oom else "error", "error": repr(e)}
        latency_s = round(time.perf_counter() - start, 3)
        record = {
            "dataset": dataset, "id": sample.qid,
            "qid": sample.qid, "config": name, "chart_type": sample.chart_type,
            **RECORD_DEFAULTS, **result,
            "latency_s": latency_s,
        }
        # V7 names for the same facts, filled here so every configuration reports them alike.
        ok = record["stop_reason"] == "answered" and record["prediction"] is not None
        record.update(
            status="ok" if ok else "failed", latency_ms=round(latency_s * 1000),
            model_calls=record["num_model_calls"], tool_calls=record["num_tool_calls"],
        )
        if model is not None:
            record["model_time_s"] = round(model.total_model_time_s - model_time0, 3)
        append_jsonl(out, record)
        log.info("[%d/%d] qid=%s pred=%s stop=%s %.1fs", i, len(todo), sample.qid,
                 record["prediction"], record["stop_reason"], record["latency_s"])

    summary = summarize(out)
    (Path(run_dir) / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Summary: %s", summary)
    return summary


def summarize(predictions: str | Path) -> dict:
    records = list(read_jsonl(predictions)) if Path(predictions).exists() else []
    n = len(records)
    return {
        "n": n,
        "with_prediction": sum(r["prediction"] is not None for r in records),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "mean_latency_s": round(sum(r["latency_s"] for r in records) / n, 3) if n else None,
        "mean_model_time_s": _mean([r.get("model_time_s") for r in records]),
        "total_model_calls": sum(r["num_model_calls"] for r in records),
        "total_tool_calls": sum(r["num_tool_calls"] for r in records),
        **gpu_memory(),
    }


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def gpu_memory() -> dict:
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    gb = 1024 ** 3
    return {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / gb, 2),
        "gpu_allocated_gb": round(torch.cuda.memory_allocated() / gb, 2),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / gb, 2),
    }


def _setup_logging(path: Path) -> None:
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def empty_cuda_cache() -> None:
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def environment() -> dict:
    """Code and library versions of this machine. Also reported by the model server."""
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "git_commit": _output("git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty", "--abbrev=40"),
           "tesseract": _output("tesseract", "--version")}
    for pkg in ("chartlens", "torch", "transformers", "accelerate", "pillow", "numpy",
                "opencv-python-headless", "pytesseract"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    env.update(gpu_memory())
    return env


def _output(*command: str) -> str | None:
    """First output line of a command, or None if it is missing or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return (done.stdout.splitlines() or [None])[0]
