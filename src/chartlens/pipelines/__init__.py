"""Pipeline registry. A pipeline is a callable `Sample -> dict` (see schema.RECORD_DEFAULTS).
Register new configurations here."""

from __future__ import annotations

from pathlib import Path

from chartlens.pipelines.direct import DirectAnswer
from chartlens.pipelines.fixed import FixedPipeline
from chartlens.toolkit import load_toolkit

PIPELINES = ("A", "D")


def build_pipeline(name: str, model, cfg: dict, run_dir: str | Path):
    artifact_dir = Path(run_dir) / "artifacts" if cfg["run"].get("save_artifacts") else None
    if name == "A":
        return DirectAnswer(model)
    if name == "D":
        toolkit = load_toolkit(cfg["toolkit"])
        if cfg.get("vision") is not None and hasattr(toolkit, "with_settings"):
            toolkit = toolkit.with_settings(cfg["vision"])
        return FixedPipeline(model, toolkit, artifact_dir=artifact_dir)
    raise ValueError(f"Unknown pipeline {name!r}; choose from {PIPELINES}")
