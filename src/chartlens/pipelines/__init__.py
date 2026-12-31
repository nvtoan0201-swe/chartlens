"""Pipeline registry. A pipeline is a callable `Sample -> dict` (see schema.RECORD_DEFAULTS).
Register new configurations here."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from chartlens.pipelines.agent import CropZoomAgent, VisionAgent
from chartlens.pipelines.direct import DirectAnswer
from chartlens.pipelines.fixed import FixedPipeline
from chartlens.toolkit import load_toolkit

PIPELINES = ("A", "B", "C", "D")


def build_pipeline(name: str, model, cfg: dict, run_dir: str | Path):
    artifact_dir = Path(run_dir) / "artifacts" if cfg["run"].get("save_artifacts") else None
    if name == "A":
        return DirectAnswer(model)
    if name == "B":
        return VisionAgent(model, cfg["agent"], import_module(cfg["toolkit"]), cfg["vision"], artifact_dir)
    if name == "C":
        return CropZoomAgent(model, cfg["agent"], artifact_dir=artifact_dir)
    if name == "D":
        return FixedPipeline(model, load_toolkit(cfg["toolkit"]), artifact_dir=artifact_dir,
                             settings=cfg.get("vision"))
    raise ValueError(f"Unknown pipeline {name!r}; choose from {PIPELINES}")
