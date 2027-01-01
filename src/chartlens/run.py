"""Run one configuration on a split.

    python -m chartlens.run --pipeline A --split dev
    python -m chartlens.run --pipeline B --split dev --limit 1
    python -m chartlens.run --pipeline C --split dev --limit 1
    python -m chartlens.run --pipeline D --split test --set data.questions=/path/q.jsonl

Re-running the same command resumes: questions already in predictions.jsonl are skipped.
The model is called through the shared server: set CHARTLENS_URL and CHARTLENS_TOKEN.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chartlens.config import load_config
from chartlens.io import append_jsonl
from chartlens.model import load_model
from chartlens.pipelines import PIPELINES, build_pipeline
from chartlens.runner import PREDICTIONS, gpu_memory, log, run_pipeline, start_run
from chartlens.schema import load_samples


def _check_agent_run(path: Path, name: str, cfg: dict) -> None:
    """Check ownership before start_run creates logs or rewrites snapshots."""
    from chartlens.tv1.evaluate import read_rows

    marker = path / "agent_pipeline.txt"
    predictions = path / PREDICTIONS
    owners = set()
    if marker.exists():
        owners.add(marker.read_text(encoding="utf-8").strip())
    if predictions.exists():
        # The runner skips saved qids. An id-only or duplicate row cannot resume safely.
        seen = set()
        for qid, row in read_rows(predictions):
            if row.get("qid") != qid or qid in seen:
                raise SystemExit(f"{path}: missing or duplicate qid {qid!r}, use a new --run-name.")
            seen.add(qid)
            owners.add(row.get("config"))
    if owners and owners != {name}:
        raise SystemExit(f"{path}: different pipeline, use a new --run-name for {name}.")
    snapshot = path / "config.yaml"
    if owners and not snapshot.exists():
        raise SystemExit(f"{path}: missing config snapshot, use a new --run-name.")
    if snapshot.exists():
        if not owners:
            raise SystemExit(f"{path}: unknown pipeline, use a new --run-name.")
        old = load_config(snapshot)
        keys = ("agent", "data", "toolkit", "vision") if name == "B" else ("agent", "data")
        for key in keys:
            if old.get(key) != cfg.get(key):
                raise SystemExit(f"{path}: {key} differs, use a new --run-name.")


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pipeline", required=True, choices=PIPELINES)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--split", default="dev", help="dev | test | all")
    p.add_argument("--limit", type=int, help="run at most N new questions")
    p.add_argument("--run-name", help="run directory name (default: <pipeline>_<split>)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args(argv)

    cfg = load_config(args.config, args.set)
    path = Path(cfg["run"]["output_dir"]) / (args.run_name or f"{args.pipeline}_{args.split}")
    is_agent = args.pipeline in ("B", "C")
    if is_agent:
        _check_agent_run(path, args.pipeline, cfg)
    else:
        cfg.pop("agent", None)  # Agent limits should not invalidate A/D checkpoints.
    run_dir = start_run(path, cfg)
    if is_agent:
        (run_dir / "agent_pipeline.txt").write_text(args.pipeline, encoding="utf-8")
    samples = load_samples(cfg["data"]["questions"], cfg["data"]["image_root"], args.split)

    model = load_model(cfg)
    log.info("Model ready (%s): %s", cfg.get("backend", "local"), getattr(model, "info", None) or gpu_memory())

    if getattr(model, "info", None):  # one line per start, a resumed run may use another server
        append_jsonl(run_dir / "server.jsonl", model.info)

    pipeline = build_pipeline(args.pipeline, model, cfg, run_dir)
    return run_pipeline(pipeline, args.pipeline, samples, run_dir, args.limit, model=model,
                        dataset=cfg["data"]["hub"]["repo_id"])


if __name__ == "__main__":
    main()
