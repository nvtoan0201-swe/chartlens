"""Run one configuration on a split.

    python -m chartlens.run --pipeline A --split dev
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
from chartlens.runner import gpu_memory, log, run_pipeline, start_run
from chartlens.schema import load_samples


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
    run_dir = start_run(Path(cfg["run"]["output_dir"]) / (args.run_name or f"{args.pipeline}_{args.split}"), cfg)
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
