"""Fetch verified ChartBench-VI inputs or separate dev scoring labels."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

from chartlens.config import load_config

from . import TYPES

DEV_ANSWER_FIELDS = ("id", "split", "answer", "unit", "table_id", "chart_type")


def checked_inputs(content, split, expected):
    """Check the pinned package and both question formats before writing any files."""
    if sha256(content).hexdigest() != expected["sha256"]:
        raise ValueError(f"Unexpected {split} archive. Check the dataset ID and revision.")
    with ZipFile(BytesIO(content)) as archive:
        files = {name: archive.read(name) for name in ("questions.jsonl", "questions.runner.jsonl")}
        questions, runner = ([json.loads(line) for line in data.splitlines()] for data in files.values())
        if len(questions) != expected["count"] or len(questions) != len(runner):
            raise ValueError(f"Unexpected question count for {split}")
        for question, record in zip(questions, runner):
            qid = question["id"]
            text = question["question"]
            if not re.fullmatch(r"[\w-]+", qid) or not isinstance(text, str) or not text.strip():
                raise ValueError("Invalid question ID or text")
            filename = f"{qid}.png"
            name = f"images/{filename}"
            if (question != dict(id=qid, image=filename, question=text)
                    or record != dict(qid=qid, image=filename, question=text, split=split)
                    or name in files):
                raise ValueError(f"Invalid or duplicate inference record for {qid}")
            files[name] = archive.read(name)
        if len(files) != len(archive.namelist()) or set(files) != set(archive.namelist()):
            raise ValueError("Unexpected or duplicate archive members")
    return files


def checked_dev_answers(content, expected):
    """Validate the public scoring file without fetching either image archive."""
    if sha256(content).hexdigest() != expected["answers_sha256"]:
        raise ValueError("Unexpected dev answer file. Check the dataset ID and revision.")
    ids = []
    for line in content.splitlines():
        row = json.loads(line)
        if (not isinstance(row, dict) or set(row) != set(DEV_ANSWER_FIELDS)
                or not all(isinstance(v, str) and v.strip() for v in row.values())
                or row["split"] != "dev" or row["chart_type"] not in TYPES
                or not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", row["answer"])):
            raise ValueError("Invalid public dev answer record")
        ids.append(row["id"])
    if len(ids) != expected["count"] or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate dev answers")
    return ids


def _download(hub, filename, repo_id, token):
    from huggingface_hub import hf_hub_download

    repo_id = repo_id or os.environ.get("CHARTLENS_DATASET") or hub["repo_id"]
    if not repo_id:
        raise ValueError("Set CHARTLENS_DATASET to the Hugging Face dataset ID (namespace/name)")
    default_repo = repo_id == hub["repo_id"]
    if default_repo and hub.get("public") and token is None:
        token = False  # No personal login or Colab secret required for public inputs.
    return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=filename,
                                revision=hub["revision"] if default_repo else None, token=token))


def fetch_dev_answers(*, repo_id=None, config="configs/default.yaml", token=None):
    """Return the verified JSONL path for offline dev evaluation only."""
    hub = load_config(config)["data"]["hub"]
    path = _download(hub, "dev.answers.jsonl", repo_id, token)
    checked_dev_answers(path.read_bytes(), hub["dev"])
    return path


def fetch_split(split="dev", *, repo_id=None, config="configs/default.yaml", token=None):
    """Download only the selected split. The Hub client manages the original ZIP cache."""
    if split not in ("dev", "test"):
        raise ValueError("Choose dev or test")
    hub = load_config(config)["data"]["hub"]
    archive = _download(hub, f"{split}.zip", repo_id, token)
    expected = hub[split]
    files = checked_inputs(archive.read_bytes(), split, expected)
    folder = Path(hub["cache_dir"]) / expected["sha256"][:16] / split
    (folder / "images").mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = folder / name
        if not path.is_file() or path.read_bytes() != content:
            path.write_bytes(content)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--split", choices=["dev", "test"], default="dev")
    source.add_argument("--dev-answers", action="store_true", help="Fetch only the dev scoring file")
    parser.add_argument("--repo-id", help="Hugging Face dataset ID (namespace/name)")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    if args.dev_answers:
        print(fetch_dev_answers(repo_id=args.repo_id, config=args.config))
    else:
        print(fetch_split(args.split, repo_id=args.repo_id, config=args.config))
