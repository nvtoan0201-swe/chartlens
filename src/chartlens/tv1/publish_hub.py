"""Publish reviewed inference packages and optionally the approved dev scoring file."""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from chartlens.config import load_config

from . import REVISION
from .freeze import verify
from .hub import DEV_ANSWER_FIELDS, checked_dev_answers, checked_inputs


CARD = f"""---
language:
- vi
task_categories:
- visual-question-answering
tags:
- chartlens
- chart-qa
---

# ChartLens Vietnamese bar charts · V7 R3

The LM05 team adapted a subset of
[SincereX/ChartBench](https://huggingface.co/datasets/SincereX/ChartBench/tree/{REVISION}).
Each example pairs a redrawn chart with one numeric question in Vietnamese.
The team translated titles, axis labels, categories, legends and questions,
then rendered the source table values with Matplotlib. See the
[upstream dataset card](https://huggingface.co/datasets/SincereX/ChartBench/blob/main/README.md)
for the source license and usage terms. This adaptation is for academic evaluation.

| Split | Images | Source tables | Images per chart type |
| --- | ---: | ---: | ---: |
| Dev (from train) | 60 | 60 | 10 |
| Test | 300 | 100 | 50 |

The six types cover horizontal and vertical grouped bars, single-series
bars and single-series bars with printed values. No source table crosses
the dev/test boundary. Use dev for tuning and reserve test for the final
comparison. Images from the same source table are related observations.

## Load a dev example

This release contains two inference archives, `dev.zip` and `test.zip`.
Each contains `images/`, `questions.jsonl` (id, image, question) and
`questions.runner.jsonl` (qid, split, image, question). The evaluator
keeps numeric answers separately.

```python
import json
from io import BytesIO
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from PIL import Image

path = hf_hub_download(repo_id="DATASET_ID", repo_type="dataset", filename="dev.zip")
with ZipFile(path) as archive:
    sample = json.loads(archive.read("questions.jsonl").splitlines()[0])
    image = Image.open(BytesIO(archive.read("images/" + sample["image"]))).convert("RGB")
print(sample["id"], sample["question"], image.size)
```
"""


DEV_CARD = """
## Score dev predictions

Download `dev.answers.jsonl` separately after inference. It has 60 records in
the same order as the dev questions. Match each prediction's `qid` to `id`.
The other fields are `split`, `answer` (decimal string), `unit`, `table_id`
and `chart_type`. Keep this file out of model prompts and tools. Test answers
are private.

```python
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

path = hf_hub_download(repo_id="DATASET_ID", repo_type="dataset",
                       filename="dev.answers.jsonl")
rows = Path(path).read_text(encoding="utf-8").splitlines()
answers = {row["id"]: row for row in map(json.loads, rows)}
print(len(answers))
```
"""


def dev_answer_export(snapshot, hub):
    """Project only the reviewed dev fields and verify the approved bytes and ID order."""
    expected = hub["dev"]
    files = checked_inputs((snapshot / "dev.zip").read_bytes(), "dev", expected)
    ids = [json.loads(line)["id"] for line in files["questions.jsonl"].splitlines()]
    lines = []
    for line in (snapshot / "private/dev.answers.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        public = {k: row[k] for k in DEV_ANSWER_FIELDS}
        lines.append(json.dumps(public, ensure_ascii=False, separators=(",", ":")) + "\n")
    content = "".join(lines).encode("utf-8")
    if checked_dev_answers(content, expected) != ids:
        raise ValueError("Dev answers must match the dev question IDs in order")
    return content


def publish(snapshot, repo_id, *, config="configs/default.yaml", public=False, include_dev_answers=False):
    """Create a fresh dataset and check the uploaded archives at the resulting commit."""
    if len(repo_id.split("/")) != 2 or not all(repo_id.split("/")):
        raise ValueError("Supply the full dataset ID, including the owner")
    verify(snapshot)
    hub = load_config(config)["data"]["hub"]
    card = (CARD + (DEV_CARD if include_dev_answers else "")).replace("DATASET_ID", repo_id)
    operations = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode())]
    for split in ("dev", "test"):
        name = f"{split}.zip"
        content = (snapshot / name).read_bytes()
        checked_inputs(content, split, hub[split])
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))
    if include_dev_answers:
        operations.append(CommitOperationAdd(path_in_repo="dev.answers.jsonl",
                                             path_or_fileobj=dev_answer_export(snapshot, hub)))

    api = HfApi(token=True)
    api.create_repo(repo_id, repo_type="dataset", private=not public, exist_ok=False)
    result = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=operations,
                               commit_message="Publish reviewed V7 R3 dataset")
    for split in ("dev", "test"):
        path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=f"{split}.zip",
                               revision=result.oid, token=True, force_download=True)
        checked_inputs(Path(path).read_bytes(), split, hub[split])
    if include_dev_answers:
        path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename="dev.answers.jsonl",
                               revision=result.oid, token=True, force_download=True)
        checked_dev_answers(Path(path).read_bytes(), hub["dev"])
    return result.oid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--repo-id", required=True, help="New dataset ID (namespace/name)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--public", action="store_true", help="Make all inference inputs public")
    parser.add_argument("--include-dev-answers", action="store_true", help="Add the pinned, filtered dev scoring file")
    args = parser.parse_args()
    revision = publish(args.snapshot, args.repo_id, config=args.config, public=args.public,
                       include_dev_answers=args.include_dev_answers)
    print(f"Verified {args.repo_id} at {revision}")
