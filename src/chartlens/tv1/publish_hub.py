"""Publish a new HF dataset containing only the two reviewed inference packages."""

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from chartlens.config import load_config

from . import REVISION
from .freeze import verify
from .hub import checked_inputs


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


def publish(snapshot, repo_id, *, config="configs/default.yaml", public=False):
    """Create a fresh dataset and check the uploaded archives at the resulting commit."""
    if len(repo_id.split("/")) != 2 or not all(repo_id.split("/")):
        raise ValueError("Supply the full dataset ID, including the owner")
    verify(snapshot)
    hub = load_config(config)["data"]["hub"]
    card = CARD.replace("DATASET_ID", repo_id)
    operations = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode())]
    for split in ("dev", "test"):
        name = f"{split}.zip"
        content = (snapshot / name).read_bytes()
        checked_inputs(content, split, hub[split])
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))

    api = HfApi(token=True)
    api.create_repo(repo_id, repo_type="dataset", private=not public, exist_ok=False)
    result = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=operations,
                               commit_message="Publish reviewed V7 R3 inference splits")
    for split in ("dev", "test"):
        path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=f"{split}.zip",
                               revision=result.oid, token=True, force_download=True)
        checked_inputs(Path(path).read_bytes(), split, hub[split])
    return result.oid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--repo-id", required=True, help="New dataset ID (namespace/name)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--public", action="store_true", help="Make all inference inputs public")
    args = parser.parse_args()
    revision = publish(args.snapshot, args.repo_id, config=args.config, public=args.public)
    print(f"Verified {args.repo_id} at {revision}")
