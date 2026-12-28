"""Build an auditable, separate V7 snapshot from TV1's offline decisions."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from .prepare import counts, lines, write_questions


def apply_decision(row, decision, reviewer):
    """Use the original label unless two reviewers document a correction."""
    qid = row["id"]
    if row["decision"] == "holdout":
        return dict(row, review_notes="Table held out by the sample-2754 setting")
    action = decision["decision"]
    notes = decision["review_notes"].strip()
    other = decision["second_reviewer"].strip()
    label = decision["scoring_label"].strip()
    if action not in ("keep", "corrected", "exclude"):
        raise ValueError(f"{qid}: missing review decision")
    if not notes and (action != "keep" or row["decision"] == "review" or row["layout_flags"]):
        raise ValueError(f"{qid}: review notes required")
    if action == "corrected":
        if not other or other.casefold() == reviewer.casefold():
            raise ValueError(f"{qid}: independent second reviewer required")
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", label) or Decimal(label) == Decimal(row["source_label"]):
            raise ValueError(f"{qid}: supply a distinct corrected number with a decimal point")
    else:
        other = ""
        label = row["source_label"] if action == "keep" else ""
    return dict(row, decision=action, review_notes=notes, scoring_label=label,
                reviewer=reviewer, second_reviewer=other)


def validate(draft, decisions):
    source = (draft / "private" / "review.jsonl").read_bytes()
    if sha256(source).hexdigest() != decisions["revision"]:
        raise ValueError("Decisions belong to a different review")
    reviewer = decisions["reviewer"].strip()
    if not reviewer:
        raise ValueError("Enter the TV1 reviewer")
    rows = [json.loads(line) for line in source.splitlines()]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or not all(re.fullmatch(r"[\w-]+", q) for q in ids):
        raise ValueError("Duplicate or invalid source ID")
    expected = [r["id"] for r in rows if r["decision"] != "holdout"]
    if [d["id"] for d in decisions["decisions"]] != expected:
        raise ValueError("Decision IDs must match the ordered review list")
    decisions_by_id = {d["id"]: d for d in decisions["decisions"]}
    checked, images = [], {}
    tables = {"dev": set(), "test": set()}
    for row in rows:
        qid, split = row["id"], row["split"]
        tables[split].add(row["table_id"])
        approved = apply_decision(row, decisions_by_id.get(qid), reviewer)
        checked.append(approved)
        if approved["decision"] in ("keep", "corrected"):
            image = (draft / split / "images" / f"{qid}.png").read_bytes()
            if sha256(image).hexdigest() != row["image_sha256"]:
                raise ValueError(f"{qid}: image changed since review")
            images[qid] = image
    if tables["dev"] & tables["test"]:
        raise ValueError("A table appears in both splits")
    if not all(any(r["split"] == split and r["id"] in images for r in checked) for split in tables):
        raise ValueError("An entire split is empty")
    return checked, images


def freeze(draft, decision_file, out):
    if out.exists():
        raise FileExistsError("Choose a new directory to preserve previous snapshots")
    decisions = json.loads(decision_file.read_text(encoding="utf-8-sig"))
    rows, images = validate(draft, decisions)
    report = json.loads((draft / "private" / "inventory.json").read_text(encoding="utf-8"))
    report.update(state="frozen", review_revision=decisions["revision"],
                  decisions=Counter(r["decision"] for r in rows))
    private = out / "private"
    private.mkdir(parents=True)
    (private / "review.jsonl").write_text(lines(rows), encoding="utf-8")
    (private / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False), encoding="utf-8")
    fields = [key for key in rows[0] if key not in ("layout_flags", "translation")]
    with (private / "label_audit.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for split in ("dev", "test"):
        folder = out / split
        (folder / "images").mkdir(parents=True)
        questions, runner, answers = [], [], []
        for row in rows:
            qid = row["id"]
            if row["split"] != split or qid not in images:
                continue
            filename, question = f"{qid}.png", row["translation"]["question"]
            (folder / "images" / filename).write_bytes(images[qid])
            questions.append(dict(id=qid, image=filename, question=question))
            runner.append(dict(qid=qid, split=split, image=filename, question=question))
            answers.append({**{k: row[k] for k in fields}, "answer": row["scoring_label"]})
        write_questions(folder, questions, runner)
        (private / f"{split}.answers.jsonl").write_text(lines(answers), encoding="utf-8")
        report[split] = counts(answers)
        with ZipFile(out / f"{split}.zip", "x") as archive:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(folder).as_posix())
    (private / "inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {file.relative_to(out).as_posix(): sha256(file.read_bytes()).hexdigest()
                for file in sorted(out.rglob("*")) if file.is_file()}
    (private / "sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report


def verify(out):
    manifest = json.loads((out / "private" / "sha256.json").read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        if sha256((out / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Snapshot changed: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = freeze(args.draft, args.decisions, args.out)
    verify(args.out)
    print(json.dumps(result, indent=2))
