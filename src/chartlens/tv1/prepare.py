"""Build V7 inference packages and private TV1 review files. Never changes the source."""

import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import random
from zipfile import ZipFile

import yaml

from . import REVISION, TYPES
from .evaluate import correct
from .review import EVIDENCE, review as build_review
from .source import select
from .translate import translate


def lines(items):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in items)


def write_questions(folder, rows, images):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "questions.jsonl").write_text(lines(rows), encoding="utf-8")
    (folder / "questions.runner.jsonl").write_text(lines(images), encoding="utf-8")


def package_dev(folder, rows, runner):
    for limit in (12, 30, 60):
        with ZipFile(folder.parent / f"dev{limit}.zip", "w") as z:
            z.writestr("questions.jsonl", lines(rows[:limit]))
            z.writestr("questions.runner.jsonl", lines(runner[:limit]))
            for row in rows[:limit]:
                z.write(folder / "images" / row["image"], f"images/{row['image']}")


def rounding_evidence(chart):
    """Record both calculations without choosing a scoring label for a tie."""
    evidence = EVIDENCE[chart.label_check]
    if chart.label_check != "exact":
        half_up = chart.target.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        evidence += f". Cell {chart.target}, half-up {half_up}, float .1f {float(chart.target):.1f}"
        if not correct(chart.target, Decimal(chart.label)):
            evidence += ". The exact table value falls outside Acc@5% of the original label"
    return evidence


def counts(rows):
    return {"images": len(rows), "tables": len({r["table_id"] for r in rows}),
            "types": Counter(r["chart_type"] for r in rows),
            "tables_by_type": {k: len({r["table_id"] for r in rows if r["chart_type"] == k})
                               for k in TYPES},
            "expected_ABCD_rows": 4 * len(rows),
            "label_checks": Counter(r["label_check"] for r in rows),
            "decisions": Counter(r["decision"] for r in rows)}


def prepare(args):
    from .render import render

    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Use an empty output directory to preserve the previous review")
    glossary = yaml.safe_load(args.glossary.read_text(encoding="utf-8"))
    dev, test = select(args.source)
    holdout = next(c.table_id for c in test if c.qid == "2754")
    private = args.out / "private"
    private.mkdir(parents=True, exist_ok=True)
    audit, review = [], []
    report = {"source_revision": REVISION, "seed": args.seed, "sample_2754": args.sample_2754}
    report["test_rounding"] = {
        "checked": len(test),
        "float_1dp_matches": sum(Decimal(f"{float(c.target):.1f}") == Decimal(c.label) for c in test),
        "decimal_1dp_matches": sum(c.target.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                                   == Decimal(c.label) for c in test),
    }
    report["state"] = "draft"
    rng = random.Random(args.seed)
    for split, charts in (("dev", dev), ("test", test)):
        folder = args.out / split
        (folder / "images").mkdir(parents=True, exist_ok=True)
        questions, runner, answers = [], [], []
        styles = list(range(12)) * (len(charts) // 12)
        rng.shuffle(styles)
        for i, (chart, style) in enumerate(zip(charts, styles, strict=True)):
            vi = translate(chart, glossary)
            exclude = chart.table_id == holdout and args.sample_2754 != "illustration"
            flag = chart.label_check
            needs_review = flag in ("rounding_review", "mismatch") or not correct(chart.target, Decimal(chart.label))
            decision = "holdout" if exclude else "review" if needs_review else "keep"
            image = f"{chart.qid}.png"
            info = render(chart, vi, folder / "images" / image, style)
            record = dict(id=chart.qid, split=split, table_id=chart.table_id,
                          chart_type=chart.kind, source=chart.folder, unit=vi["unit"],
                          series=chart.series[chart.row], category=chart.categories[chart.col],
                          cell=f"row {chart.row + 1}, col {chart.col + 1}", table_value=str(chart.target),
                          source_label=chart.label, label_check=flag, decision=decision,
                          scoring_label=chart.label if decision == "keep" else "",
                          evidence=rounding_evidence(chart), reviewer="", second_reviewer="", review_notes="")
            audit.append(record)
            review.append({**record, "original_question": chart.query, "translation": vi,
                           "original_title": chart.title, "original_axis": chart.x_label,
                           "image_sha256": sha256((folder / "images" / image).read_bytes()).hexdigest(),
                           **info})
            if not exclude:
                questions.append(dict(id=chart.qid, image=image, question=vi["question"]))
                runner.append(dict(qid=chart.qid, image=image, question=vi["question"], split=split))
                answers.append({**record, "answer": record["scoring_label"] or None})
            if (i + 1) % 30 == 0:
                print(f"{split}: {i+1}/{len(charts)}", flush=True)
        write_questions(folder, questions, runner)
        (private / f"{split}.answers.jsonl").write_text(lines(answers), encoding="utf-8")
        if split == "dev":
            package_dev(folder, questions, runner)
        report[split] = counts(answers)
    with (private / "label_audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    (private / "review.jsonl").write_text(lines(review), encoding="utf-8")
    report["layout_checks"] = [r["id"] for r in review if r["layout_flags"]]
    result = json.dumps(report, indent=2, ensure_ascii=False)
    (private / "inventory.json").write_text(result, encoding="utf-8")
    build_review(args.source, args.out)
    print(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--glossary", type=Path, default=Path("configs/tv1_vi.yaml"))
    p.add_argument("--sample-2754", choices=["illustration", "tuned", "unknown"], default="unknown")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.out.resolve() == args.source.resolve():
        p.error("Supply a separate output directory")
    prepare(args)


if __name__ == "__main__":
    main()
