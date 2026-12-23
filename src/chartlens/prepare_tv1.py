"""Audit ChartBench source cells and build a separate Vietnamese dev or test handoff."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from chartlens.config import load_config
from chartlens.evaluate import correct
from chartlens.io import write_jsonl

KINDS = (
    "vertical_multi", "horizontal_multi", "vertical_single", "horizontal_single",
    "vertical_single_wi_anno", "horizontal_single_wi_anno",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(table):
    """Represent both ChartBench layouts as categories, series and rows of values."""
    if "data_points" in table:
        name, *categories = table["header"]
        series = [row[name] for row in table["data_points"]]
        rows = [[row[c] for c in categories] for row in table["data_points"]]
    else:
        categories = table["x_data"]
        series = table["legend"] or [""]
        rows = table["y_data"] if table["legend"] else [table["y_data"]]
    if not categories or not rows or len(rows) != len(series):
        raise ValueError("Invalid table dimensions")
    if any(len(row) != len(categories) for row in rows):
        raise ValueError("Ragged table")
    return list(map(str, categories)), list(map(str, series)), rows


def table_id(categories, series, rows):
    def clean(label):
        return " ".join(str(label).casefold().split())

    cells = []
    for name, row in zip(series, rows, strict=True):
        for category, value in zip(categories, row, strict=True):
            number = Decimal(str(value))
            if not number.is_finite():
                raise ValueError("Non-finite value")
            cells.append((clean(name), clean(category), str(number.normalize() or 0)))
    return hashlib.sha256(json.dumps(sorted(cells)).encode()).hexdigest()[:20]


def source(folder):
    kind = folder.parent.name
    meta = read_json(folder / "meta.json")
    if meta["image_type"] != kind or meta["chart_type"] != "bar":
        raise ValueError(f"Unexpected metadata in {folder}")
    with Image.open(folder / "image.png") as image:
        image.verify()
    table = read_json(folder / "table.json")
    qa = read_json(folder / "QA.json")["NQA"]
    categories, series, rows = normalize(table)
    query = qa["query"].strip().rstrip("?")
    grouped = kind.endswith("_multi")
    matches = []
    # Single-series train images display only the first data row.
    for i, name in enumerate(series if grouped else series[:1]):
        for j, category in enumerate(categories):
            suffix = f" of {category}"
            if grouped:
                suffix = f" of {name} at {table['x_label'].strip()} {category}"
            if query.endswith(suffix):
                matches.append((i, j))
    if len(matches) != 1:
        raise ValueError(f"Review target cell in {folder}: {query}")
    i, j = matches[0]
    return dict(
        source="/".join(folder.parts[-4:]), chart_type=kind, table_id=table_id(categories, series, rows),
        category=categories[j], series=series[i], table_value=str(rows[i][j]),
        original_label=str(qa["label"]), original_question=qa["query"],
        original_title=table["title"], original_axis=table["y_label"],
        original_category_axis=table.get("x_label", ""),
        categories=categories, names=series, rows=rows,
    )


def audit(row):
    value = Decimal(row["table_value"])
    label = Decimal(row["original_label"])
    if value == label:
        status = "exact"
    elif value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) == label:
        status = "consistent_with_1_decimal"
    elif Decimal(format(float(value), ".1f")) == label:
        status = "consistent_with_float_format_only"
    else:
        status = "review_mismatch"
    # Keep the original NQA label, including test values serialized to one decimal.
    accepted = status == "exact" or (
        row["split"] == "test" and Decimal(format(float(value), ".1f")) == label
    )
    exclusion = ""
    if accepted and not correct(value, label):
        # A reader returning the printed cell would be marked wrong by Acc@5%.
        accepted = False
        exclusion = "rounded NQA label rejects exact cell at 5%"
    return {
        **{k: row[k] for k in ("id", "split", "chart_type", "table_id", "source", "series",
                                "category", "table_value", "original_label", "original_question")},
        "unit": row.get("unit", ""), "source_axis": row["original_axis"],
        "check": status, "scoring_label": row["original_label"] if accepted else "", "exclusion": exclusion,
        "evidence": "QA.json / table.json" if row["split"] == "dev" else "QA.json / table.json / test.jsonl",
        "reviewer": "",
    }


def inventory(test_root, index):
    entries = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["type"]["task"] == "NQA" and row["type"]["image"] in KINDS:
            key = row["image"].split("/bar/")[-1]
            if key in entries:
                raise ValueError(f"Duplicate test image: {key}")
            entries[key] = row
    records = []
    for kind in KINDS:
        for folder in sorted((test_root / kind).glob("chart_*")):
            item = source(folder)
            entry = entries.pop(f"{kind}/{folder.name}/image.png")
            qa = entry["conversation"][0]
            if (qa["query"], str(qa["label"])) != (item["original_question"], item["original_label"]):
                raise ValueError(f"Index disagreement: {folder}")
            records.append(dict(item, id=str(entry["id"]), split="test"))
    if entries or not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Incomplete test inventory or duplicate IDs")
    return records


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(item, labels, style, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import FuncFormatter

    font, palette, position = style
    vertical = item["chart_type"].startswith("vertical")
    grouped = item["chart_type"].endswith("_multi")
    series = item["names"] if grouped else item["names"][:1]
    wide = len(item["categories"]) > 4 or len(series) > 4 or not any(series)
    size = (12, 8 if len(item["categories"]) >= 10 else 7) if wide else (10, 6)
    if len(series) > len(palette):
        raise ValueError("Not enough distinct series colors")
    fig = Figure(figsize=size, dpi=125, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_title(item["title"], fontfamily=font, fontsize=18, pad=17, weight="bold")
    width = 0.74 / len(series)
    for i, name in enumerate(series):
        centers = [j + (i - (len(series) - 1) / 2) * width for j in range(len(item["categories"]))]
        values = item["rows"][i]
        draw = ax.bar if vertical else ax.barh
        bars = draw(centers, values, width * 0.94, color=palette[i % len(palette)], label=labels[name] if name else None)
        if item["chart_type"].endswith("_wi_anno"):
            ax.bar_label(bars, labels=[f"{x:g}".replace(".", ",") for x in values],
                         padding=5, fontsize=12, fontfamily=font)
    ticks = ax.set_xticks if vertical else ax.set_yticks
    ticks(range(len(item["categories"])), [labels[v] for v in item["categories"]])
    category_axis, value_axis = (ax.xaxis, ax.yaxis) if vertical else (ax.yaxis, ax.xaxis)
    category_axis.labelpad = value_axis.labelpad = 9
    category_axis.set_label_text(item["category_axis"], fontfamily=font, fontsize=13)
    value_axis.set_label_text(item["value_axis"], fontfamily=font, fontsize=13)
    value_axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    value_axis.grid(True, color="#dde2e8")
    ax.set_axisbelow(True)
    ax.margins(x=0.06 if vertical else 0.16, y=0.14 if vertical else 0.08)
    ax.spines[["top", "right"]].set_visible(False)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(font)
        tick.set_fontsize(11.5)
    if wide and vertical and (len(item["categories"]) > 9 or
                              max(len(labels[v]) for v in item["categories"]) > 8):
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
            tick.set_ha("right")
            tick.set_rotation_mode("anchor")
    if any(series) and position == "right":
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
                  prop={"family": font, "size": 11})
    elif any(series):
        fig.legend(loc="outside lower center", ncols=min(len(series), 2 if wide else 4),
                   prop={"family": font, "size": 11}, frameon=False)
    fig.savefig(path)
    # Automatic locators also create ticks beyond the limits. Only check drawn ticks.
    texts = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts]
    for legend in [*fig.legends, ax.get_legend()]:
        if legend is not None:
            texts.extend(legend.get_texts())
    for axis in (ax.xaxis, ax.yaxis):
        lo, hi = sorted(axis.get_view_interval())
        texts.extend(t.label1 for t in axis.get_major_ticks() if lo <= t.get_loc() <= hi)
    boxes = []
    for obj in texts:
        if not obj.get_visible() or not obj.get_text():
            continue
        rect = obj.get_window_extent()
        if not fig.bbox.contains(*rect.min) or not fig.bbox.contains(*rect.max):
            raise ValueError(f"Clipped text at {item['id']}: {obj.get_text()}")
        for text, box in boxes:
            if rect.overlaps(box) and not obj.get_rotation():
                print("Check overlap:", item["id"], obj.get_text(), text)
        boxes.append((obj.get_text(), rect))
    fig.clear()


def translate(row, translation, glossary):
    """Resolve ambiguous words by role and verify the reviewed target cell."""
    if row["original_question"] != translation["source_question"]:
        raise ValueError(f"Question changed at {row['source']}")
    for key in ("table_id", "series", "category"):
        if row[key] != translation[key]:
            raise ValueError(f"Source {key} changed for {translation['id']}")
    row["title"] = glossary["titles"][row["original_title"].strip()]
    # Some axis names in the source metadata do not match the printed ticks.
    row["category_axis"] = glossary["category_axes"][translation["category_key"]]
    if "value_axis" in translation:
        row["value_axis"] = translation["value_axis"]
    else:
        row["value_axis"] = glossary["value_axes"][row["original_axis"].strip()]
    for field in ("id", "unit", "question"):
        row[field] = translation[field]


def select_rows(args, manifest, glossary, test):
    split = manifest.get("split", "dev")
    if split == "test":
        if not args.dev_answers:
            raise ValueError("Test builds require --dev-answers for split validation")
        dev = [json.loads(line) for line in args.dev_answers.read_text(encoding="utf-8").splitlines()]
        if not dev or any(r["split"] != "dev" for r in dev):
            raise ValueError("Invalid dev reference")
        used = {r["table_id"] for r in dev}
        indexed = {r["id"]: r for r in test}
    elif split == "dev" and args.train_bar and not args.exclude_table_of:
        used = {r["table_id"] for r in test}
    else:
        raise ValueError("Use --train-bar for dev and restrict table exclusions to test")

    rows = []
    for entry in manifest["samples"]:
        kind, qid = entry["chart_type"], entry["id"]
        if kind not in KINDS or not re.fullmatch(r"[A-Za-z0-9_-]+", qid):
            raise ValueError(f"Invalid type or ID: {kind}, {qid}")
        if split == "dev":
            row = source(args.train_bar / kind / entry["chart"])
            row["split"] = split
        else:
            row = indexed.pop(qid, None)
            if not row or row["chart_type"] != kind or row["source"].split("/")[-1] != entry["chart"]:
                raise ValueError(f"Test ID/source disagreement: {qid}")
        if row["table_id"] in used:
            raise ValueError(f"Repeated source table at {row['source']}")
        if split == "dev":
            used.add(row["table_id"])
        translate(row, entry, glossary)
        if not row["question"].strip() or not row["unit"].strip():
            raise ValueError(f"Missing question or unit: {qid}")
        rows.append(row)
    if split == "test" and indexed:
        raise ValueError("Incomplete test manifest")
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing samples or duplicate IDs")
    if Counter(r["chart_type"] for r in rows) != Counter({k: manifest["per_type"] for k in KINDS}):
        raise ValueError("Unexpected sample mix")
    return rows


def build(args):
    manifest = read_json(args.translations)
    split = manifest.get("split", "dev")
    glossary = read_json(args.translations.parent / manifest["glossary"])
    test = inventory(args.test_bar, args.index)
    rows = select_rows(args, manifest, glossary, test)
    by_id = {r["id"]: r["table_id"] for r in rows}
    excluded = {by_id[q] for q in args.exclude_table_of}
    base = args.output
    images = base / split / "images"
    images.mkdir(parents=True, exist_ok=True)
    private = base / "tv1"
    private.mkdir(exist_ok=True)
    rng = random.Random(load_config(args.config)["seed"])
    options = [manifest[key] for key in ("fonts", "palettes", "positions")]
    questions, answers, runner, checks = [], [], [], []
    for choices in options:
        rng.shuffle(choices)
    for i, row in enumerate(rows):
        check = audit(row)
        checks.append(check)
        if row["table_id"] in excluded:
            check.update(scoring_label="", exclusion="excluded source table")
            continue
        if check["exclusion"]:
            continue
        if not check["scoring_label"]:
            raise ValueError(f"Review label before release: {row['id']}")
        style = [choices[i % len(choices)] for choices in options]
        filename = row["id"] + ".png"
        render(row, glossary["labels"], style, images / filename)
        questions.append(dict(id=row["id"], image=filename, question=row["question"]))
        runner.append(dict(qid=row["id"], image=filename, question=row["question"], split=split))
        answers.append({key: row[key] for key in ("id", "unit", "table_id", "chart_type", "split", "source")})
        answers[-1].update(answer=check["scoring_label"])
    if not answers:
        raise ValueError("No eligible questions")
    v7 = base / split / "questions.jsonl"
    current = base / "questions_runner.jsonl"
    write_jsonl(v7, questions)
    write_jsonl(current, runner)
    write_jsonl(private / "answers.jsonl", answers)
    write_jsonl(private / f"{split}_sources.jsonl", rows)
    write_csv(private / "label_audit.csv", checks)
    for name, file in [("v7", v7), ("runner", current)]:
        with ZipFile(base / f"{split}{len(answers)}_{name}.zip", "w", ZIP_DEFLATED) as package:
            package.write(file, "questions.jsonl")
            for q in questions:
                package.write(images / q["image"], "images/" + q["image"])
    print(split, len(answers), "images,", len(set(by_id.values()) - excluded), "tables")
    print(Counter(r["check"] for r in checks))
    print("Excluded:", Counter(r["exclusion"] for r in checks if r["exclusion"]))
    for kind in KINDS:
        group = [r for r in answers if r["chart_type"] == kind]
        print(kind, len(group), "images,", len({r["table_id"] for r in group}), "tables")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("test-bar", "index", "translations", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--train-bar", type=Path)
    parser.add_argument("--dev-answers", type=Path)
    parser.add_argument("--exclude-table-of", action="append", default=[], metavar="ID")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    build(parser.parse_args())
