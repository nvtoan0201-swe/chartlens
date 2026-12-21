"""Normalize the two ChartBench schemas, locate the requested cell and audit the label."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

from . import TYPES


@dataclass
class Chart:
    qid: str
    split: str
    kind: str
    folder: str
    table_id: str
    title: str
    x_label: str
    y_label: str
    categories: list
    series: list
    values: list
    query: str
    label: str
    row: int
    col: int

    @property
    def target(self):
        return self.values[self.row][self.col]

    @property
    def label_check(self):
        # The dataset reports NQA answers to one decimal place. Preserve them.
        gold = Decimal(self.label)
        if self.target == gold:
            return "exact"
        if self.target.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) == gold:
            return "rounded"
        if Decimal(format(float(self.target), ".1f")) == gold:
            return "rounding_review"
        return "mismatch"


def table_id(categories, series, values):
    """Identify the plotted data, ignoring chart layout and annotation style."""
    text = lambda x: " ".join(str(x).casefold().split())
    numbers = [[format(v.normalize(), "f") if v else "0" for v in row] for row in values]
    content = [list(map(text, categories)), list(map(text, series)), numbers]
    return sha256(json.dumps(content, separators=(",", ":")).encode()).hexdigest()[:20]


def normalize(table, multi):
    if "data_points" in table:
        # ChartBench train uses column headers for ticks. Single charts plot row 0.
        key, *categories = table["header"]
        rows = table["data_points"] if multi else table["data_points"][:1]
        series = [str(r[key]) for r in rows]
        values = [[r[c] for c in categories] for r in rows]
    else:
        categories = table["x_data"]
        series = table.get("legend") or [""]
        values = table["y_data"] if multi else [table["y_data"]]
    if not categories or not series or len(values) != len(series):
        raise ValueError("Missing or inconsistent rows")
    if any(len(row) != len(categories) for row in values):
        raise ValueError("Wrong table orientation")
    values = [[Decimal(str(v)) for v in row] for row in values]
    if not all(v.is_finite() for row in values for v in row):
        raise ValueError("Non-finite chart value")
    return list(map(str, categories)), list(map(str, series)), values


def locate(query, categories, series, x_label, multi):
    # Match the question, never search for the answer in the table.
    matches = []
    for row, name in enumerate(series):
        for col, category in enumerate(categories):
            target = f"{name} at {x_label} {category}" if multi else category
            if query.endswith(f" of {target}?"):
                matches.append((row, col))
    if len(matches) != 1:
        raise ValueError(f"Expected one cell for {query!r}, found {len(matches)}")
    return matches[0]


def test_index(root):
    index = {}
    with (root / "test.jsonl").open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            tag = item["type"]
            if tag["task"] == "NQA" and tag["chart"] == "bar" and tag["image"] in TYPES:
                folder = item["image"].removeprefix("./data/").removesuffix("/image.png")
                if folder in index or len(item["conversation"]) != 1:
                    raise ValueError(f"Ambiguous test question for {folder}")
                index[folder] = item
    return index


def read_chart(root, folder, index):
    path = root / folder
    split, _, kind, chart = folder.split("/")
    def read(filename):
        return json.loads((path / filename).read_text(encoding="utf-8"), parse_float=Decimal)

    meta = read("meta.json")
    if meta["chart_type"] != "bar" or meta["image_type"] != kind:
        raise ValueError(f"Metadata mismatch at {folder}")
    with Image.open(path / "image.png") as image:
        image.verify()
    qa = read("QA.json")["NQA"]
    if split == "test":
        entry = index[folder]
        gold = entry["conversation"][0]
        if qa["query"] != gold["query"] or Decimal(qa["label"]) != Decimal(gold["label"]):
            raise ValueError(f"Test index mismatch at {folder}")
        qid = str(entry["id"])
    else:
        qid = f"dev-{TYPES.index(kind) + 1}-{chart.removeprefix('chart_')}"
    multi = kind.endswith("_multi")
    table = read("table.json")
    cats, series, values = normalize(table, multi)
    row, col = locate(qa["query"], cats, series, table["x_label"], multi)
    return Chart(qid, "test" if split == "test" else "dev", kind, folder,
                 table_id(cats, series, values), table["title"].strip(),
                 table["x_label"].strip(), table["y_label"].strip(), cats, series,
                 values, qa["query"], str(qa["label"]), row, col)


def select(root: Path):
    """Keep all test candidates and select distinct dev tables in stable numeric order."""
    index = test_index(root)
    test = [read_chart(root, folder, index) for folder in index]
    if len({x.qid for x in test}) != len(test):
        raise ValueError("Duplicate test ID")
    seen = {x.table_id for x in test}
    pools = {}
    for kind in TYPES:
        if sum(c.kind == kind for c in test) != 50:
            raise ValueError(f"Expected 50 test candidates for {kind}")
        dev = pools[kind] = []
        paths = (root / "train" / "bar" / kind).glob("chart_*")
        for path in sorted(paths, key=lambda p: int(p.name.split("_")[1])):
            chart = read_chart(root, path.relative_to(root).as_posix(), index)
            if chart.table_id in seen:
                continue
            seen.add(chart.table_id)
            dev.append(chart)
            if len(dev) == 10:
                break
        if len(dev) != 10:
            raise ValueError(f"Insufficient distinct dev tables for {kind}")
    # Prefixes of length 12 and 30 are balanced across the six kinds.
    return [pools[k][i] for i in range(10) for k in TYPES], test
