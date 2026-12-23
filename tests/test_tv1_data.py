import json

import pytest
from PIL import Image

from chartlens.prepare_tv1 import audit, normalize, source, table_id, translate


def test_glossary_uses_verified_axis_and_cell():
    source_row = dict(original_title="Sales", original_axis="Sales ", original_category_axis="Region",
                      original_question="Sales in Q1?", table_id="t1", series="East", category="Q1")
    translation = dict(id="001", source_question="Sales in Q1?", table_id="t1", series="East",
                       category="Q1", category_key="Quarter", unit="USD", question="Doanh số quý I?")
    glossary = {"titles": {"Sales": "Doanh số"}, "value_axes": {"Sales": "Doanh số"},
                "category_axes": {"Quarter": "Quý"}, "labels": {"Sales": "Kinh doanh"}}
    translate(source_row, translation, glossary)
    assert source_row["category_axis"] == "Quý"
    assert source_row["value_axis"] == "Doanh số"
    with pytest.raises(ValueError, match="category"):
        translate(source_row, dict(translation, category="Q2"), glossary)


def test_same_table_across_layouts():
    train = {"header": ["Country", "Jan", "Feb"],
             "data_points": [{"Country": "Laos", "Jan": 4.0, "Feb": 5.0}]}
    test = {"x_data": ["Feb", "Jan"], "legend": [" Laos "], "y_data": [[5, 4]]}
    assert table_id(*normalize(train)) == table_id(*normalize(test))
    test["y_data"] = [[4, 5]]
    assert table_id(*normalize(train)) != table_id(*normalize(test))


def test_train_single_only_reads_visible_row(tmp_path):
    folder = tmp_path / "train/bar/vertical_single/chart_0"
    folder.mkdir(parents=True)
    table = {"title": "Sales", "y_label": "USD", "header": ["Shop", "Jan", "Feb"],
             "data_points": [{"Shop": "A", "Jan": 1, "Feb": 2.15},
                             {"Shop": "B", "Jan": 5, "Feb": 2.1}]}
    meta = {"chart_type": "bar", "image_type": "vertical_single"}
    qa = {"NQA": {"query": "What is the Sales of Feb?", "label": "2.1"}}
    for name, data in [("table", table), ("meta", meta), ("QA", qa)]:
        (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    Image.new("RGB", (10, 10)).save(folder / "image.png")
    record = source(folder)
    assert record["series"] == "A"
    assert record["table_value"] == "2.15"
    assert audit(dict(record, split="dev", id="001"))["scoring_label"] == ""


def test_test_build_excludes_whole_table_and_keeps_gold_private(tmp_path, monkeypatch):
    from argparse import Namespace
    from zipfile import ZipFile

    from chartlens import prepare_tv1 as prep
    from chartlens.io import write_jsonl

    dev = tmp_path / "dev.jsonl"
    write_jsonl(dev, [dict(split="dev", table_id="dev")])
    rows, entries = [], []
    for i, kind in enumerate(prep.KINDS):
        common = dict(id=str(i), chart_type=kind, table_id=str(i // 2), category="Jan", series="")
        rows.append(dict(common, source=f"test/bar/{kind}/chart_1", split="test",
                         original_title="T", original_question="Q", original_axis="Y",
                         original_label="2.1", table_value="2.15"))
        entries.append(dict(common, chart="chart_1", source_question="Q", category_key="Month",
                            value_axis="Giá", question="Giá tháng 1?", unit="USD"))
    opts = dict(samples=entries, per_type=1, split="test", fonts=["f"], palettes=[["p"]],
                positions=["right"], glossary="g.json")
    args = Namespace(dev_answers=dev, translations=tmp_path / "m.json", output=tmp_path,
                     test_bar=None, index=None, config=tmp_path / "config.yaml", exclude_table_of=["0"])
    args.config.write_text("seed: 1", encoding="utf-8")
    args.translations.write_text(json.dumps(opts), encoding="utf-8")
    glossary = dict(titles={"T": "Title"}, category_axes={"Month": "Month"}, labels={})
    (tmp_path / "g.json").write_text(json.dumps(glossary), encoding="utf-8")
    monkeypatch.setattr(prep, "inventory", lambda *_: rows)
    monkeypatch.setattr(prep, "render", lambda *a: Image.new("RGB", (5, 5)).save(a[-1]))
    prep.build(args)
    with ZipFile(tmp_path / "test4_v7.zip") as package:
        assert len(package.namelist()) == 5
        questions = [json.loads(line) for line in package.read("questions.jsonl").splitlines()]
        assert [q["id"] for q in questions] == ["2", "3", "4", "5"]
        assert all(set(q) == {"id", "image", "question"} for q in questions)
    assert prep.audit(rows[0])["scoring_label"] == "2.1"
    assert prep.audit(dict(rows[0], original_label="3"))["scoring_label"] == ""
    rounded = prep.audit(dict(rows[0], original_label="0.3", table_value="0.32"))
    assert rounded["exclusion"] and rounded["scoring_label"] == ""
    write_jsonl(dev, [dict(split="dev", table_id="1")])
    with pytest.raises(ValueError, match="Repeated source table"):
        prep.build(args)
