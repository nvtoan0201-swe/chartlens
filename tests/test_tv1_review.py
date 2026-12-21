"""Synthetic TV1 review and release checks."""

from decimal import Decimal
from hashlib import sha256
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from chartlens.tv1.evaluate import load_pairs
from chartlens.tv1.freeze import apply_decision, freeze, validate, verify
from chartlens.tv1.prepare import lines, rounding_evidence
from chartlens.tv1.review import changes
from chartlens.tv1.translate import category_axis, question_for


@pytest.mark.parametrize("ticks,literal,expected", [
    (["2020", "2021"], "Tháng", "Năm"),
    (["Tháng 3", "Tháng 4"], "Nhóm sản phẩm", "Tháng"),
    (["Quần áo", "Điện tử"], "Tháng", "Nhóm sản phẩm"),
    (["2019", "Khác"], "Danh mục", "Danh mục"),
    (["A", "B"], "Thành phố", "Thành phố"),
])
def test_caption_requires_consistent_ticks(ticks, literal, expected):
    axis = category_axis(ticks, literal)
    assert axis == expected
    vi = dict(x_label=axis, literal_x_label=literal, title="Example")
    assert bool(list(changes(vi))) == (literal != axis)


def test_questions_preserve_scale_and_distinguish_target_roles():
    q = question_for("Doanh thu", "nghìn USD", ["2020"], ["A"], 0, 0, "Năm")
    assert "A vào năm 2020" in q and q.endswith("bao nhiêu nghìn USD?")
    q = question_for("Số huy chương", "", ["Vàng"], [""], 0, 0, "Loại huy chương")
    assert "số huy chương vàng" in q
    q = question_for("Điểm", "thang 10", ["A", "B"], ["A", "B"], 1, 0, "Nhóm")
    assert "cột «A»" in q and "chuỗi «B»" in q
    tie = SimpleNamespace(label_check="rounding_review", target=Decimal("1.15"))
    assert "half-up 1.2, float .1f 1.1" in rounding_evidence(tie)


def choice(qid, action="keep", notes="", label="", second=""):
    return dict(id=qid, decision=action, review_notes=notes, scoring_label=label, second_reviewer=second)


def test_manual_confirmation():
    row = dict(id="a", source_label="10.0", decision="review", layout_flags=[])
    with pytest.raises(ValueError, match="notes"):
        apply_decision(row, choice("a"), "One")
    with pytest.raises(ValueError, match="missing review"):
        apply_decision(row, choice("a", ""), "One")
    for other in ("", " one "):
        with pytest.raises(ValueError, match="second reviewer"):
            apply_decision(row, choice("a", "corrected", "checked", "11", other), "One")
    with pytest.raises(ValueError, match="corrected number"):
        apply_decision(row, choice("a", "corrected", "checked", "11,1", "Two"), "One")
    revised = apply_decision(row, choice("a", "corrected", "checked", "11.1", "Two"), "One")
    assert revised["scoring_label"] == "11.1" and revised["source_label"] == "10.0"
    kept = apply_decision(row, choice("a", notes="source convention", label="99"), "One")
    assert kept["scoring_label"] == row["source_label"]


def make_draft(tmp_path):
    draft = tmp_path / "draft"
    private = draft / "private"
    private.mkdir(parents=True)
    rows = []
    for i, status in enumerate(["keep", "review", "keep", "holdout"]):
        split, qid = ("dev" if i == 0 else "test"), f"0{i}"
        file = draft / split / "images" / f"{qid}.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(qid.encode())
        rows.append(dict(id=qid, decision=status, chart_type="vertical_single", split=split,
                         source_label="7", scoring_label="", label_check="exact", table_id=qid,
                         translation={"question": "Giá trị?"}, layout_flags=[],
                         reviewer="", second_reviewer="", review_notes="",
                         image_sha256=sha256(file.read_bytes()).hexdigest()))
    review = private / "review.jsonl"
    review.write_text(lines(rows), encoding="utf-8")
    (private / "inventory.json").write_text("{}", encoding="utf-8")
    decisions = dict(revision=sha256(review.read_bytes()).hexdigest(), reviewer="One",
                     decisions=[choice("00"), choice("01", notes="checked"),
                                choice("02", "exclude", "unresolved")])
    return draft, decisions


def test_snapshot_excludes_private_fields_and_omitted_ids(tmp_path):
    draft, decisions = make_draft(tmp_path)
    file, result = tmp_path / "input.json", tmp_path / "approved"
    file.write_text(json.dumps(decisions), encoding="utf-8")
    report = freeze(draft, file, result)
    verify(result)
    assert report["test"]["expected_ABCD_rows"] == 4
    assert report["decisions"] == {"keep": 2, "exclude": 1, "holdout": 1}
    with ZipFile(result / "test.zip") as z:
        assert set(z.namelist()) == {"questions.jsonl", "questions.runner.jsonl", "images/01.png"}
        assert set(json.loads(z.read("questions.jsonl"))) == {"id", "image", "question"}
        assert set(json.loads(z.read("questions.runner.jsonl"))) == {"qid", "image", "question", "split"}
    predictions = tmp_path / "results.jsonl"
    predictions.write_text(lines([dict(qid="01", config="A", prediction=7)]), encoding="utf-8")
    labels = result / "private" / "test.answers.jsonl"
    gold, _ = load_pairs(labels, [predictions], "A")
    assert list(gold) == ["01"]
    with pytest.raises(ValueError, match="full reviewed"):
        load_pairs(labels, [predictions], "A", 1)
    with pytest.raises(FileExistsError):
        freeze(draft, file, result)
    labels.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Snapshot changed"):
        verify(result)


def test_review_rejects_stale_or_incomplete_input(tmp_path):
    draft, decisions = make_draft(tmp_path)
    with pytest.raises(ValueError, match="different review"):
        validate(draft, dict(decisions, revision="old"))
    with pytest.raises(ValueError, match="Decision IDs"):
        validate(draft, dict(decisions, decisions=decisions["decisions"][:-1]))
    (draft / "test/images/01.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="image changed"):
        validate(draft, decisions)
