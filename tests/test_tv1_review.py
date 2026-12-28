"""Synthetic TV1 review and release checks."""

from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import yaml

from chartlens.tv1.evaluate import load_pairs
from chartlens.tv1.freeze import apply_decision, freeze, validate, verify
from chartlens.tv1.prepare import lines, rounding_evidence
from chartlens.tv1.review import changes
from chartlens.tv1.translate import category_axis, question_for, translate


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
    tie = SimpleNamespace(label_check="rounding_review", target=Decimal("1.15"), label="1.1")
    assert "half-up 1.2, float .1f 1.1" in rounding_evidence(tie)
    risk = SimpleNamespace(label_check="rounded", target=Decimal("0.42"), label="0.4")
    # Exactly five percent is still valid.
    assert "outside" not in rounding_evidence(risk)
    risk.target = Decimal("0.43")
    assert "outside Acc@5%" in rounding_evidence(risk)


def test_translation_uses_the_chart_context():
    q = question_for("Số sách bán ra", "", ["Lịch sử"], [""], 0, 0, "Thể loại")
    assert "thể loại Lịch sử" in q and "môn" not in q
    q = question_for("Số sản phẩm bị trả lại", "", ["Tháng 1"], ["Hàng lỗi"], 0, 0, "Tháng")
    assert "do hàng lỗi" in q
    glossary = yaml.safe_load((Path(__file__).parents[1] / "configs/tv1_vi.yaml").read_text("utf-8"))
    assert glossary["labels"]["Number of Visitors"] != glossary["labels"]["Number of Visits"]
    numbers = [n for _, indexes in glossary["test_single_keys"].values() for n in indexes]
    assert sorted(numbers) == list(range(1, 51))
    chart = SimpleNamespace(title="Monthly Website Traffic", x_label="Year", y_label="Number of Visitors",
                            row=0, col=1, categories=["2000", "2001"], series=[""], split="test",
                            kind="vertical_single", folder="example/chart_4")
    vi = translate(chart, glossary)
    assert vi["display_key"]["source"] == "Website X"
    assert "số người truy cập" in vi["question"] and vi["unit"] == "người"
    chart.kind += "_wi_anno"
    annotated = translate(chart, glossary)
    assert annotated["display_key"] is None
    assert annotated["question"] == vi["question"] and vi["series"] == [""]


@pytest.mark.parametrize("split,kind,inverted", [
    ("test", "horizontal_multi", True), ("test", "horizontal_single", True),
    ("test", "horizontal_single_wi_anno", False), ("dev", "horizontal_multi", False),
    ("dev", "horizontal_single", False), ("test", "vertical_single", False),
])
def test_render_matches_source_order(tmp_path, monkeypatch, split, kind, inverted):
    pytest.importorskip("matplotlib")
    from chartlens.tv1.render import FigureCanvasAgg, render

    multi = kind.endswith("_multi")
    names = ["A", "B"] if multi else [""]
    values = [[Decimal(1), Decimal(2)] for _ in names]
    chart = SimpleNamespace(kind=kind, split=split, series=names, categories=["X", "Y"], values=values)
    vi = dict(series=names, categories=chart.categories, title="Tổng", x_label="Nhóm", y_label="Số lượng")
    if kind.endswith("_single") and split == "test":
        vi["display_key"] = {"source": "City A", "vi": "Thành phố A"}
    observed = {}

    def inspect(canvas, path):
        ax = canvas.figure.axes[0]
        observed["inverted"] = bool(ax.yaxis_inverted())
        observed["keys"] = ax.get_legend_handles_labels()[1]
        observed["printed"] = bool(ax.texts)

    monkeypatch.setattr(FigureCanvasAgg, "print_png", inspect)
    info = render(chart, vi, tmp_path / "example.png", 0)
    assert observed["inverted"] == inverted
    assert observed["printed"] == kind.endswith("_wi_anno")
    expected = names if multi else ["Thành phố A"] if vi.get("display_key") else []
    assert observed["keys"] == expected
    assert (info["legend"] == "none") == (not expected)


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
