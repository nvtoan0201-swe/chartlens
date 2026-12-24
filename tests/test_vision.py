"""CPU tests of chart geometry and decisions. No external OCR executable required."""

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from chartlens import tools
from chartlens.config import load_config
from chartlens.pipelines.fixed import FixedPipeline
from chartlens.schema import Sample
from chartlens.toolkit import ToolNotFound, load_toolkit
from chartlens.tools.layout import Layout, Patch, segment
from chartlens.tools.ocr import Observations, _to_original
from conftest import FakeModel

BLUE = (20, 80, 210)
RED = (191, 44, 50)


@pytest.fixture
def settings():
    return load_config(Path(__file__).parents[1] / "configs/default.yaml")["vision"]


def chart():
    img = Image.new("RGB", (480, 380), "white")
    draw = ImageDraw.Draw(img)
    draw.line((60, 50, 60, 300, 440, 300), fill="black")
    draw.rectangle((100, 150, 129, 299), fill=BLUE)
    draw.rectangle((133, 100, 162, 299), fill=RED)
    draw.rectangle((300, 180, 329, 299), fill=BLUE)
    draw.rectangle((333, 120, 362, 299), fill=RED)
    draw.rectangle((200, 10, 224, 20), fill=BLUE)
    return img


def word(role, text, box, confidence=95, **extra):
    return dict(role=role, text=text, box=box, confidence=confidence, **extra)


@pytest.fixture
def observations(settings):
    layout, _ = segment(chart(), settings)
    ocr = Observations(layout, settings)
    ocr.extend([
        word("legend", "Miền Đông", (230, 7, 328, 22), color=BLUE, swatch=(200, 10, 225, 21)),
        word("category", "Quý I", (110, 311, 150, 330)),
        word("category", "Quý II", (308, 311, 354, 330)),
        word("tick", "0", (38, 294, 50, 306)),
        word("tick", "80", (38, 94, 50, 106)),
    ])
    return ocr


def test_real_segmentation_and_both_interfaces(observations, tmp_path, monkeypatch):
    module = load_toolkit("chartlens.tools")
    assert module.get_color is module.legend_color and module.locate_bar is module.find_bar
    image = chart()
    path = tmp_path / "sample.png"
    image.save(path)
    color = tools.get_color(image, observations, "mien dong")
    bar = tools.locate_bar(image, observations, "Quý I", color)
    assert bar.box == (100, 150, 130, 300) and bar.orientation == "vertical"
    assert image.getpixel((100, 150)) == BLUE
    assert bar.annotated.getpixel((100, 150)) != BLUE
    assert tools.measure_value(image, observations, bar) == 60
    monkeypatch.setattr(module, "read_text", lambda image: observations)
    model = FakeModel(json.dumps({"category": "Quý I", "series": "Miền Đông"}))
    result = FixedPipeline(model, module)(Sample("q", str(path), "question"))
    assert result["trace"]["bar"]["edge"] == bar.edge
    assert result["prediction"] == 60
    json.dumps(result)


def test_wrong_group_or_color_does_not_pick_a_neighbour(observations):
    with pytest.raises(ToolNotFound, match="series required"):
        tools.locate_bar(chart(), observations, "Quý I")
    with pytest.raises(ToolNotFound, match="color"):
        tools.locate_bar(chart(), observations, "Quý I", (0, 255, 0))
    with pytest.raises(ToolNotFound, match="category"):
        tools.locate_bar(chart(), observations, "Quý III", BLUE)
    with pytest.raises(ToolNotFound, match="legend") as err:
        tools.get_color(chart(), observations, "Miền Tây")
    assert err.value.boxes == [(230, 7, 328, 22)]


def test_negative_horizontal_bar_and_nonzero_axis(settings):
    image = Image.new("RGB", (410, 360), "white")
    draw = ImageDraw.Draw(image)
    draw.line((50, 40, 50, 300, 380, 300), fill="black")
    draw.rectangle((100, 80, 199, 129), fill=BLUE)
    draw.rectangle((200, 185, 310, 234), fill=BLUE)
    layout, _ = segment(image, settings)
    rows = Observations(layout, settings)
    rows.extend([word("category", "A", (19, 92, 35, 115)),
                 word("tick", "-30", (40, 310, 60, 330)),
                 word("tick", "30", (340, 310, 360, 330))])
    bar = tools.locate_bar(image, rows, "A")
    assert bar.orientation == "horizontal" and bar.edge == 100
    assert tools.measure_value(image, rows, bar) == -20
    assert tools.interpolate(150, 100, 50, 200, 90) == 70
    assert tools.interpolate(150, 300, 0, 100, 80) == 60


def test_vertical_negative_and_label_below(settings):
    image = chart()
    rows = Observations(Layout(True, 120, 40, 10, 300, [
        Patch((90, 120, 130, 180), BLUE), Patch((220, 60, 260, 120), BLUE)], []), settings)
    rows.extend([word("category", "A", (90, 310, 125, 329)),
                 word("candidate", "−6,2", (95, 185, 125, 200))])
    bar = tools.locate_bar(image, rows, "A")
    assert bar.edge == 180
    assert tools.read_value_label(image, rows, bar) == {"status": "success", "value": -6.2}


def test_reject_unreliable_ticks(observations):
    bar = tools.locate_bar(chart(), observations, "Quý I", BLUE)
    observations[-1]["confidence"] = 12
    with pytest.raises(ToolNotFound, match="axis"):
        tools.measure_value(chart(), observations, bar)
    with pytest.raises(ToolNotFound):
        tools.interpolate(120, 100, 2, 100, 4)
    observations[-1]["confidence"] = 99
    observations.append(word("tick", "5", (38, 194, 50, 206)))
    with pytest.raises(ToolNotFound, match="axis"):
        tools.measure_value(chart(), observations, bar)


def test_ignore_neighbor_and_ticks_then_flag_competing_or_uncertain_labels(observations):
    img = chart()
    bar = tools.locate_bar(img, observations, "Quý I", BLUE)
    observations.extend([word("candidate", "8", (132, 130, 153, 145)),
                         word("tick", "6", (104, 130, 123, 145))])
    assert tools.read_value_label(img, observations, bar)["status"] == "missing"
    observations.append(word("candidate", "0", (104, 130, 123, 145)))
    assert tools.read_value_label(img, observations, bar) == {"status": "success", "value": 0}
    observations[-1]["confidence"] = 20
    assert tools.read_value_label(img, observations, bar)["status"] == "ambiguous"
    observations[-1]["confidence"] = 95
    observations.append(word("candidate", "5", (108, 130, 122, 143)))
    assert tools.read_value_label(img, observations, bar)["status"] == "ambiguous"


def test_map_zoom_and_crop_once(observations):
    _to_original(observations, lambda x, y: (100 + x / 2, 50 + y / 2))
    assert observations[0]["swatch"] == (200, 55, 212, 60)
    assert observations.layout.baseline == 200
    bar = tools.locate_bar(chart(), observations, "Quý I", BLUE)
    assert bar.edge == 125 and bar.box == (150, 125, 165, 200)
    assert tools.measure_value(chart(), observations, bar) == 60


def test_no_geometry_fails_closed(settings):
    with pytest.raises(ToolNotFound, match="bars"):
        tools.read_text(Image.new("RGB", (300, 300), "white"), settings=settings)


def test_restricted_text_matching(observations):
    observations[1]["text"] = "Budi sáng"
    assert tools.locate_bar(chart(), observations, "Buổi sáng", BLUE).edge == 150
    observations[1]["text"] = "Tháng 12"
    with pytest.raises(ToolNotFound):
        tools.locate_bar(chart(), observations, "Tháng 11", BLUE)

def test_inspector_label_priority_and_axis_errors(monkeypatch, observations, settings):
    from chartlens.tools import __main__ as inspector

    monkeypatch.setattr(inspector, "read_text", lambda *a, **kw: observations)
    img = chart()
    trace, _ = inspector.inspect(img, "Quý I", "Miền Đông", settings)
    assert trace["source"] == "measure_value" and trace["prediction"] == 60
    observations.append(word("candidate", "0", (104, 130, 123, 145)))
    trace, _ = inspector.inspect(img, "Quý I", "Miền Đông", settings)
    assert trace["source"] == "read_value_label" and trace["prediction"] == 0
    observations[-1]["confidence"] = 10
    trace, _ = inspector.inspect(img, "Quý I", "Miền Đông", settings)
    assert trace["label"]["status"] == "ambiguous" and trace["prediction"] == 60
    observations[-2]["confidence"] = 0
    trace, _ = inspector.inspect(img, "Quý I", "Miền Đông", settings)
    assert trace["step"] == "measure_value" and trace["prediction"] is None
    trace, _ = inspector.inspect(img, "Quý I", "Missing", settings)
    assert trace["step"] == "get_color" and trace["review_boxes"]


def test_batch_ocr_pixel_boxes_preserve_text_and_confidence(monkeypatch, settings):
    from chartlens.tools import ocr
    import numpy as np

    def fake_data(image, **kwargs):
        assert kwargs["lang"] == "vie+eng"
        return dict(text=["Miền", "Đông"], conf=[94, 92], top=[22, 22], height=[32, 32])

    monkeypatch.setattr(ocr.pytesseract, "image_to_data", fake_data)
    patch = Patch((200, 10, 225, 21), BLUE)
    rows = list(ocr._recognize(np.zeros((130, 480), np.uint8),
                              [("legend", (230, 7, 328, 22), patch)], settings, False))
    assert rows == [word("legend", "Miền Đông", (230, 7, 328, 22), 92,
                         swatch=patch.box, color=BLUE)]
