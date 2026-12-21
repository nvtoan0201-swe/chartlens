"""Translate a chart and its verified target cell with one shared glossary."""

import re


def translate_label(text, words):
    if not text or re.fullmatch(r"[\d.+-]+", text):
        return text
    if text in words:
        return words[text]
    base, _, suffix = text.rpartition(" ")
    if base in words and re.fullmatch(r"[A-Z]|\d+", suffix):
        return f"{words[base]} {suffix}"
    raise ValueError(f"Missing translation for {text!r}")


def describe(label):
    if re.fullmatch(r"\d{4}", label):
        return f"năm {label}", True
    if re.fullmatch(r"\d{4}-\d\d-\d\d", label):
        return f"ngày {label}", True
    if label.startswith(("Tháng ", "Quý ", "Học kỳ ", "Thứ ")):
        return label[0].lower() + label[1:], True
    if label in {"Kinh doanh", "Tài chính", "Tiếp thị", "Nhân sự", "Thanh toán",
                 "Hỗ trợ khách hàng", "Hỗ trợ kỹ thuật"}:
        return "bộ phận " + label, False
    if label in {"Toán", "Tiếng Anh", "Khoa học", "Địa lý", "Lịch sử", "Tin học",
                 "Mỹ thuật", "Âm nhạc", "Kinh tế"}:
        return "môn " + label, False
    if label in {"Sách", "Điện tử", "Quần áo", "Làm đẹp", "Đồ gia dụng", "May mặc"}:
        return "nhóm " + label, False
    if re.fullmatch(r"\d+(-\d+|\+)", label):
        return f"nhóm tuổi {label}", False
    return label, False


def translate(chart, glossary):
    words = glossary["labels"]
    title = glossary["titles"][chart.title]
    cats = [translate_label(x, words) for x in chart.categories]
    series = [translate_label(x, words) for x in chart.series]
    if "multi" in chart.kind:
        series = ["Kinh doanh" if s == "Sales" else name for s, name in zip(chart.series, series)]
    if chart.split == "dev" and chart.series == ["Sales"]:
        series = ["Kinh doanh"]
    if chart.split == "dev" and chart.series == ["Returns"]:
        series = ["Đổi trả"]
    if len(set(cats)) != len(cats) or len(set(series)) != len(series):
        raise ValueError(f"Ambiguous translations in {chart.qid}")

    metric, sep, unit = chart.y_label.partition(" (")
    metric = words[metric]
    if chart.split == "test":
        number = int(chart.folder.rsplit("_", 1)[1])
        family = "multi" if chart.kind.endswith("_multi") else "single"
        unit = next((name for name, ids in glossary["test_units"][family].items()
                     if number in ids), "")
        if family == "multi" and number == 1:
            metric = "Tốc độ tăng trưởng GDP"
    elif sep:
        unit = glossary["units"][unit.removesuffix(")")]
    y = f"{metric} ({unit})" if unit else metric
    category, when = describe(cats[chart.col])
    name, period = describe(series[chart.row])
    if period:
        target = f"của {category} vào {name}"
    elif when:
        target = f"của {name} vào {category}" if name else f"vào {category}"
    else:
        target = f"của {name} ở mục {category}" if name else f"của {category}"
    noun = metric if metric.isupper() or metric.startswith("CO") else metric[0].lower() + metric[1:]
    question = f"Theo biểu đồ, {noun} {target} là bao nhiêu?"
    return dict(title=title, categories=cats, series=series, x_label=words[chart.x_label],
                y_label=y, unit=unit, question=question)
