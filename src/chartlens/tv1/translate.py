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
    if label.startswith("Doanh số tháng "):
        return label.removeprefix("Doanh số "), True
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


def category_axis(categories, literal):
    """Use the plotted dimension when the source caption describes the legend."""
    # Restrict changes to the tick vocabularies inspected in the source tables.
    groups = [
        (r"(?:19|20)\d{2}", "Năm"),
        (r"(?:Doanh số tháng |Tháng )(?:[1-9]|1[0-2])", "Tháng"),
        (r"Quý [1-4]", "Quý"), (r"Học kỳ [12]", "Học kỳ"),
        (r"Miền (?:Bắc|Trung|Nam|Đông|Tây)", "Khu vực"),
        (r"Máy tính để bàn|Di động", "Loại thiết bị"),
        (r"Kho [AB]", "Kho"), (r"Hộ gia đình [AB]", "Hộ gia đình"),
        (r"Địa điểm [AB]", "Địa điểm"), (r"Dự án [AB]", "Dự án"),
        (r"Điện tử|May mặc|Quần áo|Đồ gia dụng|Nhà cửa và vườn", "Nhóm sản phẩm"),
        (r"Xuất sắc|Tốt|Trung bình", "Mức đánh giá"),
    ]
    for pattern, caption in groups:
        if categories and all(re.fullmatch(pattern, s) for s in categories):
            return caption
    return literal


def question_for(metric, unit, cats, series, row, col, axis):
    category, when = describe(cats[col])
    name, period = describe(series[row])
    noun = metric if metric.isupper() or metric.startswith("CO") else metric[0].lower() + metric[1:]
    if period:
        target = f"của {category} vào {name}"
    elif when:
        target = f"của {name} vào {category}" if name else f"vào {category}"
    elif axis == "Loại huy chương" and not name:
        noun, target = "số huy chương", category.lower()
    elif axis == "Môn học" and name:
        target = f"{category} của {name}"
    elif axis == "Nhóm tuổi" and name:
        target = f"thuộc {category} của {name}"
    elif axis == "Khu vực" and name:
        target = f"của {name} tại {category}"
    elif name and (name.isdigit() or set(cats) & set(series)):
        # Repeated names on both axes need the roles to be explicit.
        target = f"ở cột «{category}» trong chuỗi «{name}»"
    elif name:
        target = f"của {name} ứng với {category}"
    else:
        target = f"của {category}"
    # Mention explicit scales, especially millions and thousands. Never convert values.
    suffix = ""
    if unit == "%":
        suffix = " phần trăm"
    elif unit and not unit.startswith("thang ") and unit not in {
        "KPI", "GPA", "lượt", "lượt truy cập", "lượt xem trang"
    }:
        suffix = f" {unit}"
    return f"Theo biểu đồ, {noun} {target} là bao nhiêu{suffix}?"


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
    literal = words[chart.x_label]
    axis = category_axis(cats, literal)
    heading = title
    if axis == "Năm" and chart.split == "test" and not any(series):
        heading = glossary["year_headings"].get(chart.title, title)
    question = question_for(metric, unit, cats, series, chart.row, chart.col, axis)
    return dict(title=heading, categories=cats, series=series, x_label=axis,
                literal_x_label=literal, literal_title=title, y_label=y,
                unit=unit or glossary["implicit_units"][metric], question=question)
