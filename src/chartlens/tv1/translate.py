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
    if axis == "Thể loại" and not name:
        target = f"thuộc thể loại {cats[col]}"
    elif metric == "Số sản phẩm bị trả lại" and name:
        target = f"do {name.lower()} vào {category}"
    elif metric == "Chi phí" and not name:
        target = f"cho mục {cats[col]}"
    elif metric == "Số người truy cập" and name:
        origin = name if name.startswith("Trang web ") else f"từ nguồn {name}"
        target = f"{origin} vào {category}" if when else f"{origin} trên {category}"
    elif metric == "Số người truy cập" and axis == "Khu vực":
        target = f"từ {category}"
    elif period:
        target = f"của {category} vào {name}"
    elif when:
        if metric == "Tỷ lệ khách hàng rời bỏ" and name in {"Cơ bản", "Cao cấp", "Doanh nghiệp"}:
            name = f"gói {name}"
        if metric == "Số lượt tải" and name == "Khác":
            name = "nhóm nền tảng Khác"
        target = f"của {name} vào {category}" if name else f"vào {category}"
    elif axis == "Loại huy chương" and not name:
        noun, target = "số huy chương", category.lower()
    elif axis == "Môn học" and name:
        target = f"{category} của {name}"
    elif axis == "Nhóm tuổi" and name:
        target = f"thuộc {category} của {name}"
    elif axis == "Khu vực" and name:
        target = f"của {name} tại {category}"
    elif name and (name.isdigit() or set(cats) & set(series) or name == "Máy tính xách tay"):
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
    display_key = None
    if chart.split == "test":
        number = int(chart.folder.rsplit("_", 1)[1])
        family = "multi" if chart.kind.endswith("_multi") else "single"
        unit = next((name for name, ids in glossary["test_units"][family].items()
                     if number in ids), "")
        if family == "multi" and number == 1:
            metric = "Tốc độ tăng trưởng GDP"
        if chart.kind.endswith("_single") and not any(series):
            matches = [(original, label) for original, (label, ids) in glossary["test_single_keys"].items()
                       if number in ids]
            if len(matches) != 1:
                raise ValueError(f"Check source PNG legend for {chart.qid}")
            original, label = matches[0]
            display_key = {"source": original, "vi": label}
    elif sep:
        unit = glossary["units"][unit.removesuffix(")")]
    y = f"{metric} ({unit})" if unit else metric
    literal = words[chart.x_label]
    axis = category_axis(cats, literal)
    heading = title
    if axis == "Năm" and chart.split == "test" and not any(series):
        heading = glossary["year_headings"].get(chart.title, title)
    question_metric = {
        "Annual Sales Growth": "Tỷ lệ tăng trưởng doanh số",
        "Stock Price Performance": "Giá cổ phiếu",
        "Stock Prices": "Giá cổ phiếu",
        "Customer Acquisition Cost": "Chi phí thu hút khách hàng",
        "Customer Lifetime Value": "Giá trị vòng đời khách hàng",
        "Quarterly Revenue Growth": "Tỷ lệ tăng trưởng doanh thu",
    }.get(chart.title, metric)
    question = question_for(question_metric, unit, cats, series, chart.row, chart.col, axis)
    return dict(title=heading, categories=cats, series=series, x_label=axis,
                literal_x_label=literal, literal_title=title, y_label=y,
                unit=unit or glossary["implicit_units"][metric], question=question, display_key=display_key)
