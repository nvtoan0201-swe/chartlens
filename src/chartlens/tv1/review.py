"""Private, offline comparison of original and Vietnamese charts for TV1."""

import argparse
from collections import Counter
import csv
from html import escape
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

EVIDENCE = {
    "exact": "Target cell equals source label",
    "rounded": "Matches decimal rounding to one place (ROUND_HALF_UP)",
    "rounding_review": "Matches float formatting to one place but differs from decimal half-up",
    "mismatch": "Check target cell, units and rounding with a second reviewer",
}


def axis_check(vi):
    """Flag obvious axis inconsistencies without changing the source or labels."""
    expected = [
        (r"\d{4}", "Năm"), (r"Tháng \d+", "Tháng"), (r"Quý \d+", "Quý"),
        (r"Học kỳ \d+", "Học kỳ"), (r"Miền .+", "Khu vực"),
        (r"Máy tính để bàn|Di động", "Loại thiết bị"),
        (r"Kho .+", "Kho"), (r"Hộ gia đình .+", "Hộ gia đình"),
        (r"Địa điểm .+", "Địa điểm"), (r"Dự án .+", "Dự án"),
        (r"Điện tử|May mặc|Đồ gia dụng|Nhà cửa và vườn", "Nhóm sản phẩm"),
    ]
    for pattern, caption in expected:
        if all(re.fullmatch(pattern, s) for s in vi["categories"]) and caption != vi["x_label"]:
            return f'{vi["x_label"]} → {caption}'
    return ""


def review(source, out):
    private = out / "private"
    rows = [json.loads(line) for line in (private / "review.jsonl").read_text(encoding="utf-8").splitlines()]
    cards, checks = [], []
    counts = Counter()
    for row in rows:
        vi = row["translation"]
        axis = axis_check(vi)
        evidence = EVIDENCE[row["label_check"]]
        original = source / row["source"] / "image.png"
        redraw = out / row["split"] / "images" / (row["id"] + ".png")
        def link(path):
            return quote(Path(os.path.relpath(path, private)).as_posix())
        status = row["decision"]
        checks.append({"id": row["id"], "label_check": row["label_check"],
                       "reason": evidence, "axis_review": axis,
                       "image_review": ", ".join(row["layout_flags"])})
        notes = [evidence]
        if axis:
            notes.append(f"Check axis caption against tick labels: {axis}")
        if row["layout_flags"]:
            notes.append("Check layout: " + ", ".join(row["layout_flags"]))
        tags = [row["split"], status]
        if axis:
            tags.append("axis")
        if row["label_check"] != "exact":
            tags.append("different")
        counts.update(tags)
        cards.append(f"""
<article data-tags="{' '.join(tags)}">
<header><b>{escape(row['id'])}</b> · {row['split']} · {row['chart_type']}
<span>{status} · {row['label_check']}</span></header>
<p>{escape(row['original_question'])}<br><strong>{escape(vi['question'])}</strong></p>
<section>
<a href="{link(original)}" target="_blank"><img loading="lazy" alt="Original" src="{link(original)}"></a>
<a href="{link(redraw)}" target="_blank"><img loading="lazy" alt="Vietnamese" src="{link(redraw)}"></a>
</section>
<p>{escape(row['cell'])} · {escape(row['series'])} / {escape(row['category'])}
 · Table <b>{row['table_value']}</b> · Label <b>{row['source_label']}</b>
 · {escape(row['unit'])}</p>
<small>{escape(" · ".join(notes))}</small></article>""")
    labels = {"all": "All", "dev": "Dev", "test": "Test", "review": "Pending labels",
              "different": "Rounding and differences", "axis": "Axis checks"}
    options = "".join(f'<option value="{tag}">{label} ({counts.get(tag, 0) if tag != "all" else len(rows)})</option>'
                      for tag, label in labels.items())
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ChartLens · TV1 review</title>
<style>
body{margin:0;background:#f1f5f8;color:#172f43;font:16px/1.5 system-ui}main{max-width:1440px;margin:auto}
nav{position:sticky;top:0;background:#16344b;color:white;padding:14px 3%;display:flex;gap:16px;
align-items:center;flex-wrap:wrap}select,input{padding:7px;border:0;border-radius:4px;font:inherit;max-width:85vw}
article{margin:20px;background:white;padding:20px;border:1px solid #d1dfe7;border-radius:7px}
header{font-size:14px;color:#146865}span{float:right;font-weight:bold}
section{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center}
img{max-width:100%;max-height:62vh}a{text-align:center}small{color:#6a4d29}
article[data-tags~="review"]{border-left:5px solid #cb7334}
@media(max-width:760px){section{grid-template-columns:1fr}span{float:none;display:block}}
</style><nav><b>ChartLens · TV1 only</b><select id="group">""" + options + """
</select><input id="query" type="search" placeholder="ID, keyword or chart type"><output></output></nav><main>""" + "".join(cards) + """
</main><script>
const group=document.querySelector('#group'), query=document.querySelector('#query');
function filter(){let count=0;
 for (const card of document.querySelectorAll('article')) {
 const ok=(group.value==='all'||card.dataset.tags.split(' ').includes(group.value)) &&
 card.textContent.toLowerCase().includes(query.value.toLowerCase().trim());
 card.hidden=!ok;if(ok)count++}
 document.querySelector('output').textContent=count+' charts';window.scrollTo(0,0)}
group.onchange=query.oninput=filter;filter()
</script></html>"""
    (private / "review.html").write_text(html, encoding="utf-8")
    with (private / "checks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    review(args.source, args.out)
