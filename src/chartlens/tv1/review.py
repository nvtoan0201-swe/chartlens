"""Private, offline comparison of original and Vietnamese charts for TV1."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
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
        (r"Điện tử|May mặc|Quần áo|Đồ gia dụng|Nhà cửa và vườn", "Nhóm sản phẩm"),
        (r"Doanh số tháng \d+", "Tháng"), (r"Xuất sắc|Tốt|Trung bình", "Mức đánh giá"),
    ]
    for pattern, caption in expected:
        if all(re.fullmatch(pattern, s) for s in vi["categories"]) and caption != vi["x_label"]:
            return f'{vi["x_label"]} → {caption}'
    return ""


def changes(vi):
    for key, name in (("x_label", "Axis"), ("title", "Title")):
        literal = vi.get("literal_" + key, vi[key])
        if literal != vi[key]:
            yield f"{name}: {literal} → {vi[key]}"


def review(source, out):
    private = out / "private"
    rows = [json.loads(line) for line in (private / "review.jsonl").read_text(encoding="utf-8").splitlines()]
    cards, checks = [], []
    counts = Counter()
    for row in rows:
        vi = row["translation"]
        axis = axis_check(vi)
        edits = list(changes(vi))
        evidence = row["evidence"]
        original = source / row["source"] / "image.png"
        redraw = out / row["split"] / "images" / (row["id"] + ".png")
        def link(path):
            return quote(Path(os.path.relpath(path, private)).as_posix())
        status = row["decision"]
        checks.append({"id": row["id"], "label_check": row["label_check"],
                       "reason": evidence, "axis_review": axis, "caption_edits": " | ".join(edits),
                       "image_review": ", ".join(row["layout_flags"])})
        notes = [evidence, *edits]
        if axis:
            notes.append(f"Check axis caption against tick labels: {axis}")
        if row["layout_flags"]:
            notes.append("Check layout: " + ", ".join(row["layout_flags"]))
        tags = [row["split"], status]
        if edits:
            tags.append("edited")
        if axis:
            tags.append("axis")
        if row["label_check"] != "exact":
            tags.append("different")
        counts.update(tags)
        cards.append(f"""
<article data-id="{escape(row['id'])}" data-tags="{' '.join(tags)}">
<header><b>{escape(row['id'])}</b> · {row['split']} · {row['chart_type']}
<span>{status} · {row['label_check']}</span></header>
<p>{escape(row['original_question'])}<br><strong>{escape(vi['question'])}</strong></p>
<section>
<a href="{link(original)}" target="_blank"><img loading="lazy" alt="Original" src="{link(original)}"></a>
<a href="{link(redraw)}" target="_blank"><img loading="lazy" alt="Vietnamese" src="{link(redraw)}"></a>
</section>
<p>{escape(row['cell'])} · {escape(row['series'])} / {escape(row['category'])}
 · Table <b>{row['table_value']}</b> · Label <b>{row['source_label']}</b>
 · {escape(row['unit'])} · <a href="{link(original.with_name('table.json'))}" target="_blank">Table</a>
 · <a href="{link(original.with_name('QA.json'))}" target="_blank">Source QA</a></p>
<small>{escape(" · ".join(notes))}</small>
<div class="actions"></div></article>""")
    labels = {"all": "All", "dev": "Dev", "test": "Test", "review": "Pending labels",
              "different": "Rounding and differences", "axis": "Axis checks", "edited": "Caption changes"}
    options = "".join(f'<option value="{tag}">{label} ({counts.get(tag, 0) if tag != "all" else len(rows)})</option>'
                      for tag, label in labels.items())
    revision = sha256((private / "review.jsonl").read_bytes()).hexdigest()
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ChartLens · TV1 review</title>
<style>
body{margin:0;background:#f1f5f8;color:#172f43;font:16px/1.5 system-ui}main{max-width:1440px;margin:auto}
nav,footer{position:sticky;z-index:1;background:#16344b;color:white;padding:10px 3%;display:flex;gap:12px;
align-items:center;flex-wrap:wrap}select,input{padding:7px;border:0;border-radius:4px;font:inherit;max-width:85vw}
nav{top:0}footer{bottom:0}button,footer label{border:0;border-radius:5px;background:#ceeee6;
color:#133c3f;cursor:pointer;padding:8px 12px;font:inherit}#progress{margin-left:auto}
.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}.actions>*{border:1px solid #a9c1ca}
.actions .notes{flex-grow:1}article.done{border-color:#21815a;background:#f8fffc}
article{margin:20px;background:white;padding:20px;border:1px solid #d1dfe7;border-radius:7px}
header{font-size:14px;color:#146865}span{float:right;font-weight:bold}
section{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center}
img{max-width:100%;max-height:62vh}a{text-align:center}small{color:#6a4d29}
article[data-tags~="review"]{border-left:5px solid #cb7334}
@media(max-width:760px){section{grid-template-columns:1fr}span{float:none;display:block}}
</style><nav><b>ChartLens · TV1 only</b><select id="group">""" + options + """
</select><input id="query" type="search" placeholder="ID, keyword or chart type">
<label><input id="pending" type="checkbox"> Unreviewed only</label><output></output></nav><main>""" + "".join(cards) + """
</main><footer><input id="reviewer" placeholder="TV1 reviewer">
<button id="save">Save decisions</button><label>Resume from file<input id="resume" type="file" accept=".json" hidden></label>
<span id="progress"></span></footer><script>
const revision='""" + revision + """';
const $=selector=>document.querySelector(selector);
const group=$('#group'), query=$('#query'), pending=$('#pending'), reviewer=$('#reviewer');
const cards=Array.from(document.querySelectorAll('article'));
const active=cards.filter(c=>!c.dataset.tags.split(' ').includes('holdout'));
let dirty=false;
for(const card of active){
 card.querySelector('.actions').innerHTML=`<select aria-label="Decision">
 <option value="">Unreviewed</option><option value="keep">Keep source</option>
 <option value="corrected">Correct</option><option value="exclude">Exclude</option></select>
 <input class="notes" aria-label="Review notes" placeholder="Evidence for ties, corrections or exclusions">
 <input class="value" aria-label="Corrected label" placeholder="Corrected value" hidden>
 <input class="second" aria-label="Second reviewer" placeholder="Second reviewer" hidden>`;
}
function update(){
 let done=0;
 for(const c of active){
  const decision=c.querySelector('select').value;
  const corrected=decision==='corrected';
  c.querySelector('.value').hidden=c.querySelector('.second').hidden=!corrected;
  const needsNotes=decision!=='keep'||c.dataset.tags.split(' ').includes('review');
  const valid=!!decision && (!needsNotes||!!c.querySelector('.notes').value.trim())
    && (!corrected||(!!c.querySelector('.value').value.trim()&&!!c.querySelector('.second').value.trim()));
  c.classList.toggle('done',valid); if(valid)done++;
 }
 $('#progress').textContent=done+' / '+active.length+' decisions'+(dirty?' · unsaved':'');
}
function filter(){let count=0;
 for (const card of cards) {
 const ok=(group.value==='all'||card.dataset.tags.split(' ').includes(group.value)) &&
 (!pending.checked||(!card.classList.contains('done')&&card.querySelector('select'))) &&
 card.textContent.toLowerCase().includes(query.value.toLowerCase().trim());
 card.hidden=!ok;if(ok)count++}
 document.querySelector('output').textContent=count+' charts';window.scrollTo(0,0)}
group.onchange=query.oninput=pending.onchange=filter;
$('main').oninput=reviewer.oninput=()=>{dirty=true;update()};
$('#save').onclick=()=>{
 const decisions=active.map(c=>({id:c.dataset.id,decision:c.querySelector('select').value,
  review_notes:c.querySelector('.notes').value.trim(),scoring_label:c.querySelector('.value').value.trim(),
  second_reviewer:c.querySelector('.second').value.trim()}));
 const data=JSON.stringify({revision,reviewer:reviewer.value.trim(),decisions},null,2);
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([data],{type:'application/json'}));
 a.download='tv1-decisions.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
 dirty=false;update();
};
$('#resume').onchange=async e=>{
 const file=e.target.files[0]; e.target.value='';
 if(!file||(dirty&&!confirm('Replace unsaved changes?')))return;
 try{
  const data=JSON.parse(await file.text());
  if(data.revision!==revision||data.decisions.length!==active.length||
    !active.every((c,i)=>data.decisions[i].id===c.dataset.id))throw Error();
  reviewer.value=data.reviewer;
  active.forEach((c,i)=>{
   const d=data.decisions[i]; c.querySelector('select').value=d.decision;
   c.querySelector('.notes').value=d.review_notes;
   c.querySelector('.value').value=d.scoring_label;c.querySelector('.second').value=d.second_reviewer;
  });
  dirty=false;update();filter();
 }catch{alert('Choose a decision file saved from this exact review page.')}
};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
update();filter()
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
