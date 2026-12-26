#!/usr/bin/env python3
"""Render precision-recall tables as an SVG and offline score explorer."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

GROUPS = {"replay": "Original trials", "fresh": "Fresh trials"}
GREEN, BLUE, ORANGE = "#007365", "#58689c", "#b54c12"


def read(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def coordinates(row, total):
    return 100 * row["correct"] / total, 100 * row["correct"] / row["accepted"]


def line(rows, project, left):
    # Thin only the plotted line. The slider and statistics use the original steps.
    points = []
    for row in rows:
        x, y = project(row["recall"] * 100, row["precision"] * 100)
        if x < left - 1 or y > 396:
            continue
        if not points or abs(x - points[-1][0]) + abs(y - points[-1][1]) > 0.8:
            points.append((x, y))
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def chart(groups, tables, *, wide=False):
    lo, hi, bottom = (0, 100, 0) if wide else (55, 90, 94)
    xticks = range(lo, hi + 1, 20 if wide else 5)
    yticks = range(bottom, 101, 20 if wide else 1)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 470" role="img">',
           '<title>Precision versus recall for exact identity on partial observations</title>',
           '<rect width="1000" height="470" fill="#fff" rx="12"/>',
           '<g font-family="system-ui, sans-serif" fill="#26374a" font-size="14">']
    for x, color, label in [(65, BLUE, "One-way ranking"), (294, GREEN, "Reciprocal ranking")]:
        svg.append(f'<path d="M{x},32h34" stroke="{color}" stroke-width="3"/>'
                   f'<text x="{x + 44}" y="37">{label}</text>')
    svg.append(f'<circle cx="567" cy="32" r="6" fill="{ORANGE}"/>'
               '<text x="580" y="37">Previous filter</text>'
               f'<circle cx="769" cy="32" r="5" fill="white" stroke="{GREEN}" stroke-width="3"/>'
               '<text x="782" y="37">Reciprocal cutoff</text>')

    for panel, (name, title) in enumerate(GROUPS.items()):
        old = groups[name]["previous"]
        total = old["present"]
        left = 64 + 495 * panel
        region = f"{name}-{int(wide)}"

        def project(r, p):
            return left + (r - lo) * 405 / (hi - lo), 116 + (100 - p) * 277 / (100 - bottom)

        svg.append(f'<text x="{left}" y="79" font-weight="650" font-size="20">{title}</text>'
                   f'<text x="{left + 405}" y="79" text-anchor="end">{total:,} shared cells</text>'
                   f'<clipPath id="{region}"><rect x="{left}" y="114" width="405" height="279"/></clipPath>')
        for p in yticks:
            x, y = project(lo, p)
            svg.append(f'<path d="M{x},{y}h405" stroke="#d9e1e7"/>'
                       f'<text x="{x - 9}" y="{y + 5}" text-anchor="end">{p}%</text>')
        for r in xticks:
            x, y = project(r, bottom)
            svg.append(f'<path d="M{x},{y}v-277" stroke="#ebeff3"/>'
                       f'<text x="{x}" y="418" text-anchor="middle">{r}%</text>')
        svg.append(f'<text x="{left}" y="103" font-weight="600">Precision</text>'
                   f'<text x="{left + 202}" y="450" text-anchor="middle" font-weight="600">Recall</text>'
                   f'<g clip-path="url(#{region})">')
        for key, color in (("one_way", BLUE), ("reciprocal", GREEN)):
            points = line(tables[name][key], project, left)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                       'stroke-width="2.7" stroke-linejoin="round"/>')
        x, y = project(*coordinates(old, total))
        svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{ORANGE}" stroke="white" stroke-width="2"/>')
        x, y = project(*coordinates(groups[name]["reciprocal"], total))
        svg.append(f'<circle id="mark-{region}" cx="{x}" cy="{y}" r="6" fill="white" '
                   f'stroke="{GREEN}" stroke-width="3"/></g>')
    return "\n".join([*svg, "</g></svg>"])


def slider_rows(rows):
    # One lookup per chosen cutoff. Include every candidate tied at the cutoff.
    n = 0
    result = {}
    for k in range(300, -201, -1):
        while n < len(rows) and rows[n]["score"] >= k / 10:
            n += 1
        result[k] = [int(rows[n - 1][key]) if n else 0
                     for key in ("accepted", "correct", "accepted_missing")]
    return result


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>REYA · Precision and recall</title>
<style>
body{font:16px/1.45 system-ui;color:#26374a;background:#f3f6f8;margin:auto;max-width:1050px;padding:3vw}
h1{margin:0;font-size:clamp(24px,4vw,36px);letter-spacing:-1px} p{max-width:84ch}
section,table{background:white;border-radius:12px;width:100%;margin:16px 0}
section{display:flex;align-items:center;gap:18px;flex-wrap:wrap;padding:14px;box-sizing:border-box}
input[type=range]{flex:1;min-width:150px}input{accent-color:#007365}
table{border-spacing:0;font-variant-numeric:tabular-nums}th,td{padding:10px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-size:14px}td{border-top:1px solid #edf0f4}
tr:nth-child(even),output{color:#007365;font-weight:650}div{overflow:auto}svg{min-width:680px;display:block}
</style>
<h1>REYA · Precision and recall</h1>
<p>Exact cell matches in two noisy views of the same FlyWire reconstruction. Each panel pools
three trials. The original trials informed the score. Fresh trials use new sampling and noise.</p>
<section><label for="cut">Reciprocal score ≥ <output id="value"></output></label>
<input id="cut" type="range" min="-20" max="30" step="0.1" value="18">
<button id="reset">Reset to 18</button><label><input type="checkbox" id="full">Full axes</label></section>
<div id="zoom">__ZOOM__</div><div id="wide" hidden>__WIDE__</div>
<div><table><thead><tr><th>Trials · selection</th><th>Precision</th><th>Recall</th><th>Correct</th>
<th>Errors</th><th>Of which absent</th></tr></thead><tbody id="stats"></tbody></table></div>
<p>The orange point uses both previous acceptance thresholds. The blue curve ranks one-way winners
by weight × overlap. The green curve ranks reciprocal pairs, with a ring at the chosen cutoff.
Switch to full axes when a point falls outside the zoom.</p>
<p>Recall includes every shared cell. A prediction for a missing cell counts as an error.
These trials share one animal. Scores are uncalibrated.</p>
<script>
const data=__DATA__, get=id=>document.getElementById(id), cut=get('cut'), full=get('full')
const percent=x=>(x*100).toFixed(2)+'%', number=x=>x.toLocaleString('en-US')
function show(){
 const k=Math.round(Number(cut.value)*10)
 get('value').textContent=(k/10).toFixed(1)
 get('zoom').hidden=full.checked
 get('wide').hidden=!full.checked
 let html=''
 for(const [i,[name,group]] of Object.entries(data).entries()){
   const total=group.total
   for(const [label,[a,t,m]] of [['previous',group.old],['reciprocal',group.steps[k]]]){
     const p=t/a,r=t/total
     const cells=[group.title+' · '+label,a?percent(p):'—',percent(r),number(t),number(a-t),number(m)]
     html+='<tr>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>'
     if(label==='previous')continue
     const mark=get('mark-'+name+'-'+Number(full.checked))
     mark.setAttribute('visibility',a?'visible':'hidden')
     mark.setAttribute('cx',64+495*i+405*(full.checked?r:(100*r-55)/35))
     mark.setAttribute('cy',116+277*(1-(p||0))*(full.checked?1:100/6))
   }
 }
 get('stats').innerHTML=html
}
cut.oninput=full.onchange=show
get('reset').onclick=()=>{cut.value=18;show()}
show()
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with precision_recall.json and tables/")
    root = parser.parse_args().directory
    groups = json.loads((root / "precision_recall.json").read_text())["groups"]
    tables = {g: {m: read(root / "tables" / f"{g}-{m}.csv") for m in ("one_way", "reciprocal")}
              for g in GROUPS}
    zoom, wide = (chart(groups, tables, wide=w) for w in (False, True))
    (root / "precision-recall.svg").write_text(zoom + "\n", encoding="utf-8")
    data = {}
    for group, title in GROUPS.items():
        old = groups[group]["previous"]
        data[group] = {"title": title, "total": old["present"],
                       "old": [old["accepted"], old["correct"], old["accepted_missing"]],
                       "steps": slider_rows(tables[group]["reciprocal"])}
    html = PAGE.replace("__DATA__", json.dumps(data)).replace("__WIDE__", wide).replace("__ZOOM__", zoom)
    (root / "curve.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
