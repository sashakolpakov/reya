#!/usr/bin/env python3
"""Render precision-recall tables as an SVG and offline score explorer."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from string import Template

GROUPS = {"replay": "Original trials", "fresh": "Fresh trials"}
SITE_GROUPS = {"morphology_development": "Development types", "morphology_reserved": "Reserved types"}
METHODS = ("one_way", "reciprocal")
SITE_METHODS = ("adaptive_support", "sharing_support")
GREEN, BLUE, ORANGE = "#007365", "#58689c", "#b54c12"


def read(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def coordinates(row, total):
    if not row["accepted"]:
        return 0, 0
    return 100 * row["correct"] / total, 100 * row["correct"] / row["accepted"]


def line(rows, project, left):
    # Thin only the plotted line. The slider and statistics use the original steps.
    points = []
    for row in rows:
        x, y = project(row["recall"] * 100, row["precision"] * 100)
        if left is not None and (x < left - 1 or y > 396):
            continue
        if not points or abs(x - points[-1][0]) + abs(y - points[-1][1]) > 0.8:
            points.append((x, y))
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def chart(groups, tables, *, wide=False, cutoff=None):
    sites = cutoff is not None
    methods = SITE_METHODS if sites else METHODS
    names = SITE_GROUPS if sites else GROUPS
    zoom = (0, 60, 50) if sites else (55, 90, 94)
    lo, hi, bottom = (0, 100, 0) if wide else zoom
    xticks = range(lo, hi + 1, 20 if wide else 5)
    yticks = range(bottom, 101, 20 if wide else (5 if sites else 1))
    subject = "morphology agreement" if sites else "exact identity on partial observations"
    labels = (("Mean", "Sharing", "Mean cutoff", "Sharing cutoff") if sites else
              ("One-way ranking", "Reciprocal ranking", "Previous filter", "Reciprocal cutoff"))
    height = 540 if sites else 470
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img">',
           f'<title>Precision versus recall for {subject}</title>',
           f'<rect width="1000" height="{height}" fill="#fff" rx="12"/>',
           '<g font-family="system-ui, sans-serif" fill="#26374a" font-size="14">']
    for x, color, label in [(65, BLUE, labels[0]), (294, GREEN, labels[1])]:
        svg.append(f'<path d="M{x},32h34" stroke="{color}" stroke-width="3"/>'
                   f'<text x="{x + 44}" y="37">{label}</text>')
    svg.append(f'<circle cx="567" cy="32" r="6" fill="{ORANGE}"/>'
               f'<text x="580" y="37">{labels[2]}</text>'
               f'<circle cx="769" cy="32" r="5" fill="white" stroke="{GREEN}" stroke-width="3"/>'
               f'<text x="782" y="37">{labels[3]}</text>')

    for panel, (name, title) in enumerate(names.items()):
        old = groups[name][methods[0] if sites else "previous"]
        total = groups[name]["eligible"] if sites else old["present"]
        unit = "proxies" if sites else "shared cells"
        left = 64 + 495 * panel
        region = f"{name}-{int(wide)}"

        def project(r, p):
            return left + (r - lo) * 405 / (hi - lo), 116 + (100 - p) * 277 / (100 - bottom)

        svg.append(f'<text x="{left}" y="79" font-weight="650" font-size="20">{title}</text>'
                   f'<text x="{left + 405}" y="79" text-anchor="end">{total:,} {unit}</text>'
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
        for key, color in zip(methods, (BLUE, GREEN)):
            points = line(tables[name][key], project, None if sites else left)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                       'stroke-width="2.7" stroke-linejoin="round"/>')
        if old["accepted"] or sites:
            x, y = project(*coordinates(old, total))
            marker = f' id="old-{region}"' if sites else ""
            if not old["accepted"]:
                marker += ' visibility="hidden"'
            radius = 5 if sites else 7
            svg.append(f'<circle{marker} cx="{x}" cy="{y}" r="{radius}" fill="{ORANGE}" '
                       'stroke="white" stroke-width="2"/>')
        new = groups[name][methods[1]]
        x, y = project(*coordinates(new, total))
        hidden = '' if new["accepted"] else ' visibility="hidden"'
        # The two cutoffs can coincide. Leave the inner dot visible.
        fill = "none" if sites else "white"
        svg.append(f'<circle id="mark-{region}"{hidden} cx="{x}" cy="{y}" r="6" fill="{fill}" '
                   f'stroke="{GREEN}" stroke-width="3"/></g>')
        if sites:
            for method, label, color, offset in zip(methods, labels[:2], (BLUE, GREEN), (0, 175)):
                row = groups[name][method]
                svg.append(f'<text x="{left + offset}" y="483" fill="{color}" font-weight="600">'
                           f'{label} · {row["correct"]:,} / {row["accepted"]:,}</text>')
    if sites:
        svg.append('<text x="500" y="519" text-anchor="middle">Morphology agreements / accepted pairs at '
                   f'score ≥ {cutoff:g} · Disjoint cell types from the same two brains</text>')
    return "\n".join([*svg, "</g></svg>"])


def slider_rows(rows, *, sites=False, keys=None):
    # One lookup per chosen cutoff. Include every candidate tied at the cutoff.
    n = 0
    result = {}
    scale = 1000 if sites else 10
    if keys is None:
        keys = ("accepted", "correct") if sites else ("accepted", "correct", "accepted_missing")
    for k in (range(1000, -1, -1) if sites else range(300, -201, -1)):
        while n < len(rows) and rows[n]["score"] >= k / scale:
            n += 1
        result[k] = [int(rows[n - 1][key]) if n else 0 for key in keys]
    return result


def sharing_rows(root, group, method, rows):
    """Align the two threshold tables even where only shared candidates enter."""
    extra = read(root / "tables" / f"{group}-{method}-exclusive.csv")
    exclusive = slider_rows(extra, sites=True, keys=("accepted", "correct", "wide_only"))
    return {k: counts + exclusive[k] for k, counts in slider_rows(rows, sites=True).items()}


PAGE = Template("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>REYA · $title</title>
<style>
body{font:16px/1.45 system-ui;color:#26374a;background:#f3f6f8;margin:auto;max-width:1050px;padding:3vw}
h1{margin:0;font-size:clamp(24px,4vw,36px);letter-spacing:-1px} p{max-width:84ch}
section,table{background:white;border-radius:12px;width:100%;margin:16px 0}
section{display:flex;align-items:center;gap:18px;flex-wrap:wrap;padding:14px;box-sizing:border-box}
input[type=range]{flex:1;min-width:150px}input{accent-color:#007365}
table{border-spacing:0;font-variant-numeric:tabular-nums}th,td{padding:10px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}th{font-size:14px}td{border-top:1px solid #edf0f4}
tr.current,output{color:#007365;font-weight:650}div{overflow:auto}svg{min-width:680px;display:block}
</style>
<h1>REYA · $title</h1>
<p>$intro</p>
<section><label for="cut">$slider score ≥ <output id="value"></output></label>
<input id="cut" type="range" min="$minimum" max="$maximum" step="$step" value="$cutoff">
<button id="reset">Reset to $cutoff</button><label><input type="checkbox" id="full">Full axes</label></section>
<div id="zoom">$zoom</div><div id="wide" hidden>$wide</div>
<div><table><thead><tr><th>$group · selection</th><th>Precision</th><th>Recall</th><th>$hits</th>
<th>$errors</th><th>$extra</th>$columns</tr></thead><tbody id="stats"></tbody></table></div>
<p>$notes</p>
<script>
const data=$data, get=id=>document.getElementById(id), cut=get('cut'), full=get('full')
const percent=x=>(x*100).toFixed(2)+'%', number=x=>x.toLocaleString('en-US')
function show(){
 const k=Math.round(Number(cut.value)*$scale)
 get('value').textContent=(k/$scale).toFixed($digits)
 get('zoom').hidden=full.checked
 get('wide').hidden=!full.checked
 let html=''
 for(const [i,[name,group]] of Object.entries(data).entries()){
   const total=group.total
   const rows=[['$previous',group.mean?group.mean[k]:group.old],['$current',group.steps[k]]]
   if(group.mean)rows.splice(1,0,['scores only',group.rescored[k]])
   for(const [label,[a,t,m,correct,subset]] of rows){
     const p=t/a,r=t/total
     const cells=[group.title+' · '+label,a?percent(p):'—',percent(r),number(t),number(a-t),number($field)]
     if(group.mean)cells.push(number(correct)+' / '+number(m),number(subset)+' / '+number(group.wideOnly))
     html+=(label==='$current'?'<tr class="current">':'<tr>')+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>'
     const previous=group.mean && label==='$previous'
     if(label!=='$current' && !previous)continue
     const mark=get((previous?'old-':'mark-')+name+'-'+Number(full.checked))
     if(!mark)continue
     mark.setAttribute('visibility',a?'visible':'hidden')
     mark.setAttribute('cx',64+495*i+405*(full.checked?r:$xzoom))
     mark.setAttribute('cy',116+277*(1-(p||0))*(full.checked?1:$yzoom))
   }
 }
 get('stats').innerHTML=html
}
cut.oninput=full.onchange=show
get('reset').onclick=()=>{cut.value=$cutoff;show()}
show()
</script></html>""")


def page_options(report, *, sites):
    if sites:
        sample = report["groups"]["morphology_all"]
        cutoff = report["cutoff"]
        return dict(
            title="Sharing candidates between searches",
            intro=f"Of {sample['missing']} original misses, {sample['wide_only']} were found only by the "
                  f"wide search. Mean assignment matched {sample['adaptive_support']['assigned_wide_only']} "
                  f"of those pairs. Sharing matched {sample['sharing_support']['assigned_wide_only']}. "
                  "Development and reserved groups contain disjoint cell types from the same two brains. "
                  "A hit agrees with a reciprocal NBLAST morphology proxy. "
                  "This comparison cannot confirm individual neuron identity across flies.",
            slider="Site", minimum=0, maximum=1, step="0.001", cutoff=f"{cutoff:g}",
            scale=1000, digits=3, group="Proxy set", hits="Agreements", errors="Disagreements",
            extra="Accepted", field="a", previous="mean", current="sharing",
            columns="<th>Wide-only</th><th>Recovered</th>", xzoom="100*r/60", yzoom="100/50",
            notes="The slider changes all three rankings. The fixed counts below the plots use the "
                  f"original {cutoff:g} threshold. The scores-only comparison keeps the mean assignment. "
                  "All three rankings include partner agreement.</p>\n"
                  "<p>Wide-only shows agreements / accepted predictions absent from the short search "
                  "on labeled sources. Recovered shows agreements / eligible pairs "
                  "among original misses found only by the wide search. Recall includes unassigned "
                  "sources. Proxy groups overlap and both splits have informed development.",
        )
    return dict(
        title="Precision and recall",
        intro="Exact cell matches in two noisy views of the same FlyWire reconstruction. Each panel pools\n"
              "three trials. The original trials informed the score. Fresh trials use new sampling and noise.",
        slider="Reciprocal", minimum=-20, maximum=30, step="0.1", cutoff=18,
        scale=10, digits=1, group="Trials", hits="Correct", errors="Errors",
        extra="Of which absent", field="m", previous="previous", current="reciprocal",
        columns="", xzoom="(100*r-55)/35", yzoom="100/6",
        notes="The orange point uses both previous acceptance thresholds. The blue curve ranks one-way winners\n"
              "by weight × overlap. The green curve ranks reciprocal pairs, with a ring at the chosen cutoff.\n"
              "Switch to full axes when a point falls outside the zoom.</p>\n"
              "<p>Recall includes every shared cell. A prediction for a missing cell counts as an error.\n"
              "These trials share one animal. Scores are uncalibrated.",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with the benchmark JSON and tables/")
    parser.add_argument("--site-sharing", action="store_true",
                        help="Track wide-only candidates and compare rankings from site_sharing.json")
    args = parser.parse_args(argv)
    root = args.directory
    sites = args.site_sharing
    if sites:
        source, svg_path, html_path = "site_sharing.json", "site-sharing.svg", "site-sharing.html"
    else:
        source, svg_path, html_path = "precision_recall.json", "precision-recall.svg", "curve.html"
    report = json.loads((root / source).read_text())
    groups = report["groups"]
    if sites:
        extra = {"morphology_all": "All morphology", "lineage": "Hemilineage",
                 "lineage_other_sources": "Hemilineage, other sources"}
        names = {**SITE_GROUPS, **{key: title for key, title in extra.items() if key in groups}}
        methods = (*SITE_METHODS, "scores_support")
    else:
        names, methods = GROUPS, METHODS
    tables = {g: {m: read(root / "tables" / f"{g}-{m}.csv") for m in methods} for g in names}
    cutoff = report["cutoff"] if sites else None
    zoom, wide = (chart(groups, tables, wide=w, cutoff=cutoff) for w in (False, True))
    (root / svg_path).write_text(zoom + "\n", encoding="utf-8")
    data = {}
    for group, title in names.items():
        if sites:
            data[group] = {"title": title, "total": groups[group]["eligible"],
                           "wideOnly": groups[group]["wide_only"]}
            for method, key in zip(methods, ("mean", "steps", "rescored")):
                data[group][key] = sharing_rows(root, group, method, tables[group][method])
        else:
            old = groups[group]["previous"]
            data[group] = {"title": title, "total": old["present"],
                           "old": [old["accepted"], old["correct"], old.get("accepted_missing", 0)],
                           "steps": slider_rows(tables[group]["reciprocal"])}
    options = page_options(report, sites=sites)
    html = PAGE.substitute(data=json.dumps(data), wide=wide, zoom=zoom, **options)
    (root / html_path).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
