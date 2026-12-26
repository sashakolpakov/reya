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
SITE_METHODS = ("previous", "sites")
ASSIGNMENT_METHODS = ("sites", "assignment")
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


def curve_methods(cutoffs, *, assignment=False):
    if cutoffs is None:
        return METHODS
    if "sharing_support" in cutoffs:
        return "adaptive_support", "sharing_support"
    if "adaptive_support" in cutoffs:
        return "consensus", "adaptive_support"
    if "consensus" in cutoffs:
        return "wide", "consensus"
    if "softened" in cutoffs:
        return "graph", "softened"
    return ASSIGNMENT_METHODS if assignment else SITE_METHODS


def chart(groups, tables, *, wide=False, cutoffs=None, expansion=False, assignment=False):
    sites = cutoffs is not None
    methods = curve_methods(cutoffs, assignment=assignment)
    names = SITE_GROUPS if sites else GROUPS
    zoom = (0, 60, 50) if sites else (55, 90, 94)
    lo, hi, bottom = (0, 100, 0) if wide else zoom
    xticks = range(lo, hi + 1, 20 if wide else 5)
    yticks = range(bottom, 101, 20 if wide else (5 if sites else 1))
    subject = "morphology agreement" if sites else "exact identity on partial observations"
    if sites and "sharing_support" in cutoffs:
        labels = ("Mean", "Sharing", "Mean cutoff", "Sharing cutoff")
        fixed = labels[:2]
    elif sites and "adaptive_support" in cutoffs:
        labels = ("Consensus", "Scaled + partners", "Consensus cutoff", "Scaled + partners cutoff")
        fixed = ("Consensus", "Scaled + partners")
    elif sites and "consensus" in cutoffs:
        labels = ("Wide search", "Consensus", "Wide cutoff", "Consensus cutoff")
        fixed = ("Wide", "Consensus")
    elif sites and "softened" in cutoffs:
        labels = ("Graph ranking", "Softened occupancy", "Graph cutoff", "Softened cutoff")
        fixed = ("Graph", "Softened")
    elif assignment:
        labels = ("Mass", "Occupancy", "Mass cutoff", "Occupancy cutoff")
        fixed = ("Mass", "Occupancy")
    elif expansion:
        labels = ("Original sites", "Expanded sites", "Original cutoff", "Expanded cutoff")
        fixed = ("Original", "Expanded")
    elif sites:
        labels = ("Graph ranking", "Site ranking", "Graph cutoff", "Site cutoff")
        fixed = ("Graph", "Sites")
    else:
        labels = ("One-way ranking", "Reciprocal ranking", "Previous filter", "Reciprocal cutoff")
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
        sharing = sites and "sharing_support" in cutoffs
        if old["accepted"] or sharing:
            x, y = project(*coordinates(old, total))
            marker = f' id="old-{region}"' if sharing else ""
            if not old["accepted"]:
                marker += ' visibility="hidden"'
            radius = 5 if sharing else 7
            svg.append(f'<circle{marker} cx="{x}" cy="{y}" r="{radius}" fill="{ORANGE}" '
                       'stroke="white" stroke-width="2"/>')
        new = groups[name][methods[1]]
        x, y = project(*coordinates(new, total))
        hidden = '' if new["accepted"] else ' visibility="hidden"'
        # The two cutoffs can coincide. Leave the inner dot visible.
        fill = "none" if sharing else "white"
        svg.append(f'<circle id="mark-{region}"{hidden} cx="{x}" cy="{y}" r="6" fill="{fill}" '
                   f'stroke="{GREEN}" stroke-width="3"/></g>')
        if sites:
            for method, label, color, offset in zip(methods, fixed, (BLUE, GREEN), (0, 205)):
                row = groups[name][method]
                if "adaptive_support" in cutoffs:
                    # The same threshold applies to both curves. Keep enough
                    # space for the full name of the rescaled ranking.
                    label_text = f'{label} · {row["correct"]:,} / {row["accepted"]:,}'
                    offset = 175 if offset else 0
                else:
                    label_text = f'{label} ≥ {cutoffs[method]:g} · {row["correct"]:,} / {row["accepted"]:,}'
                svg.append(f'<text x="{left + offset}" y="483" fill="{color}" font-weight="600">'
                           f'{label_text}</text>')
    if sites:
        threshold = (f"score ≥ {cutoffs[methods[0]]:g}" if "adaptive_support" in cutoffs
                     else "fixed cutoffs")
        svg.append('<text x="500" y="519" text-anchor="middle">Morphology agreements / accepted pairs at '
                   f'{threshold} · Disjoint cell types from the same two brains</text>')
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
   if(group.adaptive)rows.splice(1,0,['consensus + partners',group.consensus_support[k]],
      ['two-way density fit',group.density[k]],['scaled',group.adaptive[k]])
   if(group.short)rows.unshift(['short',group.short[k]])
   if(group.peak)rows.push(['peak',group.peak[k]])
   if(group.occupancy)rows.splice(1,0,['occupancy',group.occupancy[k]])
   if(group.protected)rows.push(['protected',group.protected[k]])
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


def page_options(cutoffs, *, expansion=False, assignment=False):
    if cutoffs is not None:
        if "sharing_support" in cutoffs:
            previous, current = "mean", "sharing"
            slider = "Site"
            title = "Sharing candidates between searches"
        elif "adaptive_support" in cutoffs:
            previous, current = "consensus", "scaled + partners"
            slider = "Site"
            title = "Position uncertainty and partner agreement"
        elif "consensus" in cutoffs:
            previous, current = "wide", "consensus"
            slider = "Consensus"
            title = "Combining short and wide searches"
        elif "softened" in cutoffs:
            previous, current = "graph", "softened"
            slider = "Occupancy"
            title = "Assignment after adding synapse coordinates"
        elif assignment:
            previous, current = "mass", "occupancy"
            slider = "Occupancy"
            title = "One-to-one assignment and morphology agreement"
        elif expansion:
            previous, current = "original", "expanded"
            slider = "Expanded site"
            title = "Candidate expansion and morphology agreement"
        else:
            previous, current = "graph", "sites"
            slider = "Site"
            title = "Agreement with morphology proxies"
        _, slider_method = curve_methods(cutoffs, assignment=assignment)
        return dict(
            title=title,
            intro="Development and reserved groups contain disjoint cell types from the same two brains. "
                  "A hit agrees with a reciprocal NBLAST morphology proxy. "
                  "This comparison cannot confirm individual neuron identity across flies.",
            slider=slider, minimum=0, maximum=1, step="0.001", cutoff=f"{cutoffs[slider_method]:g}",
            scale=1000, digits=3, group="Types", hits="Agreements", errors="Disagreements",
            extra="Accepted", field="a", previous=previous, current=current,
            xzoom="100*r/60", yzoom="100/50",
            notes=f"The orange point marks the fixed {previous} cutoff. The green ring and the table follow "
                  f"the {slider.lower()} slider. Counts below the plots stay at the two fixed cutoffs. "
                  "Select full axes to see the entire curves.</p>\n"
                  "<p>Precision measures agreement among accepted pairs. Recall includes all eligible "
                  "proxies, including those with no proposed match. Scores are uncalibrated.",
        )
    return dict(
        title="Precision and recall",
        intro="Exact cell matches in two noisy views of the same FlyWire reconstruction. Each panel pools\n"
              "three trials. The original trials informed the score. Fresh trials use new sampling and noise.",
        slider="Reciprocal", minimum=-20, maximum=30, step="0.1", cutoff=18,
        scale=10, digits=1, group="Trials", hits="Correct", errors="Errors",
        extra="Of which absent", field="m", previous="previous", current="reciprocal",
        xzoom="(100*r-55)/35", yzoom="100/6",
        notes="The orange point uses both previous acceptance thresholds. The blue curve ranks one-way winners\n"
              "by weight × overlap. The green curve ranks reciprocal pairs, with a ring at the chosen cutoff.\n"
              "Switch to full axes when a point falls outside the zoom.</p>\n"
              "<p>Recall includes every shared cell. A prediction for a missing cell counts as an error.\n"
              "These trials share one animal. Scores are uncalibrated.",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with the benchmark JSON and tables/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sites", action="store_true", help="Plot site_transfer.json morphology results")
    mode.add_argument("--expansion", action="store_true", help="Compare original and expanded sites from expansion.json")
    mode.add_argument("--assignment", action="store_true",
                      help="Compare assignments on fixed candidates from assignment.json")
    mode.add_argument("--site-prior", action="store_true",
                      help="Compare graph and site scores on eight-candidate maps from site_prior.json")
    mode.add_argument("--site-consensus", action="store_true",
                      help="Compare the wide search and consensus from site_consensus.json")
    mode.add_argument("--site-density", action="store_true",
                      help="Compare spatial penalties and partner scores from site_density.json")
    mode.add_argument("--site-sharing", action="store_true",
                      help="Track wide-only candidates and compare rankings from site_sharing.json")
    args = parser.parse_args(argv)
    root = args.directory
    sites = any((args.sites, args.expansion, args.assignment, args.site_prior,
                 args.site_consensus, args.site_density, args.site_sharing))
    if args.site_sharing:
        source, svg_path, html_path = "site_sharing.json", "site-sharing.svg", "site-sharing.html"
    elif args.site_density:
        source, svg_path, html_path = "site_density.json", "site-density.svg", "site-density.html"
    elif args.site_consensus:
        source, svg_path, html_path = "site_consensus.json", "site-consensus.svg", "site-consensus.html"
    elif args.site_prior:
        source, svg_path, html_path = "site_prior.json", "site-prior.svg", "site-prior.html"
    elif args.assignment:
        source, svg_path, html_path = "assignment.json", "assignment.svg", "assignment.html"
    elif args.expansion:
        source, svg_path, html_path = "expansion.json", "expansion.svg", "expansion.html"
    elif sites:
        source, svg_path, html_path = "site_transfer.json", "site-transfer.svg", "sites.html"
    else:
        source, svg_path, html_path = "precision_recall.json", "precision-recall.svg", "curve.html"
    report = json.loads((root / source).read_text())
    groups = report["groups"]
    if args.site_sharing:
        cutoffs = dict.fromkeys(("adaptive_support", "sharing_support"), report["cutoff"])
    elif args.site_density:
        cutoffs = dict.fromkeys(("consensus", "adaptive_support"), report["cutoff"])
    elif args.site_consensus:
        cutoffs = dict.fromkeys(("short", "wide", "consensus"), report["cutoff"])
    else:
        cutoffs = report["cutoffs"] if sites else None
    names = SITE_GROUPS if sites else GROUPS
    methods = curve_methods(cutoffs, assignment=args.assignment)
    if args.assignment or args.site_prior or args.site_consensus or args.site_density or args.site_sharing:
        extra = {"morphology_all": "All morphology", "lineage": "Hemilineage",
                 "lineage_other_sources": "Hemilineage, other sources"}
        names = {**names, **{key: title for key, title in extra.items() if key in groups}}
    tables = {g: {m: read(root / "tables" / f"{g}-{m}.csv") for m in methods} for g in names}
    mode_options = dict(expansion=args.expansion, assignment=args.assignment)
    zoom, wide = (chart(groups, tables, wide=w, cutoffs=cutoffs, **mode_options) for w in (False, True))
    (root / svg_path).write_text(zoom + "\n", encoding="utf-8")
    data = {}
    for group, title in names.items():
        old = groups[group][methods[0] if sites else "previous"]
        data[group] = {"title": title, "total": groups[group]["eligible"] if sites else old["present"],
                       "old": [old["accepted"], old["correct"], old.get("accepted_missing", 0)],
                       "steps": slider_rows(tables[group][methods[1]], sites=sites)}
        if args.assignment and "protected" in cutoffs:
            rows = read(root / "tables" / f"{group}-protected.csv")
            data[group]["protected"] = slider_rows(rows, sites=True)
        if args.site_prior:
            rows = read(root / "tables" / f"{group}-occupancy.csv")
            data[group]["occupancy"] = slider_rows(rows, sites=True)
        if args.site_consensus:
            for method in ("short", "peak"):
                rows = read(root / "tables" / f"{group}-{method}.csv")
                data[group][method] = slider_rows(rows, sites=True)
        if args.site_density:
            for method in ("consensus_support", "density", "adaptive"):
                rows = read(root / "tables" / f"{group}-{method}.csv")
                data[group][method] = slider_rows(rows, sites=True)
        if args.site_sharing:
            data[group]["wideOnly"] = groups[group]["wide_only"]
            for method, key in zip((*methods, "scores_support"), ("mean", "steps", "rescored")):
                rows = tables[group].get(method) or read(root / "tables" / f"{group}-{method}.csv")
                data[group][key] = sharing_rows(root, group, method, rows)
    options = page_options(cutoffs, **mode_options)
    options["columns"] = ""
    if args.site_sharing:
        sample = groups["morphology_all"]
        options["group"] = "Proxy set"
        options["columns"] = "<th>Wide-only</th><th>Recovered</th>"
        options["intro"] = (
            f"Of {sample['missing']} original misses, {sample['wide_only']} were found only by the "
            f"wide search. Mean assignment matched {sample['adaptive_support']['assigned_wide_only']} "
            f"of those pairs. Sharing matched {sample['sharing_support']['assigned_wide_only']}. "
            + options["intro"]
        )
        options["notes"] = (
            "The slider changes all three rankings. The fixed counts below the plots use the "
            f"original {report['cutoff']:g} threshold. The scores-only comparison keeps the mean assignment. "
            "All three rankings include partner agreement.</p>\n"
            "<p>Wide-only shows agreements / accepted predictions absent from the short search "
            "on labeled sources. Recovered shows agreements / eligible pairs "
            "among original misses found only by the wide search. Recall includes unassigned "
            "sources. Proxy groups overlap and both splits have informed development."
        )
    if args.site_density:
        sample = groups["morphology_all"]
        options["group"] = "Proxy set"
        options["intro"] = (
            f"Among {sample['missing']} pairs missing from the original search, consensus "
            f"assigned {sample['consensus']['assigned_missing']} and local scaling assigned "
            f"{sample['adaptive']['assigned_missing']}. Partner scores reorder those same "
            "assignments. " + options["intro"]
        )
        options["notes"] += (
            "</p>\n<p>The table keeps consensus fixed. The two-way density fit averages squared position "
            "errors in both directions. Scaling reduces the penalty where nearby matches disagree. "
            "Partner scores use outgoing connections. Both splits have informed development."
        )
    if args.site_consensus:
        sample = groups["morphology_all"]
        options["group"] = "Proxy set"
        options["intro"] = (
            f"Of {sample['missing']} pairs missing from the original search, extra site coordinates "
            f"retrieved {sample['recovered']}. The short and wide searches assigned "
            f"{sample['short']['assigned_recovered']} and {sample['wide']['assigned_recovered']} "
            f"of those pairs. Averaging balanced weights before selection assigned "
            f"{sample['consensus']['assigned_recovered']}. " + options["intro"]
        )
        options["notes"] += (
            "</p>\n<p>The table also applies the slider to short and peak scores. Wide stays fixed. "
            "Consensus halves the weight of an edge seen by just one search. Peak uses the "
            "stronger of the two weights for each winner and keeps the same rivals. The "
            "proxy groups overlap. Both splits have been examined during development."
        )
    if args.site_prior:
        sample = groups["morphology_all"]
        options["group"] = "Proxy set"
        options["intro"] = (
            f"All methods use the same {report['population_edges']:,} reciprocal candidates. "
            f"Of {sample['recovered']} newly available proxies, graph scoring assigned "
            f"{sample['graph']['assigned_recovered']}, occupancy assigned "
            f"{sample['occupancy']['assigned_recovered']} and softened occupancy assigned "
            f"{sample['softened']['assigned_recovered']}. The fixed cutoffs retained "
            f"{sample['graph']['accepted_recovered']}, {sample['occupancy']['accepted_recovered']} "
            f"and {sample['softened']['accepted_recovered']}, respectively. " + options["intro"]
        )
        options["notes"] += (
            "</p>\n<p>The table applies the slider to both occupancy rankings. The green curve "
            "uses square roots of the original weights, normalized separately in each row. "
            "The graph comparison stays fixed. The proxy groups overlap."
        )
    if args.assignment and "morphology_all" in groups:
        sample = groups["morphology_all"]
        old, new = sample["sites"], sample["assignment"]
        options["intro"] = (
            f"Among {sample['added']:,} recovered candidates, mass and occupancy assigned "
            f"{old['added_ranked']} and {new['added_ranked']} morphology matches. "
            f"At {cutoffs['assignment']:g} they retained {old['added_accepted']} and "
            f"{new['added_accepted']}. Both methods used the same candidates. "
            + options["intro"]
        )
        options["group"] = "Proxy set"
        options["notes"] += (
            "</p>\n<p>The protected comparison also follows the slider. It restores strong "
            "original pairs displaced by occupancy. The hemilineage check uses a separate "
            "annotation. Other sources exclude cells in the morphology set. "
            "The groups overlap and all comparisons are exploratory."
        )
    if args.expansion and "morphology_all" in groups:
        sample = groups["morphology_all"]
        added = sample["added"]
        missing = sample["eligible"] - sample["original"]["reciprocal"]
        options["intro"] = (
            f"Across both groups the search recovered {added:,} of {missing:,} missing candidates. "
            f"Of those, {sample['added_ranked']:,} won a one-to-one match and "
            f"{sample['added_accepted']:,} passed the fixed {cutoffs['sites']:g} cutoff. "
            "These comparisons are exploratory. " + options["intro"]
        )
    html = PAGE.substitute(data=json.dumps(data), wide=wide, zoom=zoom, **options)
    (root / html_path).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
