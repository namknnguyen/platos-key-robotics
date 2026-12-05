"""Offline deck builder. Run from anywhere with nice -n 19 python3."""
import ast
import base64
import csv
import io
import json
import math
import re
import statistics
import struct
import tempfile
import zlib
from collections import defaultdict
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUNS = {"v1": ["20261205-114143", "20261205-114144"],
        "v2": ["20261205-121047", "20261205-121050"]}
stamp = datetime.now(ZoneInfo("Australia/Sydney")).strftime("%d %b %Y %H:%M %Z")
records = {}
slides = []


def read(path, mode="text"):
    try:
        raw = (ROOT / path).read_bytes()
        if not raw:
            return None
        if mode == "png":
            return raw if raw.startswith(b"\x89PNG\r\n\x1a\n") and raw.endswith(b"IEND\xaeB\x60\x82") else None
        data = raw.decode("utf-8-sig")
        if mode == "json":
            return json.loads(data)
        if mode == "csv":
            if not data.endswith(("\n", "\r")):
                return None
            rows = list(csv.DictReader(io.StringIO(data), strict=True))
            return rows if rows and all(None not in r and None not in r.values() for r in rows) else None
        return data
    except (OSError, ValueError, UnicodeError, csv.Error):
        return None


def write(name, data):
    path = OUT / name
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data.encode() if isinstance(data, str) else data)
    Path(f.name).chmod(0o644)
    Path(f.name).replace(path)


def put(slide, key, value, path, field, status):
    if isinstance(value, float) and not math.isfinite(value):
        value = None
    records[key] = dict(slide=slide, key=key, value=value, source_file=str(path),
                        source_field=field, status=status if value is not None else "pending",
                        provenance=("exploratory pilot" if str(path).startswith("analysis/pilot/") else
                                    "analysed experiment" if str(path).startswith("analysis/") else
                                    "raw experiment" if str(path).startswith("runs/") else
                                    "external reference" if str(path).startswith("sources/") else "project specification"))


def flatten(slide, tag, field, val, path):
    if isinstance(val, dict):
        for k, v in val.items():
            flatten(slide, tag, f"{field}.{k}", v, path)
    elif isinstance(val, list):
        for i, v in enumerate(val):
            flatten(slide, tag, f"{field}.{i}", v, path)
    else:
        if val is None and ".label_equivalent" in field and field.endswith(".label_equivalent"):
            val="No tested budget matched"
        put(slide, f"{tag}.{field}", val, path, field, "final")


def collect(tag, ids):
    path = f"analysis/{tag}/summary.json"
    summary = read(path, "json")
    groups = {8: ["H1_swap"], 9: ["H2_control"], 10: ["H3_headstart", "label_equivalent"],
              11: ["gate_targets", "H4_gate", "H4_gate_per_target"]}
    for slide, fields in groups.items():
        for field in fields:
            flatten(slide, tag, field, (summary or {}).get(field) if isinstance(summary, dict) else None, path)
    for slide, field in [(8,"H1_swap.r2_median_metric_only"),(9,"H2_control.ci_keyring_procrustes.mean"),
                         (9,"H2_control.ci_keyring_procrustes.n"),(10,"H3_headstart.n")]:
        if f"{tag}.{field}" not in records:
            flatten(slide, tag, field, None, path)
    if isinstance(summary,dict):
        for field,value in summary.items():
            if field.startswith("ring_size_spearman"):
                flatten(12,tag,field,value,path)
    if (ROOT / path).exists():
        return
    for run in ids:
        for kind in ("swap", "control", "gate"):
            for f in sorted((ROOT / "runs" / run / "csv").glob(f"{kind}_seed*.csv")):
                source = f.relative_to(ROOT)
                rows = read(source, "csv") or []
                grouped = defaultdict(list)
                if kind=="gate":
                    for target in {r.get("target") for r in rows}:
                        checks=[r for r in rows if r.get("target")==target and r.get("kind")=="member_loo"]
                        if checks and all(r.get("accepted")=="False" for r in checks):
                            put(11,f"{tag}.{f.stem}.{target}.fallback",target,source,
                                f"target={target}, all member_loo accepted=False","preliminary")
                try:
                    for row in rows:
                        if kind == "gate":
                            if row["kind"] == "target":
                                for col in ("accepted", "readback_median_err"):
                                    val = row[col] if col == "accepted" else float(row[col])
                                    put(11, f"{tag}.{f.stem}.{row['robot']}.{col}", val, source,
                                        f"kind=target, robot={row['robot']}, {col}", "preliminary")
                        else:
                            label = row["method" if kind == "swap" else "condition"]
                            for col in (["r2"] if kind == "swap" else ["success","hazard_hit"]):
                                token = row[col].lower()
                                val = float(token == "true") if token in ("true","false") else float(token)
                                grouped[label,col].append(val)
                    for (label,col), vals in grouped.items():
                        agg = statistics.median if kind == "swap" else statistics.mean
                        field = f"{agg.__name__}({col}), group={label}, n={len(vals)}"
                        put(8 if kind=="swap" else 9,f"{tag}.{f.stem}.{label}.{col}",agg(vals),source,field,"preliminary")
                except (ValueError, KeyError, TypeError):
                    for key in [k for k,r in records.items() if r["source_file"]==str(source)]:
                        del records[key]


def fleet():
    """Read literal link lengths and draw a bent pose in each arm's local frame."""
    src = read("robokey/env.py") or ""
    specs = re.findall(r'"(\w+)": dict\(links=(\[[\d., ]+\]).*?modality="(\w+)"', src)
    if not specs:
        return ""
    put(5,"fleet.arms",len(specs),"robokey/env.py","ZOO_SPEC / robot count","final")
    sizes=[len(ast.literal_eval(v)) for _,v,_ in specs]
    put(5,"fleet.links",f"{min(sizes)}–{max(sizes)}","robokey/env.py","ZOO_SPEC / link counts","final")
    w,h = 1080,180
    pixels = bytearray(b"\xff" * (3*w*h))
    def dot(x,y,r,color):
        for yy in range(max(0,int(y-r)),min(h,int(y+r+1))):
            for xx in range(max(0,int(x-r)),min(w,int(x+r+1))):
                if (xx-x)**2+(yy-y)**2<=r*r:
                    i=3*(yy*w+xx)
                    pixels[i:i+3]=color
    for i,(name,links,modality) in enumerate(specs):
        x,y = i*w/len(specs)+19,155
        for j,length in enumerate(ast.literal_eval(links)):
            angle = -1.12 + j*.46
            nx,ny = x+length*88*math.cos(angle),y+length*88*math.sin(angle)
            for t in range(91):
                dot(x+(nx-x)*t/90,y+(ny-y)*t/90,3,b"\x25\x7d\xe0")
            dot(x,y,6,b"\x19\x19\x19")
            x,y=nx,ny
        dot(x,y,5,b"\x25\x7d\xe0")
    def chunk(name,data):
        return struct.pack(">I",len(data))+name+data+struct.pack(">I",zlib.crc32(name+data))
    data = b"".join(b"\0"+pixels[j*w*3:(j+1)*w*3] for j in range(h))
    png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(data))+chunk(b"IEND",b"")
    write("assets/fleet.png",png)
    return embedded(png,"Arm poses in each base frame")+'<div class="labels">'+''.join(f'<b>{n} · {m}</b>' for n,_,m in specs)+'</div>'


def embedded(raw,alt):
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{base64.b64encode(raw).decode()}">'


def show(v):
    return "pending" if v is None else escape(format(v,".3g") if isinstance(v,float) else str(v))


def slide(title,body,notes):
    slides.append((title,body,notes))


def group(slide_no,tag,fig=None):
    data=[r for k,r in records.items() if r["slide"]==slide_no and k.startswith(tag+".") and r["value"] is not None]
    prelim=any(r["status"]=="preliminary" for r in data)
    selected=[]
    if slide_no==8:
        selected=[r for r in data if (".procrustes.r2" in r["key"] or r["key"].endswith(("r2_median_metric_only","n_metric_only_pairs","retention_median_all")))]
    elif slide_no==9:
        selected=[r for r in data if any(c in r["key"] for c in ("keyring_procrustes.","keyring_random_rot.","keyring_shuffled.","own_labels_full.")) and r["key"].endswith((".success",".mean"))]
    elif slide_no==10:
        selected=[r for r in data if r["key"].endswith(("keyed_value_r2_median","own100_value_r2_median","wins",".n")) and "H3_headstart" in r["key"]]
    elif slide_no==11:
        for r in data:
            if r["key"].endswith(".accepted"):
                k=r["key"].rsplit(".",1)[0]
                robot=records.get(k+".robot",{}).get("value",k.split(".")[-1])
                seed=records.get(k+".seed",{}).get("value",k.split(".")[1].replace("gate_seed",""))
                if str(r["value"]).lower()=="false":
                    selected.append(dict(r,key=f"seed {seed} · {robot} refused",value=records.get(k+".readback_median_err",{}).get("value")))
        selected.extend(r for r in data if ".H4_gate." in r["key"])
        for r in data:
            if ".H4_gate_per_target." in r["key"] and r["key"].endswith(".success"):
                prefix=r["key"].rsplit(".",1)[0]
                robot=records.get(prefix+".target",{}).get("value")
                seed=records.get(prefix+".seed",{}).get("value")
                if any(x["key"]==f"seed {seed} · {robot} refused" for x in selected):
                    selected.append(dict(r,key=f"{robot} seed {seed} · control success"))
    if slide_no==10:
        for r in data:
            if r["key"].endswith(".label_equivalent") and ".label_equivalent." in r["key"]:
                prefix=r["key"].rsplit(".",1)[0]
                target=records.get(prefix+".target",{}).get("value","?")
                seed=records.get(prefix+".seed",{}).get("value","?")
                selected.append(dict(r,key=f"{target} seed {seed} · labels to match"))
    names={"r2_median_metric_only":"Median R², metric pairs","retention_median_all":"Median retention, all pairs","n_metric_only_pairs":"Metric pair-seeds","keyed_value_r2_median":"Keyed median value R²","own100_value_r2_median":"Own-label median value R²","wins":"Keyed wins","n":"Target-seeds"}
    items=[]
    for r in selected:
        k=r["key"].removeprefix(tag+".")
        label=names.get(k.split(".")[-1],k.removeprefix("H2_control.ci_").replace(".mean","").replace("keyring_","").replace("swap_seed","seed ").replace(".procrustes.r2"," · rotation R²").replace("control_seed","seed ").replace("_"," "))
        if r["status"]=="preliminary" and "n=" in r["source_field"]:
            label += " (n=" + r["source_field"].rsplit("n=",1)[1] + ")"
        if k.startswith("H2_control.ci_"):
            n=records.get(r["key"].rsplit(".",1)[0]+".n",{}).get("value")
            label += f" (n={n})" if n is not None else ""
        if k.startswith("H4_gate."):
            label = ("Accepted" if k.endswith("True") else "Refused") + " · control success"
        style="baseline" if "own" in k else "control" if any(c in k for c in ("random","shuffled","straight")) else "key"
        items.append(f'<div class="{style}">{escape(label)} <strong>{show(r["value"])}</strong></div>')
    body=''.join(items) or ("No refusals in available rows" if slide_no==11 and data else "Result pending")
    art=""
    if fig:
        path=f"figures/{tag}/{fig}.png"
        raw=read(path,"png")
        if raw:
            put(slide_no,f"{tag}.{fig}.image",path,path,"embedded figure, including axes and annotations","final")
        art=embedded(raw,path) if raw else '<div class="pending">Figure pending</div>'
    if slide_no==11 and tag=="v1" and data:
        for row in data:
            if row["key"].endswith(".fallback"):
                body+=f'<small>{escape(row["value"])} used the all-donor fallback ({escape(row["key"].split(".")[1])}).</small>'
    if slide_no==12:
        body=""
    return f'<article><h3>{tag} · '+("pre-registered" if tag=="v1" else "post-hoc recipe")+f'</h3><small>{"PRELIMINARY · raw run" if prelim else "Analysis"}</small>{art}<div class="metrics">{body}</div></article>'


def paired(i,fig=None):
    return '<div class="pair">'+''.join(group(i,t,fig) for t in RUNS)+'</div>'


for tag,ids in RUNS.items():
    collect(tag,ids)
slide("Plato’s Key for Robots","<p class='lead'>Every robot you train leaves a key behind. The next robot unlocks it with one rotation.</p>","Can the new arm borrow a value estimate before anyone labels its task data?")
slide("New hardware changes what a robot sees","<p class='lead'>The goal and hot plate stay put. A different arm encodes their positions differently. Can its planner still use the fleet’s value and safety models?</p>","Each robot learns its own dynamics from play. The expense we target is acquiring task labels for each new body. Source: report/method.md.")
external="sources/SOURCES.md"
match=re.search(r"median transfer accuracy ([\d.]+%) vs ([\d.]+%)",read(external) or "")
for i,k in enumerate(("transfer","within_model")):
    put(3,"external."+k,match[i+1] if match else None,external,"Plato's Key / median transfer accuracy", "final")
slide("A rotation carried facts between language models",f'<div class="big">{show(records["external.transfer"]["value"])} <span>cross-model</span> &nbsp; {show(records["external.within_model"]["value"])} <span>within-model</span></div><p>Median transfer accuracy in Hazy Research’s language-model swap test.</p>',"External reference, Hazy Research, 25 Nov 2026. Source: sources/SOURCES.md. These measurements concern language models.")
labels=["Trained robots","Export latents","KeyRing","Fit rotation","Plug in heads","New planner"]
diagram='<svg viewBox="0 0 1100 120" role="img" aria-label="Transfer pipeline">'+''.join(f'<text x="{85+184*i}" y="65" text-anchor="middle" font-size="25">{l}</text>'+ (f'<path d="M{160+184*i} 58h23l-7 -5m7 5l-7 5" fill="none" stroke="#257de0" stroke-width="3"/>' if i<5 else '') for i,l in enumerate(labels))+'</svg>'
slide("Can a new planner read the fleet’s predictions?",diagram+"<p>Fit a key using shared poses. Check what it decodes before trusting the borrowed heads.</p>","The new robot plans in its own dynamics model. Its world coordinates pass through the key when scoring candidate actions. Source: report/method.md.")
slide("Different arms reach around the same hot plate",fleet()+f"<p>{show(records.get('fleet.arms',{}).get('value'))} simulated arms ({show(records.get('fleet.links',{}).get('value'))} links) use Cartesian, polar or heat-map sensors. Reach the green goal while keeping the tip clear of the hot plate.</p>","Link lengths are read from robokey/env.py ZOO_SPEC. Poses are illustrative and drawn in local base frames.")
slide("Read back the scene before deployment","<p class='lead'>Each arm visits shared poses. Fit the rotation on one set. On held-out poses, decode the goal, plate and tip. The worst median error decides.</p>","A library probe reads known calibration geometry. Members face a leave-one-out check. The gate is a calibration check, not a collision certificate. Source: report/method.md.")
pilot="analysis/pilot/recipe_progression.csv"
pvals=[]
for i,row in enumerate(read(pilot,"csv") or []):
    for col in ("rot_r2_median","n_pairs"):
        put(7,f"pilot.{i}.{col}",row.get(col),pilot,f"recipe={row.get('recipe')}, {col}","final")
    if i in (0,1,6):
        try:
            pvals.append(show(float(row['rot_r2_median'])))
        except (KeyError,ValueError,TypeError):
            pvals.append('pending')
slide("What makes a world model easier to align?","<p>Split world from body. Balance sensor losses. Whiten shared poses. In the revised recipe, encode the sensor streams separately.</p><p>Exploratory median swap R² · plain / split / per-stream<br><strong>"+' &nbsp; / &nbsp; '.join(pvals or ["pending"])+"</strong></p>","Development pilot only. Split-only performance also fell. See analysis/pilot/recipe_progression.csv for every recipe and sample size.")
slide("Can another robot decode the scene?",paired(8,"fig4_swap_matrix"),"Raw rows show median rotation R² across all pairs per seed. Final metric-only R² uses the narrower subset. Random and shuffled controls are in the dashboard.")
slide("Can borrowed heads guide the arm?",paired(9,"fig1_control"),"Success is reaching without contact. Preliminary rows include all targets for each seed. Final means use deploy-eligible targets only. Dashboard includes hazard hits, sample sizes and saved intervals.")
slide("How many labels match a borrowed head?",paired(10,"fig2_label_curve"),"Compare keyed value R² to a head trained on target labels. The dashboard lists the smallest tested target-label budget matching keyed performance for each accepted target-seed. Null means no tested budget matched when the source row exists.")
slide("Which arms does the gate refuse?",paired(11),"Rows show read-back error for refused arms. H4_gate.False and True are keyed control success fractions on refused and accepted targets. Individual target success is in the dashboard.")
slide("How much calibration does each adapter need?",paired(12,"fig3_anchors"),"Compare the rotation, ridge and MLP curves at matched anchor budgets. Read the figure against its axis limits; negative R² can occur.")
unpaired=sorted(ROOT.glob("runs/*/csv/unpaired_seed*.csv"))
seen=[str(p.relative_to(ROOT)) for p in unpaired if read(p,"csv")]
stretch_rows=[]
for file in sorted((ROOT/"analysis").glob("*/summary.json")):
    summary=read(file,"json")
    if not isinstance(summary,dict):
        continue
    for field,value in summary.items():
        if "unpaired" in field.lower() or "wasserstein" in field.lower():
            flatten(13,file.parent.name,field,value,file.relative_to(ROOT))
for file in sorted((ROOT/"analysis").glob("*/*unpaired*.csv")):
    for i,row in enumerate(read(file,"csv") or []):
        for field,value in row.items():
            if field in ("method","donor","recipient","r2","frac_goal_decoded_nearer_hazard","r2_median","n_pairs") or "share" in field:
                put(13,f"{file.parent.name}.{file.stem}.{i}.{field}",value,file.relative_to(ROOT),f"row {i+1}, {field}","final")
        if file.name == "unpaired_summary.csv":
            method = row.get("method","")
            labels = {"paired_procrustes":"Paired poses", "unpaired_wasserstein":"Unpaired poses"}
            if method not in labels:
                continue
            def metric(field):
                try:
                    return show(float(row[field]))
                except (ValueError,TypeError,KeyError):
                    return "pending"
            stretch_rows.append(f'<article><h3>{labels[method]}</h3><small>Exploratory · {escape(row.get("n_pairs","pending"))} ordered pairs</small>'
                                f'<p>Median scene R²<br><strong>{metric("r2_median")}</strong></p>'
                                f'<div>Fraction meeting the registered R² target: <b>{metric("share_r2_ge_0_9")}</b></div></article>')
if not stretch_rows:
    put(13,"stretch.unpaired",None,"analysis/stretch/unpaired_summary.csv","unpaired analysis","pending")
stretch_body=('<div class="pair">'+"".join(stretch_rows)+'</div>') if stretch_rows else ("Raw file available · analysed result pending" if seen else "Result pending")
slide("Can calibration work without matched poses?",stretch_body,"Addendum B predicts ambiguity because goal and hazard locations can exchange identities under distribution matching. See analysis/stretch/unpaired_summary.csv and the appendix for per-pair values.")
lane_html=[]
for lane in sorted((ROOT/"lanes").glob("*/BRIEF.md")):
    folder=lane.parent
    bank=[]
    for doc in ("RESULTS.md","STATUS.md"):
        for line in (read(folder/doc) or "").splitlines():
            refs=re.findall(r"[\w./-]+\.(?:csv|json|log|png)\b",line)
            if any((folder/ref).is_file() or (ROOT/ref).is_file() for ref in refs):
                bank.append(line.strip("| ").strip())
    lane_html.append(f'<div><b>{escape(folder.name)}</b> &nbsp; {escape(bank[0]) if bank else "Evidence pending"}</div>')
slide("What has each team lane banked?",''.join(lane_html),"Only entries with a local evidence file qualify. Sources: lanes/*/RESULTS.md and STATUS.md.")
scope=re.search(r"## Honest scope\s*(.*?)(?:\n## |\Z)",read("README.md") or "",re.S)
bullets=re.split(r"\n- ",scope[1].strip().removeprefix("- ")) if scope else []
for i,b in enumerate(bullets):
    for j,token in enumerate(re.findall(r"\d+(?:\.\d+)?",b)):
        put(15,f"scope.{i}.{j}",token,"README.md",f"Honest scope / bullet {i+1}","final")
slide("What this simulation establishes","<ul>"+''.join("<li>"+escape(re.sub(r"\s+"," ",b).replace("*",""))+"</li>" for b in bullets)+"</ul>","Source: README.md, Honest scope.")
demo_cmd = re.search(r"python3 demo/bring_up_new_robot\.py --links ([\d.,]+)",read("README.md") or "")
links = demo_cmd[1] if demo_cmd else "..."
put(16,"demo.link_lengths",links if demo_cmd else None,"README.md","Run it / --links","final")
slide("Watch a new arm join the fleet",f"<code>nice -n 19 python3 demo/bring_up_new_robot.py --links {links} --modality heat</code><p>Watch the read-back decision first. Then compare goal reaches and hot-plate contacts across planners.</p>","Presenter command only. Check the terminal’s gate and recipe labels. A smoke-test recording must be labelled as such.")
slide("Numbers and sources",'<p><a href="dashboard.html">Open the numbers dashboard ↗</a></p><p>Every entry identifies its file, field and analysis status.</p>',"The dashboard is a sibling file. Notes on result slides also identify their sources.")
css="""*{box-sizing:border-box}body{margin:0;font:24px/1.35 Helvetica Neue,Arial,sans-serif;color:#191919}#stage{width:1280px;height:720px;position:absolute;left:50%;top:50%;transform:translate(-50%,-50%) scale(var(--zoom,1))}section{position:relative;width:1280px;height:720px;background:white;padding:60px 70px 75px;display:none}section.on{display:block}h1{font-size:52px;line-height:1.08;letter-spacing:-2px;margin:16px 0 36px}section:first-child h1{font-size:84px;margin-top:100px}p{max-width:990px;font-size:32px}.lead{font-size:42px;max-width:960px}.big{font-size:72px;color:#257de0}.big span{font-size:28px;color:#666}.pair,.labels{display:flex;gap:24px}.pair article,.labels b{flex:1}.labels{text-align:center;font-size:19px;gap:0}h3{font-size:28px;margin:0}small,footer{font-size:16px;color:#666}img{max-width:100%;max-height:230px;object-fit:contain}.pending{padding:12px;text-align:center;background:#f2f2f2;color:#666;margin:8px 0}.metrics{font-size:24px;max-height:255px;overflow:auto}.metrics div{border-bottom:1px solid #ddd}.metrics strong{float:right;color:#257de0}.metrics .baseline strong{color:#f47230}.metrics .control strong{color:#666}footer{position:absolute;bottom:24px;left:70px;right:70px;border-top:1px solid #ddd;padding-top:10px}footer b{float:right}aside{display:none;position:absolute;inset:25% 5% 13%;background:#fff;padding:32px;border:2px solid #257de0;overflow:auto;box-shadow:0 8px 40px #0002;font-size:21px}body.notes section.on aside{display:block}li{margin-bottom:14px}code{color:#257de0;font-size:26px}a,strong{color:#257de0}@page{size:1280px 720px;margin:0}@media print{#stage{position:static;transform:none}section,section.on{display:block;break-after:page}section:last-child{break-after:auto}aside{display:none!important}}"""
doc='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Plato’s Key for Robots</title><style>'+css+'</style><main id="stage">'
for i,(title,body,note) in enumerate(slides,1):
    files=sorted({r["source_file"] for r in records.values() if r["slide"]==i})
    doc+=f'<section class="{"on" if i==1 else ""}"><h1>{escape(title)}</h1>{body}<aside>{escape(note)}<hr>{escape(", ".join(files))}</aside><footer>Built {stamp} from result files · PRELIMINARY = raw run files, not yet analysed <b>{i} / {len(slides)}</b></footer></section>'
doc+='''</main><script>const pages=[...document.querySelectorAll("section")];let i=0;function fit(){document.body.style.setProperty("--zoom",Math.min(innerWidth/1280,innerHeight/720))}fit();addEventListener("resize",fit);addEventListener("keydown",e=>{if(e.key.toLowerCase()==="n")document.body.classList.toggle("notes");const d={ArrowRight:1," ":1,ArrowLeft:-1}[e.key];if(d){e.preventDefault();pages[i].classList.remove("on");i=Math.max(0,Math.min(pages.length-1,i+d));pages[i].classList.add("on")}})</script></html>'''
dash='<!doctype html><html lang="en"><meta charset="utf-8"><title>Numbers and sources</title><style>body{font:16px/1.45 system-ui;margin:3vw;color:#191919}table{width:100%;border-collapse:collapse}td,th{padding:6px 9px;text-align:left;border-bottom:1px solid #ddd;overflow-wrap:anywhere}th{background:#eef4fa}</style><h1>Numbers and sources</h1><p>'+stamp+' · Raw metrics are preliminary. Pilot entries are exploratory. External entries quote the source digest.</p><table><tr><th>Key<th>Value<th>Status<th>Source file and field'
for i,(title,_,_) in enumerate(slides,1):
    rows=[r for r in records.values() if r["slide"]==i]
    if rows:
        dash+=f'<tr><th colspan="4">Slide {i} · {escape(title)}</th></tr>'
    for r in rows:
        dash+=f'<tr><td>{escape(r["key"])}<td>{show(r["value"])}<td>{escape(r["status"])} · {escape(r["provenance"])}<td>{escape(r["source_file"])}<br>{escape(r["source_field"])}'
write("numbers.json",json.dumps(list(records.values()),indent=2,allow_nan=False))
write("dashboard.html",dash+"</table></html>")
write("deck.html",doc)
print(stamp, len(slides),"slides,",len(records),"source entries")

