"""Check every claim against the saved outputs and the report text, check that every number in the report
is covered, and (optionally) write the evidence page.

  python3 build.py report.md                  check only; exit 1 on any failure or uncovered number
  python3 build.py report.md --html           also write index.html
  python3 build.py report.md --title "X"      page title (default: "Report evidence")
  python3 build.py report.md --prose          list sentences without numbers (for the qualitative pass)
  python3 build.py report.md --corrections    write CORRECTIONS.md from edits.py

claims_*.py in this folder hold the claims; edits.py holds corrections (applied to the report text before
checking, so a whole pass can finish before the live document is edited); skips.py holds numbers that
are names, not claims.
"""
import sys, os, re, json, inspect, html, importlib, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lib
from lib import Ev, CLAIMS
from check import check, split_token, parse_one
from units import load, number_tokens

def resolver(units):
    ids = list(units)
    def resolve(ref):
        if ref in units: return ref
        if ref.startswith("."):
            m = [i for i in ids if i.endswith(ref)]
            return m[0] if len(m) == 1 else None
        if ref.startswith("~"):
            m = [i for i in ids if ref[1:] in units[i]["text"]]
            return m[0] if len(m) == 1 else None
        return None
    return resolve

def _mod(name):
    try: return importlib.import_module(name)
    except ModuleNotFoundError: return None

def apply_edits(units, resolve):
    m = _mod("edits"); done = []
    for u, old, new, why in (getattr(m, "EDITS", []) if m else []):
        uid = resolve(u)
        if uid is None:   # a '~text' reference may no longer match once the edit is in; find the unit by its old or new text
            hits = [i for i, x in units.items() if old in x["text"] or (new and new in x["text"])]
            if len(hits) != 1: raise LookupError(f"edit: unit {u} not found (or old/new text not unique)")
            uid = hits[0]
        t = units[uid]["text"]
        if (new in t if new else True) and old not in t: done.append((u, "already in report")); continue
        if old not in t: raise LookupError(f"edit for {u}: old text not found")
        units[uid]["text"] = t.replace(old, new, 1); done.append((u, "applied to the checked copy only"))
    return done

def run(report, write_html=False, title="Report evidence"):
    units = {u["id"]: u for u in load(report)}; resolve = resolver(units)
    edits_done = apply_edits(units, resolve)
    SKIP = {}
    sk = _mod("skips")
    for u, t, why in (getattr(sk, "SKIPS", []) if sk else []):
        uid = resolve(u)
        if uid: SKIP.setdefault(uid, []).append(t)
    for m in sorted(glob.glob(os.path.join(HERE, "claims_*.py"))):
        importlib.import_module(os.path.basename(m)[:-3])
    results, fails, used = [], [], {}
    for c in CLAIMS:
        ev = Ev(); r = dict(id=c["id"], unit=c["unit"], text=c["text"], origin=c["origin"], note=c["note"], pairs=[])
        fn = c["fn"]; src, start = inspect.getsourcelines(fn)
        r["src"] = dict(file=os.path.basename(inspect.getsourcefile(fn)), start=start, lines=[l.rstrip("\n") for l in src])
        try: pairs = fn(ev)
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"; r["items"] = ev.items; r["printed"] = ev.printed.getvalue()
            results.append(r); fails.append((c["id"], r["error"])); continue
        r["items"] = ev.items; r["printed"] = ev.printed.getvalue()
        uid = resolve(c["unit"]); r["unit"] = uid or c["unit"]
        if uid is None: fails.append((c["id"], f"unit {c['unit']} not found (or not unique) in report")); results.append(r); continue
        u = units[uid]
        for p in pairs:
            if len(p) == 4: ctx, tok, post, v = p
            else:
                s, v = p
                parts = s.split("|")
                ctx, tok, post = (parts + ["", ""])[:3] if len(parts) > 1 else ("", s, "")
                if len(parts) == 2 and _isnum(parts[0]): ctx, tok, post = "", parts[0], parts[1]
            ok, shown = check(tok, v)
            span = _find(u["text"], ctx, tok, post, used.setdefault(uid, []))
            if span is None: ok = False; shown += "  [text not found in report unit]"
            else: used[uid].append(span)
            r["pairs"].append(dict(tok=tok, ok=ok, shown=shown, span=span))
            if not ok: fails.append((c["id"], f"report '{tok}' vs saved outputs {shown}"))
        results.append(r)
    uncovered = []
    for uid, u in units.items():
        if u["kind"] not in ("p", "row"): continue
        spans = used.get(uid, []); sk = SKIP.get(uid, [])
        for a, b, s in number_tokens(u["text"]):
            if any(x <= a and b <= y for x, y in spans) or s in sk: continue
            uncovered.append((uid, s, u["text"][max(0, a - 40):b + 30]))
    if write_html: _html(results, units, title)
    return results, fails, uncovered, edits_done, units

def _isnum(s):
    try: _, ps = split_token(s); return all(parse_one(x) for x in ps)
    except Exception: return False

def _find(text, ctx, tok, post, used):
    """next occurrence of ctx+tok+post whose token part is not already claimed; returns the token span"""
    s = ctx + tok + post; i = text.find(s)
    while i >= 0:
        j = i + len(s); before = text[i - 1:i]; after = text[j:j + 1]
        bound = not (s[:1].isdigit() and (before.isdigit() or before == ".")) and \
                not (s[-1:].isdigit() and (after.isdigit() or (after == "." and text[j + 1:j + 2].isdigit())))
        a, z = i + len(ctx), j - len(post)
        if bound and not any(a < y and x < z for x, y in used): return (a, z)
        i = text.find(s, i + 1)
    return None

# ---------------------------------------------------------------- html
def esc(s): return html.escape(str(s), quote=False)
def _mark(line, needle):
    i = line.find(needle) if needle else -1
    if i < 0: return esc(line)
    return esc(line[:i]) + "<mark>" + esc(needle) + "</mark>" + esc(line[i + len(needle):])
def _code(lines, hl=None, needle=None):
    rows = "".join(f'<tr{" class=hl" if n == hl else ""}><td class="ln">{n}</td><td class="tx">{_mark(l, needle) if n == hl else esc(l)}</td></tr>' for n, l in lines)
    return f'<table class="code">{rows}</table>'

def _item(it):
    k = it["kind"]
    if k == "input":
        return f'<div class="inp">Input: <code>{esc(it["file"])}</code> ({it["rows"]:,} rows; columns {esc(", ".join(map(str, it["cols"][:14])))})</div>'
    if k == "nb":
        return (f'<div class="it"><div class="src">Executed notebook <code>{esc(it["file"])}</code>, cell {it["cell"]}: its code, then its saved output</div>'
                f'<details><summary>Code of cell {it["cell"]}</summary>{_code(it["code"][-40:])}</details>{_code(it["lines"], it["line"], it["needle"])}</div>')
    if k == "pdf":
        t = it["lines"][0][1]; i = t.find(it["needle"])
        return (f'<div class="it"><div class="src">Source <code>{esc(it["file"])}</code>, page {it["line"]}</div><blockquote>…{esc(t[:i])}<mark>'
                f'{esc(it["needle"])}</mark>{esc(t[i + len(it["needle"]):])}…</blockquote></div>')
    head, lines = "", it["lines"]
    if k == "csv":
        w = ", ".join(f"{a} = {b}" for a, b in it["extra"]["where"].items())
        head = f' — row where {esc(w)}, column <code>{esc(it["extra"]["col"])}</code>'
        lines = [(1, it["header"])] + [x for x in it["lines"] if x[0] != 1]
    elif k == "json": head = f' — key {esc(" → ".join(it["extra"]["keys"]))} (pretty-printed)'
    return f'<div class="it"><div class="src">Saved output <code>{esc(it["file"])}</code>, line {it["line"]}{head}</div>{_code(lines, it["line"], it["needle"])}</div>'

def _origin(o):
    if o.startswith("http"): return f'<div class="orig"><a href="{esc(o)}" target="_blank" rel="noopener">{esc(o)}</a></div>'
    f, _, anchor = o.partition("::")
    try:
        L = lib.text_lines(lib.path(f)); n = next(i for i, l in enumerate(L) if anchor and anchor in l)
        snip = [(i + 1, L[i]) for i in range(max(0, n - 2), min(len(L), n + 25))]
        return f'<details class="orig"><summary>Code that wrote the raw outputs: <code>{esc(f)}</code>, line {n + 1}</summary>{_code(snip, n + 1, anchor)}</details>'
    except Exception as e:
        return f'<div class="bad">Origin not found: {esc(o)} ({esc(e)})</div>'

def _html(results, units, title):
    order = list(units); secs = {}
    for r in results: secs.setdefault(units.get(r["unit"], {}).get("sec", "?"), []).append(r)
    body, nav, seen_u, seen_t = [], [], set(), set()
    for s in [x for x in dict.fromkeys(units[u]["sec"] for u in order) if x in secs]:
        sid = "sec-" + re.sub(r"\W+", "-", s.lower()).strip("-")[:40]
        nav.append(f'<a href="#{sid}">{esc(s)}</a>'); body.append(f'<h2 id="{sid}">{esc(s)}</h2>')
        for r in sorted(secs[s], key=lambda r: order.index(r["unit"]) if r["unit"] in order else 0):
            u = units.get(r["unit"], {}); txt = u.get("text", "")
            marks = sorted((p["span"][0], p["span"][1], p["ok"]) for p in r["pairs"] if p.get("span") and p["span"][1] > p["span"][0])
            t2, last = "", 0
            for a, b, ok in marks:
                if a < last: continue
                t2 += esc(txt[last:a]) + f'<mark class="{"ok" if ok else "bad"}">' + esc(txt[a:b]) + "</mark>"; last = b
            t2 += esc(txt[last:])
            rows = "".join(f'<tr><td>{esc(p["tok"])}</td><td><code>{esc(p["shown"])}</code></td><td class="{"ok" if p["ok"] else "bad"}">{"matches" if p["ok"] else "DOES NOT MATCH"}</td></tr>' for p in r["pairs"])
            anchors = ""
            if r["unit"] not in seen_u: seen_u.add(r["unit"]); anchors += f'<span id="u{r["unit"].split(".")[-1]}"></span>'
            if u.get("table") and u["table"] not in seen_t: seen_t.add(u["table"]); anchors += f'<span id="t{u["table"].split(".")[-1]}"></span>'
            calc = (f'<details><summary>How the value is obtained (<code>{esc(r["src"]["file"])}</code>, line {r["src"]["start"]})</summary>'
                    + _code([(r["src"]["start"] + i, l) for i, l in enumerate(r["src"]["lines"])]) + "</details>")
            printed = f'<div class="src">Printed by that code</div><pre class="out">{esc(r["printed"])}</pre>' if r.get("printed") else ""
            body.append(anchors + f'<section class="claim" id="{esc(r["id"])}"><h3><a href="#{esc(r["id"])}">#</a> {esc(r["text"])}</h3>'
                        f'<p class="rep"><span class="lab">Report</span> {t2}</p>' + (f'<p class="note">{esc(r["note"])}</p>' if r["note"] else "")
                        + f'<table class="res"><tr><th>Report says</th><th>Saved outputs give</th><th></th></tr>{rows}</table>'
                        + (f'<div class="bad">Error: {esc(r["error"])}</div>' if r.get("error") else "")
                        + "".join(_item(it) for it in r.get("items", [])) + printed + calc + "".join(_origin(o) for o in r["origin"]) + "</section>")
    n_ok = sum(all(p["ok"] for p in r["pairs"]) and not r.get("error") for r in results)
    page = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    page = page.replace("<!--TITLE-->", esc(title)).replace("<!--NAV-->", "".join(nav)).replace("<!--BODY-->", "".join(body)) \
               .replace("<!--COUNT-->", f"{len(results)} claims, {sum(len(r['pairs']) for r in results)} numbers; {n_ok} claims match")
    page = re.sub(r"/Users/[A-Za-z0-9_.-]+", "~", page)
    open(os.path.join(HERE, "index.html"), "w", encoding="utf-8").write(page)

def prose(units):
    for uid, u in units.items():
        if u["kind"] != "p": continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", u["text"]):
            if not re.search(r"\d", s) and len(s) > 40: print(f"{uid} | {s.strip()}")

def corrections():
    m = _mod("edits"); L = ["# Corrections", "", "| Report block | Was | Now | Why |", "|---|---|---|---|"]
    e = lambda s: s.replace("|", "/").replace("\n", " ")
    for u, o, n, w in getattr(m, "EDITS", []): L.append(f"| {u} | {e(o)} | {e(n) if n else '(removed)'} | {e(w)} |")
    open(os.path.join(HERE, "CORRECTIONS.md"), "w").write("\n".join(L) + "\n")

if __name__ == "__main__":
    a = sys.argv; title = a[a.index("--title") + 1] if "--title" in a else "Report evidence"
    res, fails, unc, done, units = run(a[1], "--html" in a, title)
    if "--prose" in a: prose(units)
    if "--corrections" in a: corrections()
    for cid, msg in fails: print("FAIL", cid, msg)
    for uid, s, ctx in unc: print("UNCOVERED", uid, s, "::", ctx.replace("\n", " "))
    pend = [u for u, st in done if st != "already in report"]
    print(f"{len(res)} claims, {sum(len(r['pairs']) for r in res)} numbers checked; {len(fails)} failures, {len(unc)} uncovered numbers; "
          f"{len(done)} edits ({len(pend)} not yet in the live report)")
    sys.exit(1 if fails or unc else 0)
