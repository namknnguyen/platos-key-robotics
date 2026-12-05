"""Split a report into units (paragraphs, list items, table rows) with stable ids.

Supported inputs:
  *.xml  - docs export (read the doc body with the docs tool and save data.xml). Ids are block ids;
           short ids like '.123' are expanded with the preceding full prefix.
  *.md   - Markdown. Ids are 'L<line>' for paragraphs/list items and 'R<line>' for table rows,
           tables are 'T<first line>'. Prefer '~unique text' unit references for Markdown, since
           line numbers move when the report is edited.
Links to the evidence page (EVIDENCE_URL in roots.json or the EVIDENCE_URL environment variable) are
replaced by a placeholder so their labels are not mistaken for claims.
"""
import os, re, json, html
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
_cfg = json.load(open(os.path.join(HERE, "roots.json"))) if os.path.exists(os.path.join(HERE, "roots.json")) else {}
EVID = os.environ.get("EVIDENCE_URL") or _cfg.get("EVIDENCE_URL") or "\0none"
PH = "⟨evidence⟩"

def load(report_path):
    return _load_md(report_path) if report_path.endswith(".md") else _load_xml(report_path)

def _load_xml(p):
    root = ET.fromstring(open(p, encoding="utf-8").read())
    last = ""
    for e in root.iter():
        i = e.get("id")
        if i:
            if i.startswith("."): e.set("fid", last + i)
            else: last = i.rsplit(".", 1)[0]; e.set("fid", i)
    units, sec = [], ""
    def text(e):
        out = []
        def rec(x):
            if x.tag == "link" and EVID in (x.get("href") or ""):
                out.append(PH); return
            if x.tag == "date": out.append(x.get("value", ""))
            if x.text: out.append(x.text)
            for ch in x:
                rec(ch)
                if ch.tail: out.append(ch.tail)
        rec(e); return "".join(out)
    def walk(e):
        nonlocal sec
        for c in e:
            if c.tag == "paragraph":
                t = text(c)
                if c.get("heading"):
                    if c.get("heading") in ("1", "2"): sec = t
                    units.append(dict(id=c.get("fid"), sec=sec, kind="heading", text=t)); continue
                units.append(dict(id=c.get("fid"), sec=sec, kind="p", text=t))
            elif c.tag == "table":
                rows = [r for r in c if r.tag == "row"]
                for r in rows:
                    units.append(dict(id=r.get("fid"), sec=sec, kind="row", table=c.get("fid"), text=" | ".join(text(x) for x in r)))
            elif c.tag in ("list", "listItem"): walk(c)
    walk(root)
    return units

def _load_md(p):
    lines = open(p, encoding="utf-8").read().split("\n")
    units, sec, buf, start, table = [], "", [], None, None
    def flush():
        nonlocal buf, start
        if buf: units.append(dict(id=f"L{start}", sec=sec, kind="p", text=_md_text(" ".join(buf))))
        buf, start = [], None
    for n, l in enumerate(lines, 1):
        s = l.strip()
        if s.startswith("#"):
            flush(); table = None; t = s.lstrip("#").strip()
            if len(s) - len(s.lstrip("#")) <= 2: sec = t
            units.append(dict(id=f"L{n}", sec=sec, kind="heading", text=t)); continue
        if s.startswith("|"):
            flush()
            if re.fullmatch(r"\|[\s:|-]+\|?", s): continue
            if table is None: table = f"T{n}"
            cells = [c.strip() for c in s.strip("|").split("|")]
            units.append(dict(id=f"R{n}", sec=sec, kind="row", table=table, text=_md_text(" | ".join(cells)))); continue
        table = None
        if not s: flush(); continue
        if re.match(r"([-*+]|\d+\.)\s", s): flush(); start = n; buf = [re.sub(r"^([-*+]|\d+\.)\s+", "", s)]; continue   # continuation lines join the item
        if start is None: start = n
        buf.append(s)
    flush()
    return units

def _md_text(t):
    t = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", lambda m: PH if EVID in m.group(2) else m.group(1), t)   # links -> label
    t = re.sub(r"(\*\*|__|\*|`)", "", t)                                                       # emphasis, code
    return html.unescape(t)

# number tokens that are claims (identifiers such as C2S-160M, H-B1, E7, fp32, A.6 are skipped)
TOK = re.compile(r"[−+]?\d[\d,]*(?:\.\d+)?(?:e[−-]?\d+)?")
def number_tokens(t):
    out = []
    for m in TOK.finditer(t):
        a, b = m.span(); s = m.group(0)
        pre = t[max(0, a - 2):a]; post = t[b:b + 1]
        if pre[-1:].isalpha() or pre[-1:] in ("§", "_"): continue
        if pre[-1:] in ("-", ".", "/") and pre[:1].isalnum(): continue
        if (post.isalpha() and post not in ("×", "x")) or post == "_": continue
        if post == "x" and t[b:b + 2] != "x ": continue
        if s.endswith(","): s = s[:-1]; b -= 1
        out.append((a, b, s))
    return out

if __name__ == "__main__":
    import sys
    for x in load(sys.argv[1]):
        toks = number_tokens(x["text"]) if x["kind"] in ("p", "row") else []
        print(x["id"], x["kind"], len(toks), x["text"][:110])
