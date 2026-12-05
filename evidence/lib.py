"""Evidence library: every report number is produced here from a saved output of the original runs.

Each claim is a function decorated with @claim. It receives an Ev object and returns a list of pairs
(report_text, value): report_text is the exact substring of the report, value is what the saved outputs
give, in the report's units. Locate values with:
  ev.cell(file, where, col)      a value stored in a CSV row          -> that line is highlighted
  ev.lit(file, needle, near=..)  a literal in a text/log/code file    -> that line is highlighted
  ev.nb(notebook, needle)        printed output of an executed notebook -> output line + its code cell
  ev.js(file, *keys)             a value in a JSON file               -> the key's line is highlighted
  ev.pdf(file, page, needle)     a statement in a source paper        -> the sentence is highlighted
  ev.csv(file) + pandas          an aggregate computed here           -> the computation is the trace
File names are "<root>/<relative path>", with roots defined in roots.json next to this file
(e.g. {"res": "/path/to/project/runs/20261024-132214/csv"}), or absolute paths.
"""
import os, re, json, io, contextlib
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = json.load(open(os.path.join(HERE, "roots.json"))) if os.path.exists(os.path.join(HERE, "roots.json")) else {}

def path(f):
    if os.path.isabs(f): return f
    k, rest = f.split("/", 1)
    if k not in ROOTS: raise KeyError(f"root '{k}' not in roots.json")
    root = ROOTS[k] if os.path.isabs(ROOTS[k]) else os.path.normpath(os.path.join(HERE, ROOTS[k]))
    return os.path.join(root, rest)

CLAIMS = []

def claim(cid, unit, text, origin=(), note=""):
    """cid: anchor id on the evidence page; unit: report block id, or '~unique text' inside the block;
    text: what is claimed; origin: code that wrote the raw outputs, as 'root/file::anchor text' (shown
    as a snippet) or a URL."""
    def deco(f):
        CLAIMS.append(dict(id=cid, unit=unit, text=text, origin=list(origin), note=note, fn=f))
        return f
    return deco

_cache = {}
def _lines(p):
    if p not in _cache: _cache[p] = open(p, encoding="utf-8", errors="replace").read().split("\n")
    return _cache[p]

def _nb_flat(p):
    """Notebook as lines: code cells followed by their printed outputs, with a map back to cells."""
    key = ("nb", p)
    if key in _cache: return _cache[key]
    nb = json.load(open(p)); lines, meta = [], []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code": continue
        for s in "".join(c["source"]).split("\n"): lines.append(s); meta.append((i, "code"))
        for o in c.get("outputs", []):
            if "text" in o: outs = "".join(o["text"]).split("\n")
            elif "data" in o and "text/plain" in o["data"]:
                v = o["data"]["text/plain"]; outs = ("".join(v) if isinstance(v, list) else v).split("\n")
            else: outs = []
            for s in outs: lines.append(s); meta.append((i, "out"))
    _cache[key] = (lines, meta)
    return _cache[key]

def text_lines(p):
    return _nb_flat(p)[0] if p.endswith(".ipynb") else _lines(p)


class Ev:
    def __init__(self):
        self.items = []
        self.printed = io.StringIO()

    def _snip(self, kind, f, lines, n, needle, ctx=3, extra=None, header=None):
        lo, hi = max(0, n - ctx), min(len(lines), n + ctx + 1)
        self.items.append(dict(kind=kind, file=f, line=n + 1, needle=needle,
                               lines=[(i + 1, lines[i]) for i in range(lo, hi)], header=header, extra=extra))

    def lit(self, f, needle, near=None, nth=0, value=None, ctx=3):
        """needle in a saved text file; near: a string that must be on the same line."""
        L = text_lines(path(f))
        hits = [i for i, l in enumerate(L) if needle in l and (near is None or near in l)]
        if len(hits) <= nth: raise LookupError(f"'{needle}' (near {near}) not found in {f}")
        n = hits[nth]; self._snip("file", f, L, n, needle, ctx)
        return _num(needle) if value is None else value

    def nb(self, f, needle, near=None, nth=0, value=None, ctx=2):
        """needle in the printed output of an executed notebook; shows the printing cell's code too."""
        L, M = _nb_flat(path(f))
        hits = [i for i, l in enumerate(L) if M[i][1] == "out" and needle in l and (near is None or near in l)]
        if len(hits) <= nth: raise LookupError(f"'{needle}' not in outputs of {f}")
        n = hits[nth]; cell = M[n][0]
        code = [(i + 1, L[i]) for i in range(len(L)) if M[i] == (cell, "code")]
        out = [(i + 1, L[i]) for i in range(max(0, n - ctx), min(len(L), n + ctx + 1)) if M[i] == (cell, "out")]
        self.items.append(dict(kind="nb", file=f, line=n + 1, needle=needle, lines=out, code=code, cell=cell))
        return _num(needle) if value is None else value

    def cell(self, f, where, col, fmt=None):
        """value stored in a CSV row. where: {column: value} that must match exactly one row."""
        p = path(f); df = pd.read_csv(p, keep_default_na=False, dtype=str)
        m = np.ones(len(df), bool)
        for k, v in where.items(): m &= (df[k].astype(str) == str(v)).values
        idx = np.flatnonzero(m)
        if len(idx) != 1: raise LookupError(f"{f}: {where} matched {len(idx)} rows")
        raw = df.iloc[idx[0]][col]; L = _lines(p)
        self._snip("csv", f, L, idx[0] + 1, raw, ctx=1, header=L[0], extra=dict(col=col, where=where))
        return float(raw) if fmt is None else fmt(float(raw))

    def js(self, f, *keys):
        """value at keys in a JSON file; shown pretty-printed with the key's line highlighted."""
        obj = json.load(open(path(f))); v = obj
        for k in keys: v = v[k]
        pretty = json.dumps(obj, indent=1, default=str).split("\n"); i = n = 0
        for k in keys:
            pat = f'"{k}":'
            while i < len(pretty) and pat not in pretty[i]: i += 1
            if i >= len(pretty): raise LookupError(f"{f}: key {k} not located")
            n = i; i += 1
        needle = pretty[n].split(":", 1)[1].strip().rstrip(",") if not isinstance(v, (dict, list)) else f'"{keys[-1]}"'
        self._snip("json", f, pretty, n, needle, ctx=2, extra=dict(keys=list(map(str, keys))))
        return v

    def pdf(self, f, page, needle, value=None):
        """a statement in a source paper (page is 1-based); needs PyMuPDF (import fitz)."""
        key = ("pdf", f, page)
        if key not in _cache:
            import fitz
            _cache[key] = fitz.open(path(f))[page - 1].get_text()
        t = re.sub(r"\s+", " ", _cache[key]); i = t.find(needle)
        if i < 0: raise LookupError(f"'{needle}' not on page {page} of {f}")
        self.items.append(dict(kind="pdf", file=f, line=page, needle=needle, lines=[(page, t[max(0, i - 220):i + len(needle) + 220])]))
        return _num(needle) if value is None else value

    def csv(self, f, **kw):
        df = pd.read_csv(path(f), **kw)
        self.items.append(dict(kind="input", file=f, rows=len(df), cols=list(df.columns)))
        return df

    def show(self, *objs):
        """print an intermediate result; shown in the entry as the computation's output."""
        with contextlib.redirect_stdout(self.printed):
            with pd.option_context("display.width", 160, "display.max_columns", 30, "display.max_rows", 80):
                print(*objs)


def _num(s):
    s = s.replace("−", "-").replace(",", "").replace("%", "").replace("+", "").strip()
    m = re.search(r"-?\d+(\.\d+)?(e-?\d+)?", s)
    return float(m.group(0)) if m else s

def pct(x): return 100.0 * float(x)

class A:
    """an approximate report value ("about 700"): passes if |value - stated| <= tol."""
    def __init__(self, v, tol): self.v, self.tol = v, tol

class Fact:
    """a non-numeric statement checked by code: ok must be True; shown explains what was checked."""
    def __init__(self, ok, shown): self.ok, self.shown = bool(ok), shown


def hu(x, d=1):
    """Format x with d decimals, rounding exact .5 ties away from zero (the report's one rounding rule)."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(1).scaleb(-d)
    return str(Decimal(repr(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP))
