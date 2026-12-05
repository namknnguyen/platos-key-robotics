"""Compare a number as written in the report with the value the saved outputs give."""
import re, math
from lib import A, Fact

NUM = r"[−+-]?\d[\d,]*(?:\.\d+)?(?:e[−-]?\d+)?"

def parse_one(s):
    s = s.strip()
    m = re.fullmatch(r"(" + NUM + r")\s*(%|×|x)?", s)
    if not m: return None
    t = m.group(1).replace("−", "-").replace(",", "").replace("+", "")
    if "e" in t:
        mant, ex = t.split("e"); d = len(mant.split(".")[1]) if "." in mant else 0
        unit = 0.5 * 10 ** (-d) * 10 ** int(ex)
    else:
        d = len(t.split(".")[1]) if "." in t else 0
        unit = 0.5 * 10 ** (-d)
    return float(t), unit

def split_token(tok):
    """'96–100%' -> ['96%','100%'];  '−2 to +6' -> ['−2','+6'];  '≥ 0.998' -> ('≥', ['0.998'])"""
    t = tok.strip()
    cmp = None
    for c in ("≥", "≤", "<", ">", "~", "±"):
        if t.startswith(c): cmp, t = c, t[len(c):].strip(); break
    if t.startswith("[") and t.endswith("]"): t = t[1:-1].replace(", ", " to ")
    parts = re.split(r"\s*–\s*|\s+to\s+", t)
    if len(parts) == 2:
        suf = re.search(r"(%|×)$", parts[1])
        if suf and not re.search(r"(%|×)$", parts[0]): parts[0] += suf.group(1)
    return cmp, parts

def check(tok, val):
    """returns (ok, explanation)."""
    if isinstance(val, Fact): return val.ok, val.shown
    if isinstance(val, str): return tok == val, repr(val)
    cmp, parts = split_token(tok)
    tol_override = None
    if isinstance(val, A): tol_override, val = val.tol, val.v
    vals = list(val) if isinstance(val, (tuple, list)) else [val]
    if len(vals) != len(parts): return False, f"{len(parts)} numbers in report vs {len(vals)} values"
    exps = []
    for p in parts:
        r = parse_one(p)
        if r is None: return False, f"cannot parse '{p}'"
        exps.append(r)
    ok = True; shown = []
    for (x, unit), v in zip(exps, vals):
        v = float(v)
        if cmp == "±": cmp = None
        if cmp in ("≥", ">"):
            good = v >= x if cmp == "≥" else v > x
        elif cmp in ("≤", "<"):
            good = v <= x if cmp == "≤" else v < x
        else:
            tol = tol_override if tol_override is not None else unit + 1e-9 * max(1, abs(x))
            good = abs(v - x) <= tol
            # exact .5 ties (within float noise): one rule, round half away from zero (audit 2026-12-05, finding 10)
            if good and tol_override is None and unit > 0 and abs(abs(v - x) - unit) <= 1e-6 * unit:
                good = abs(x) > abs(v)
            if not good and cmp == "~": good = abs(v - x) <= max(tol, 0.1 * abs(x))
        ok &= good
        shown.append(_fmt(v))
    return ok, " – ".join(shown)

def _fmt(v):
    if v == 0: return "0"
    a = abs(v)
    if a < 1e-3 or a >= 1e6: return f"{v:.4g}"
    return f"{v:.6g}"
