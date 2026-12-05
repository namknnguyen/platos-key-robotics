"""Every number in the showcase text must also appear in REPORT.md (the audited source). Prints the ones that don't.
usage: python3 showcase/check_numbers.py"""
import re, os, html
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rep = open(os.path.join(R, "REPORT.md")).read()
num = re.compile(r"(?<![\w.§#])[−-]?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?")
have = set(m.group().replace("−", "-") for m in num.finditer(rep))
for f in ["showcase/HEADLINES.md", "showcase/PITCH.md", "showcase/deck.html", "showcase/live_template.html"]:
    t = open(os.path.join(R, f)).read()
    if f.endswith(".html"):
        t = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", t, flags=re.S); t = html.unescape(t)
    t = re.sub(r"\[§[\d.,§ ]+[^\]]*\]|§\d+(\.\d+)?", " ", t)           # section references
    t = re.sub(r"`[^`]*`|\b\w+\.(?:png|mp4|md|html|py|json|csv)\b", " ", t)  # file names
    miss = sorted({m.group() for m in num.finditer(t) if m.group().replace("−", "-") not in have})
    print(f, "->", miss)
import ast  # film: on-screen strings only (string literals in make_film.py that contain a space)
src = open(os.path.join(R, "showcase/film/make_film.py")).read()
lits = [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
t = " ".join(x for x in lits if " " in x and not x.startswith(("python3", "usage", "The pitch film", "/System")))
miss = sorted({m.group() for m in num.finditer(t) if m.group().replace("−", "-") not in have})
print("showcase/film/make_film.py (on-screen text) ->", miss)
