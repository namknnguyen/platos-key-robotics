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
