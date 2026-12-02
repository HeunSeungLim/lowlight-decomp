"""Check that every generated macro the manuscript uses is defined. One missing macro is a failure."""
import re, sys, os, glob
P=os.path.dirname(os.path.abspath(__file__))
defined=set()
for f in ("numbers.tex","numbers_method.tex","numbers_final.tex", "numbers_declared.tex"):
    p=os.path.join(P,f)
    if os.path.exists(p): defined |= set(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}", open(p).read()))
used=set()
for f in glob.glob(os.path.join(P,"sec_*.tex"))+[os.path.join(P,"main.tex")]+glob.glob(os.path.join(P,"tab_*_rows.tex")):
    used |= set(re.findall(r"\\(n[A-Za-z]+)\{\}", open(f).read()))
missing=sorted(used-defined); unused=sorted(defined-used)
print(f"used {len(used)} / defined {len(defined)} / undefined {len(missing)} / unused {len(unused)}")
if missing: print("undefined:", missing); sys.exit(1)
