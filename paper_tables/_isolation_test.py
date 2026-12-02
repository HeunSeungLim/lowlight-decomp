"""Self-sufficiency test of a bundle. The audit is run with every path outside the bundle directory blocked, for opening and for existence checks alike.

Hooking builtins.open alone is not enough: a leak through os.path.exists would still report
"0 blocked" and look like a pass. Three channels are blocked, and paths are compared by realpath.
"""
import builtins, os, os.path, runpy, sys, tempfile

HERE = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
OUTSIDE = []
OWN_TMP = []          # working folders the audit creates itself; only its own are allowed
_mkdtemp = tempfile.mkdtemp
def _mkdtemp_tracked(*a, **k):
    d = _mkdtemp(*a, **k)
    OWN_TMP.append(os.path.realpath(d))
    return d
tempfile.mkdtemp = _mkdtemp_tracked

def _outside(p):
    try:
        rp = os.path.realpath(os.path.abspath(str(p)))
    except Exception:
        return False
    if rp == HERE or rp.startswith(HERE + os.sep):
        return False
    if any(rp == o or rp.startswith(o + os.sep) for o in OWN_TMP):
        return False
    if rp == os.path.realpath(tempfile.gettempdir()):
        return False   # creating a temporary folder requires seeing its parent
    # the standard library and the interpreter are allowed; only other source trees are blocked
    for allow in (sys.prefix, sys.base_prefix, '/usr', '/lib', '/proc', '/dev', '/etc/localtime'):
        if rp.startswith(os.path.realpath(allow)):
            return False
    return True

_open, _exists, _isdir, _isfile, _stat = (
    builtins.open, os.path.exists, os.path.isdir, os.path.isfile, os.stat)

def guard_open(p, *a, **k):
    if _outside(p):
        OUTSIDE.append(('open', str(p))); raise FileNotFoundError('isolation: outside bundle ' + str(p))
    return _open(p, *a, **k)

def guard_pred(fn, name):
    def g(p, *a, **k):
        if _outside(p):
            OUTSIDE.append((name, str(p))); return False
        return fn(p, *a, **k)
    return g

def guard_raise(fn, name):
    def g(p, *a, **k):
        if _outside(p):
            OUTSIDE.append((name, str(p))); raise FileNotFoundError('isolation: outside bundle ' + str(p))
        return fn(p, *a, **k)
    return g

builtins.open = guard_open
os.path.exists = guard_pred(_exists, 'exists')
os.path.isdir = guard_pred(_isdir, 'isdir')
os.path.isfile = guard_pred(_isfile, 'isfile')
# Blocking open alone leaks through os.open / pathlib / glob.
# os.stat/listdir/scandir and os.open are used internally by the interpreter and subprocess, and hooking them hangs.
# They are left unblocked and recorded here: os.open, os.stat, os.listdir, os.scandir, non-Python child processes.
import io as _io
_io.open = guard_open
import glob as _glob
_glob_orig = _glob.glob
def _glob_guard(pat, *a, **k):
    if _outside(os.path.dirname(str(pat)) or '.'):
        OUTSIDE.append(('glob', str(pat))); return []
    return _glob_orig(pat, *a, **k)
_glob.glob = _glob_guard
import pathlib as _pl
_path_open_orig = _pl.Path.open
def _path_open(self, *a, **k):
    if _outside(self):
        OUTSIDE.append(('pathlib.open', str(self))); raise FileNotFoundError('isolation: outside bundle ' + str(self))
    return _path_open_orig(self, *a, **k)
_pl.Path.open = _path_open

# The audit runs the generators as child processes; hooking the parent alone would not see their accesses.
# The same block is installed in the children, and their violations are collected through a file.
GUARD = tempfile.mkdtemp(prefix="isoguard_"); OWN_TMP.append(os.path.realpath(GUARD))
VIOL = os.path.join(GUARD, "violations.txt")
open(os.path.join(GUARD, "sitecustomize.py"), "w").write("""
import builtins, os, os.path
ROOTS = [r for r in os.environ.get("ISOLATION_ROOTS", "").split(os.pathsep) if r]
LOG = os.environ.get("ISOLATION_LOG", "")
ALLOW = ("/usr", "/lib", "/proc", "/dev", "/etc/localtime")
import sys as _s
ALLOW = ALLOW + (_s.prefix, _s.base_prefix)
def _out(p):
    try: rp = os.path.realpath(os.path.abspath(str(p)))
    except Exception: return False
    for r in ROOTS:
        if rp == r or rp.startswith(r + os.sep): return False
    for a in ALLOW:
        if rp.startswith(os.path.realpath(a)): return False
    return True
def _note(ch, p):
    try:
        with open(LOG, "a") as f: f.write(ch + " " + str(p) + chr(10))
    except Exception: pass
_o, _e, _d, _f = builtins.open, os.path.exists, os.path.isdir, os.path.isfile
def _go(p, *a, **k):
    if _out(p): _note("open", p); raise FileNotFoundError("isolation: outside " + str(p))
    return _o(p, *a, **k)
def _mk(fn, ch):
    def g(p, *a, **k):
        if _out(p): _note(ch, p); return False
        return fn(p, *a, **k)
    return g
builtins.open = _go
os.path.exists = _mk(_e, "exists"); os.path.isdir = _mk(_d, "isdir"); os.path.isfile = _mk(_f, "isfile")
def _mr(fn, ch):
    def g(p, *a, **k):
        if _out(p): _note(ch, p); raise FileNotFoundError("isolation: outside " + str(p))
        return fn(p, *a, **k)
    return g
os.open = _mr(os.open, "os.open")
import io as _io2
_io2.open = _go
import glob as _g2
_gg2 = _g2.glob
def _glob_g(pat, *a, **k):
    if _out(os.path.dirname(str(pat)) or "."): _note("glob", pat); return []
    return _gg2(pat, *a, **k)
_g2.glob = _glob_g
import pathlib as _pl2
_po2 = _pl2.Path.open
def _path_open2(self, *a, **k):
    if _out(self): _note("pathlib.open", self); raise FileNotFoundError("isolation: outside " + str(self))
    return _po2(self, *a, **k)
_pl2.Path.open = _path_open2
""")

import subprocess as _subprocess
_run = _subprocess.run
def _run_guarded(*a, **k):
    env = dict(k.get("env") or os.environ)
    env["PYTHONPATH"] = GUARD + os.pathsep + env.get("PYTHONPATH", "")
    env["ISOLATION_ROOTS"] = os.pathsep.join([HERE] + OWN_TMP)
    env["ISOLATION_LOG"] = VIOL
    k["env"] = env
    return _run(*a, **k)
_subprocess.run = _run_guarded

code = 0
try:
    runpy.run_path('audit_paper_numbers.py', run_name='__main__')
except SystemExit as e:
    code = e.code
    print('exit code', code)
except Exception as e:
    code = 'EXCEPTION'
    print('ISOLATION FAILED:', type(e).__name__, e)
if os.path.exists(VIOL):
    for _line in open(VIOL).read().splitlines():
        _ch, _, _pp = _line.partition(' ')
        OUTSIDE.append((_ch + '(child)', _pp))
print('outside-bundle accesses attempted:', len(OUTSIDE))
for ch, p in OUTSIDE[:8]:
    print('   ', ch, p)
print('VERDICT:', 'self-contained' if (code == 0 or code is None) and not OUTSIDE else 'NOT self-contained')
