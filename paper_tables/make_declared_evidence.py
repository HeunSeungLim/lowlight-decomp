"""Bake the declared constants and quoted values the text prints from the receipts, so that no number is typed by hand."""
import json, os

P = os.path.dirname(os.path.abspath(__file__))
def _method_dir():
    for c in (os.environ.get("LLMETHOD"), os.path.join(P, "..", "method_260909"),
              ):
        if c and os.path.isdir(c): return c
    return os.path.join(P, "..", "method_260909")
def _method_dir_common(P):
    for c in (os.environ.get("LLMETHOD"),
              os.path.join(P, "..", "method_260909"),
              os.path.join(P, "..", "numbers", "method_260909"),
              ):
        if c and os.path.isdir(c): return c
    return os.path.join(P, "..", "method_260909")
M = _method_dir_common(P)

def _load(name):
    _roots = [P, M, os.environ.get("LOWLIGHT_EVIDENCE_ROOT", os.path.join(P, "..", "numbers")),
              os.path.join(P, "..", "repro")]
    for c in [os.path.join(r, name) for r in _roots if r]:
        if os.path.exists(c): return json.load(open(c))
    return None

AC = _load("analysis_constants.json")
FC = _load("fig_cmp2_numbers.json")
CR = _load("cross_rendition_source.json")
UC = _load("unresolved_cells.json")

mac = {}
if AC:
    mac["nNPthresh"] = f"{AC['np_instability_threshold']['value']}"
    mac["nCIlevel"] = f"{AC['confidence_level_pct']['value']}"
if CR and "value" in CR:
    mac["nCIDreported"] = f"{CR['value']:.3f}"
if FC:
    mac["nCALIBgain"] = f"{FC['calibration_gain']:.3f}"
if UC:
    cells = sorted(c["delta"] for c in UC["cells"])
    mac["nUnresLo"] = f"{cells[0]:.3f}"
    mac["nUnresHi"] = f"{cells[-1]:.3f}"

assert len(mac) >= 6, "declared constants not read: an empty file is not written"
out = "".join("\\newcommand{\\%s}{%s}\n" % (k, v) for k, v in sorted(mac.items()))
open(os.path.join(P, "numbers_declared.tex"), "w").write(out)
print("numbers_declared.tex: %d macros (%s)" % (len(mac), ", ".join(sorted(mac))))
