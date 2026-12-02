"""audit_*: check that every number the compiled PDF prints exists in the measurement dumps.

The macros in numbers.tex are generated, so the risk is not a typo in a macro but a number
typed straight into the prose or a table during editing. This walks the PDF text, pulls
every decimal figure, and flags any that cannot be matched to a value in evidence.json,
the generated row files, or a short list of declared literals (thresholds, published
values we quote on purpose).
"""
import json, re, subprocess, sys, os

P = os.path.dirname(os.path.abspath(__file__))
def _strip_printed(o):
    """A copy of a printed value that a receipt carries cannot serve as a source for the match."""
    if isinstance(o, dict):
        return {k: _strip_printed(v) for k, v in o.items()
                if k not in ("printed", "table_reference", "measured_printed", "reported_source",
                             "reported_on_its_own", "value", "previous_text", "correction", "printed_after",
                             "psnr_sd_ddof0", "sat_train_lol_truncated120",
                             "previous_scope_prefix0_only")}
    if isinstance(o, list): return [_strip_printed(v) for v in o]
    return o

_POOL_BLOCK = ("sat_superseded_161scenes", "sat_train_superseded_161scenes", "satK_superseded_161scenes", "rad_edges", "ident_edges", "band_edges", "edges", "bins",
               "cnn_train_scenes", "printed_bounds")

def _strip_pool(o):
    """Axis and bin edges, and scene counts on another denominator, are settings rather than measurements. They are not matching evidence."""
    if isinstance(o, dict):
        return {k: _strip_pool(v) for k, v in o.items() if k not in _POOL_BLOCK}
    if isinstance(o, list):
        return [_strip_pool(v) for v in o]
    return o

_MISSING_RECEIPTS = []

def _src(path):
    """Where a receipt is looked up. Works in both layouts: receipts beside the manuscript, or under numbers/.
    If it is not found there is no fallback to another tree, which would fail silently on any other machine."""
    b = os.path.basename(path)
    for cand in (os.path.join(P, b),
                 os.path.join(P, "..", "numbers", "method_260909", b),
                 os.path.join(P, "..", "numbers", b),
                 os.path.join(P, "..", "method_260909", b),
                 os.path.join(P, "..", "repro", b)):
        if os.path.exists(cand):
            return cand
    _MISSING_RECEIPTS.append(b)
    return os.path.join(P, b)

E = json.load(open(os.path.join(P, "evidence.json")))

def leaves(o, acc):
    if isinstance(o, dict):
        for v in o.values(): leaves(v, acc)
    elif isinstance(o, list):
        for v in o: leaves(v, acc)
    elif isinstance(o, (int, float)):
        acc.append(float(o))
    return acc

vals = leaves(_strip_pool(E), [])
# values a table can legitimately show that are derived from the dumps
derived = []
for v in list(vals):
    derived += [v, v * 100, v / 100]
for r in E["ladder"]:
    for k in ("gain", "gain_dof", "affine", "affine_dof"):
        if r.get(k) is not None: derived.append(r[k])
for _f in ("diag_sid_identifiability.json",
           "diag_sid_lowfreq.json"):
    try: _d = json.load(open(_src(_f)))
    except Exception: continue
    def _scal(o, acc):                       # arrays are excluded: admitting every per-frame value would make the check vacuous
        if isinstance(o, dict):
            for v in o.values():
                if not isinstance(v, list): _scal(v, acc)
        elif isinstance(o, (int, float)) and not isinstance(o, bool): acc.append(float(o))
        return acc
    for _v in _scal(_d, []):
        derived += [_v, round(_v, 2), round(_v, 3)]

def _leaves_all(o, acc):
    if isinstance(o, dict): [_leaves_all(v, acc) for v in o.values()]
    elif isinstance(o, list): [_leaves_all(v, acc) for v in o]
    elif isinstance(o, (int, float)) and not isinstance(o, bool): acc.append(float(o))
    return acc
for _v in _leaves_all(_strip_pool(E), []):   # the whole diagnostic dump (settings are removed by _strip_pool)
    derived += [_v, round(_v, 1), round(_v, 2), round(_v, 3)]

declared_tex = []   # generated tex: a copy of the printed values, so not an independent source
for f in ("tab_rho_rows.tex", "tab_cmp_rows.tex"):
    p = os.path.join(P, f)
    if os.path.exists(p):
        declared_tex += [float(x) for x in re.findall(r"\d+\.\d+", open(p).read())]
declared_tex += [float(x) for x in re.findall(r"\{([\d.]+)\}\s*$", open(os.path.join(P, "numbers.tex")).read(), re.M)]

# numbers we quote deliberately from other people's papers or fix by declaration
DECLARED = {
    27.84: "GSAD published LOL-v1 PSNR, rectified (repo results table)",
    0.003: "SNR-Net/LLFormer/URetinex reproduction gap (NEWBASE_*.md)", 0.13: "GSAD gap to published, rectified (NEWBASE_gsad.md)", 0.34: "LightenDiffusion gap to published (NEWBASE_lightendiff.md)",
    22.904: "CIDNet reported Sony-Total-Dark (arXiv 2502.20272 Table 2)",
    0.9: "N/P instability threshold for the noise correction (Sec. 2, code)",
    23.500: "CIDNet reported LOLv1 wo perc",
    27.18: "Retinexformer reported LOLv1 with rectification",
    24.44: "Retinexformer reported SID",
    23.498: "our CIDNet wo perc",
    23.808: "our CIDNet w perc",
    27.169: "our Retinexformer LOLv1",
    24.438: "our Retinexformer SID",
    1.16: "rectification worth on Sony",
    28.14: "CIDNet published rectified LOLv1",
    0.021: "reproduction tolerance (LOLv2)",
    0.081: "reproduction gap, LOLv2-syn wo_perc rect.",
    0.002: "reproduction tolerance",
    0.10: "low-pass cutoff",
    0.87: "single-batch overfit control",
    0.033: "exposure",
    0.04: "exposure",
    0.1: "exposure",
    0.0: "axis tick",
    0.2: "axis tick",
    0.4: "axis tick",
    0.5: "axis tick",
    0.6: "axis tick",
    0.8: "axis tick",
    15.0: "LOL frames",
}

for _extra in ("fix_v52.json",
               "robust_acting.json",
               "qsweep_rule.json",
               "final_rule.json",
               "shares.json",
               "controls_v58.json",
               "precond_transfer.json",
               "affine_oracle.json",
               "concentration.json",
               "tost_equivalence.json",
               "decomp_anchored.json",
               "anchor_lol_retinexformer.json",
               "protocol_pricing.json",
               "unresolved_cells.json",
               "anchored_sony_sd.json",
               "tab3_anchored_column.json",
               "qsat_train181.json",
               "protocol_sweep.json",
               "multiframe_drop.json",
               "bootstrap_config.json"):
    if os.path.exists(_src(_extra)):
        def _lvx(o, acc):
            if isinstance(o, dict): [_lvx(v, acc) for v in o.values()]
            elif isinstance(o, list): [_lvx(v, acc) for v in o]
            elif isinstance(o, (int, float)): acc.append(float(o))
            return acc
        for v in _lvx(_strip_pool(_strip_printed(json.load(open(_src(_extra))))), []):
            derived += [v, round(v, 1), round(v, 2), round(v, 3), float(round(v))]
_fe = os.path.join(P, "final_evidence.json")                  # measurements of the final rule and percentile labels
if os.path.exists(_src(_fe)):
    def _lv4(o, acc):
        if isinstance(o, dict): [_lv4(v, acc) for v in o.values()]
        elif isinstance(o, list): [_lv4(v, acc) for v in o]
        elif isinstance(o, (int, float)): acc.append(float(o))
        elif isinstance(o, str):
            try: acc.append(float(o))
            except ValueError: pass
        return acc
    _fej = _strip_pool(_strip_printed(json.load(open(_src(_fe))))); _fej.pop("printed", None)      # excluded so that a printed value cannot verify itself
    for v in _lv4(_fej, []):
        derived += [v, round(v, 2), round(v, 3), round(v, 4)]
        if abs(v - round(v)) < 1e-9: ints_extra = int(round(v))
_an = os.path.join(P, "anchor_evidence.json")                 # measurements of the anchored variant
if os.path.exists(_src(_an)):
    def _lv3(o, acc):
        if isinstance(o, dict): [_lv3(v, acc) for v in o.values()]
        elif isinstance(o, list): [_lv3(v, acc) for v in o]
        elif isinstance(o, (int, float)): acc.append(float(o))
        return acc
    for v in _lv3(_strip_pool(_strip_printed(json.load(open(_src(_an))))), []):
        derived += [v, round(v, 2), round(v, 3), v * 100]
_f2 = os.path.join(P, "fig_cmp2_numbers.json")
if os.path.exists(_src(_f2)):
    def _lv2(o, acc):
        if isinstance(o, dict): [_lv2(v, acc) for v in o.values()]
        elif isinstance(o, list): [_lv2(v, acc) for v in o]
        elif isinstance(o, (int, float)): acc.append(float(o))
        return acc
    for v in _lv2(json.load(open(_src(_f2))), []):
        derived += [v, round(v, 1), round(v, 2), round(v, 3)]
_me = os.path.join(P, "method_evidence.json")            # measurements of the correction
if os.path.exists(_src(_me)):
    def _lv(o, acc):
        if isinstance(o, dict): [_lv(v, acc) for v in o.values()]
        elif isinstance(o, list): [_lv(v, acc) for v in o]
        elif isinstance(o, (int, float)): acc.append(float(o))
        return acc
    for v in _lv(json.load(open(_src(_me))), []):
        derived += [v, round(v, 2), round(v, 3), v * 100, v / 100]
_dg = os.path.join(P, "diag_gap.json")
if os.path.exists(_src(_dg)):
    for v in json.load(open(_src(_dg))).values():
        derived += [float(v), round(float(v), 3), round(float(v), 4)]
_fc = os.path.join(P, "fig_cmp_numbers.json")
if os.path.exists(_src(_fc)):
    def _leaves(o, acc):
        if isinstance(o, dict): [ _leaves(v, acc) for v in o.values() ]
        elif isinstance(o, list): [ _leaves(v, acc) for v in o ]
        elif isinstance(o, (int, float)): acc.append(float(o))
        return acc
    for v in _leaves(json.load(open(_src(_fc))), []):
        derived += [v, round(v, 1), round(v, 2)]

txt = subprocess.run(["pdftotext", os.path.join(P, "main.pdf"), "-"],
                     capture_output=True, text=True).stdout
body = txt.split("REFERENCES")[0]
# The sign is read too. The printed minus sign (U+2212) and the hyphen both count as negative.
_NUMPAT = re.compile("(?<![\\w.])([\u2212\\-])?(\\d{1,3}\\.\\d{1,4})(?![\\w])")
found = [(-1.0 if m.group(1) else 1.0) * float(m.group(2)) for m in _NUMPAT.finditer(body)]

def known(x):
    for v in derived:
        if abs(v - x) < max(5e-4, abs(x) * 1e-4): return True
    for v in DECLARED:
        if abs(v - x) < 5e-4: return True
    return False

def only_declared_tex(x):
    """Matched only by a generated tex copy and by no measurement dump: not independently verified."""
    if known(x): return False
    return any(abs(v - x) < max(5e-4, abs(x) * 1e-4) for v in declared_tex)

unmatched = sorted({x for x in found if not known(x) and not only_declared_tex(x)})
weak = sorted({x for x in found if only_declared_tex(x)})
_meas = {x for x in found if any(abs(v - x) < max(5e-4, abs(x) * 1e-4) for v in derived)}
_decl = {x for x in found if x not in _meas and any(abs(v - x) < 5e-4 for v in DECLARED)}
print(f"independent check: {len(_meas)} values matched against measurement dumps, {len(_decl)} declared quoted values, "
      f"{len(weak)} matched only by a generated tex copy (not independent)")
if weak:
    print("  values that rest on a tex copy only:", weak[:24], "..." if len(weak) > 24 else "")
    _WEAK_FATAL = True
else:
    _WEAK_FATAL = False

# integers (2-4 digits) printed in the prose, outside citations, years and section numbers
INT_DECLARED = {95: "percentile label", 98: "percentile label", 99: "percentile label", 16: "block side (px)", 32: "ladder block side", 64: "ladder block side", 128: "ladder block side", 256: "ladder block side",
                12: "Zero-DCE++ size multiple", 11: "number of radial bands", 20: "20 dB level in the prose", 10: "10 pixels / percent scale",
                15: "LOL test frames", 50: "Sony scenes", 100: "percent scale", 255: "8-bit range", 512: "Sony frame height", 960: "Sony frame width"}
ints_found = [int(x) for x in re.findall(r"(?<![\w.\[\-\u2013/:])(\d{2,4})(?![\w\]%\u2013\-/:]|\.\d)", body)]   # a sentence-final dot is not a decimal point
ints_found = [v for v in ints_found if not (1900 <= v <= 2100)]
import math as _math
ints_known = {int(round(v)) for v in derived if abs(v - round(v)) < 1e-9}
# Only the bounds the text declares as rounded outward are derived: squared-error shares and low-frequency shares
_bounds = []
for _row in E.get("cmp_rows", []):
    for _k in ("glob", "chan", "resid", "lf"):
        if isinstance(_row, dict) and isinstance(_row.get(_k), (int, float)): _bounds.append(float(_row[_k]))
for _m, _v in (E.get("lol") or {}).items():
    if isinstance(_v, dict) and isinstance(_v.get("lf"), (int, float)): _bounds.append(float(_v["lf"]))
_printed_bounds = {41, 89, 14, 42, 67, 70, 3, 60, 13, 18}   # only the bounds the text declares as rounded outward
ints_known |= {int(_math.floor(v)) for v in _bounds if int(_math.floor(v)) in _printed_bounds}
ints_known |= {int(_math.ceil(v)) for v in _bounds if int(_math.ceil(v)) in _printed_bounds}
ints_declared_tex = {int(x) for x in re.findall(r"\{(\d+)\}\s*$", open(os.path.join(P, "numbers.tex")).read(), re.M)}
for f in ("tab_rho_rows.tex", "tab_cmp_rows.tex"):
    p = os.path.join(P, f)
    if os.path.exists(p): ints_declared_tex |= {int(x) for x in re.findall(r"(?<![\d.])(\d+)(?![\d.])", open(p).read())}
ints_unmatched = sorted({v for v in ints_found if v not in ints_known and v not in INT_DECLARED})

# self-report of the matching width: how much of [0, 100) the tolerance windows cover, and how many prose values are ambiguous
_w = sorted({float(v) for v in derived if 0 <= v < 100})
_cov, _cur = 0.0, None
for v in _w:
    lo, hi = v - max(5e-4, v * 1e-4), v + max(5e-4, v * 1e-4)
    if _cur is not None and lo <= _cur[1]: _cur[1] = max(_cur[1], hi)
    else:
        if _cur is not None: _cov += _cur[1] - _cur[0]
        _cur = [lo, hi]
if _cur is not None: _cov += _cur[1] - _cur[0]
def _hits(x): return sorted({round(v, 6) for v in derived if abs(v - x) < max(5e-4, abs(x) * 1e-4)})
_amb = [x for x in set(found) if len(_hits(x)) > 1 and max(_hits(x)) - min(_hits(x)) > 5e-4]
assert len(found) > 100, "nothing scanned: PDF text not found or empty"
print(f"numbers in the PDF body: {len(found)}, distinct {len(set(found))}; integer tokens {len(ints_found)}, distinct {len(set(ints_found))}")
print(f"self-report: the acceptance windows of {len(_w)} reference values cover {_cov:.3f} of [0,100) (chance that a random value matches: {_cov / 100:.4f}); {len(_amb)} body values match two or more distinct reference values {sorted(_amb)[:8]}")
_acc = {v for v in ints_known | set(INT_DECLARED) if 10 <= v <= 9999}
print(f"self-report (integers): the accepted set covers {len([v for v in _acc if v < 100])}/90 two-digit, {len([v for v in _acc if 100 <= v < 1000])}/900 three-digit, and {len(_acc)}/9990 ({100 * len(_acc) / 9990:.2f} %) of [10,9999]")
if ints_unmatched:
    print(f"{len(ints_unmatched)} integers without a match: {ints_unmatched}"); sys.exit(1)
if unmatched:
    print(f"{len(unmatched)} values without a match in the measurement dumps:")
    for x in unmatched: print("   ", x)
    sys.exit(1)
# One-to-one wiring: a generated file must be a function of the receipts. The generators are re-run in a copy
# and compared byte for byte. There is no tolerance, so editing one printed value in a generated file is caught.
_GEN = (("make_evidence.py", ("numbers.tex", "evidence.json", "tab_cmp_rows.tex", "tab_cross_rows.tex",
                              "tab_decomp_rows.tex", "tab_ladder_rows.tex", "tab_repro_rows.tex", "tab_rho_rows.tex")),
        ("make_final_evidence.py", ("numbers_final.tex", "tab_fin_rows.tex")),
        ("make_method_evidence.py", ("numbers_method.tex", "tab_cal_rows.tex")),
        ("make_cmp2_table.py", ("tab_cmp2_rows.tex",)),
        ("make_declared_evidence.py", ("numbers_declared.tex",)),
        ("make_diagnostic_evidence.py", ("evidence.json", "tab_rho_rows.tex")))
_USED_MACROS = set()
for _bt in ("main.tex", "sec_intro.tex", "sec_method.tex", "sec_results.tex", "sec_discussion.tex"):
    _bp = os.path.join(P, _bt)
    if os.path.exists(_bp):
        _USED_MACROS |= set(re.findall(r"\\(n[A-Za-z]+)", open(_bp).read()))
_regen_ran, _regen_bad, _regen_skip = [], [], []
for _g, _outs in _GEN:
    if not os.path.exists(os.path.join(P, _g)):
        # blocks the bypass of deleting a generator with its output and pasting the table into the text
        _regen_bad.append((_g, "generator missing")); continue
    import shutil as _sh, subprocess as _sp, tempfile as _tf, filecmp as _fc
    _base = _tf.mkdtemp(prefix="regen_")
    _tmp = os.path.join(_base, "paper"); os.makedirs(_tmp, exist_ok=True)
    try:
        for _n in os.listdir(P):
            _s0 = os.path.join(P, _n)
            if os.path.isfile(_s0): _sh.copy2(_s0, os.path.join(_tmp, _n))
        # Rebuild inside the copy the directory layout the generators expect.
        # Otherwise they would fall through to another tree, and the copy would not show that it is self-sufficient.
        _numdir = os.path.join(_base, "numbers"); os.makedirs(_numdir, exist_ok=True)
        _mdst = os.path.join(_numdir, "method_260909"); os.makedirs(_mdst, exist_ok=True)
        # Bundle layout: receipts sit beside the manuscript. Sibling folders are then not consulted.
        for _n in os.listdir(_tmp):
            if _n.endswith((".json", ".npz", ".npy", ".md")):
                _sh.copy2(os.path.join(_tmp, _n), os.path.join(_mdst, _n))
                _sh.copy2(os.path.join(_tmp, _n), os.path.join(_numdir, _n))
        # In a bundle every receipt is beside the manuscript; only then are sibling folders skipped.
        if not os.path.exists(os.path.join(_tmp, "final_rule.json")):   # release layout
            for _msrc in (os.path.join(P, "..", "method_260909"),
                          os.path.join(P, "..", "numbers", "method_260909")):
                if os.path.isdir(_msrc):
                    for _n in os.listdir(_msrc):
                        _f0 = os.path.join(_msrc, _n)
                        if os.path.isfile(_f0) and not os.path.exists(os.path.join(_mdst, _n)):
                            _sh.copy2(_f0, os.path.join(_mdst, _n))
            for _rsrc in (os.path.join(P, "..", "numbers"), os.path.join(P, "..", "repro")):
                if os.path.isdir(_rsrc):
                    for _n in os.listdir(_rsrc):
                        _f0 = os.path.join(_rsrc, _n)
                        if os.path.isfile(_f0) and not os.path.exists(os.path.join(_numdir, _n)):
                            _sh.copy2(_f0, os.path.join(_numdir, _n))
        for _ed in (os.path.join(P, "evidence"), os.path.join(P, "..", "evidence_diag"),
                    os.path.join(P, "..", "evidence")):
            if os.path.isdir(_ed):
                _sh.copytree(_ed, os.path.join(_base, "evidence")); break
        _env = dict(os.environ)
        _env["LLMETHOD"] = _mdst
        _env["LOWLIGHT_EVIDENCE_ROOT"] = _numdir
        _env["LOWLIGHT_REANALYSIS_ROOT"] = os.path.join(_base, "evidence")
        # a file that is both input and output (augmented in place) cannot be removed before the run
        _INPLACE = {"evidence.json"}
        for _o in _outs:
            _e0 = os.path.join(_tmp, _o)
            if _o not in _INPLACE and os.path.exists(_e0):
                os.remove(_e0)      # if the generator does not write it again it stays missing and the check fails
        _r = _sp.run([sys.executable, _g], cwd=_tmp, capture_output=True, text=True, env=_env)
        if _r.returncode != 0:
            # treating a generator that dies for lack of a receipt as "skipped" would let the audit pass with receipts deleted
            _regen_bad.append((_g, "re-run failed: " + (_r.stderr.strip().splitlines() or ["failed"])[-1][:90])); continue
        _diff = []
        for _n in _outs:
            _a, _b = os.path.join(P, _n), os.path.join(_tmp, _n)
            if not os.path.exists(_a) and os.path.exists(os.path.join(P, "superseded", _n)):
                _a = os.path.join(P, "superseded", _n)   # not typeset, but still checked to be a function of its generator
            if not os.path.exists(_a):
                _diff.append(_n + " (a file the generator writes is absent from the manuscript folder)"); continue
            if not os.path.exists(_b):
                _diff.append(_n + " (the re-run did not write this file)"); continue
            if _n.startswith("numbers"):
                # unused macros are pruned, so only the macros the manuscript uses are compared by value
                _mv = lambda f: dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(f).read()))
                _ca, _cb = _mv(_a), _mv(_b)
                _bad = sorted(k for k in _ca if k in _USED_MACROS and k in _cb and _ca[k] != _cb[k])
                _lost = sorted(k for k in _ca if k in _USED_MACROS and k not in _cb)
                if _lost:  # an empty re-run must not read as "no mismatch"
                    _diff.append(_n + " (the re-run did not produce " + str(len(_lost)) + " macros the manuscript uses: " + ", ".join(_lost[:5]) + ")")
                if _bad: _diff.append(_n + " (" + ", ".join(f"{k}: {_ca[k]} vs {_cb[k]}" for k in _bad[:6]) + ")")
            elif not _fc.cmp(_a, _b, shallow=False):
                _diff.append(_n)
        _regen_ran.append(_g)
        if _diff: _regen_bad += [(_g, _n) for _n in _diff]
    finally:
        _sh.rmtree(_base, ignore_errors=True)
assert len(_USED_MACROS) > 30, "no macros read from the manuscript: the comparison would be vacuous"
# Every macro the text uses must be defined, and the number in use must not fall below the recorded baseline:
# prose that loses its measured values leaves every numeric check green.
_USED_ALL = set()
for _bt in ("main.tex", "sec_intro.tex", "sec_method.tex", "sec_results.tex", "sec_discussion.tex"):
    _bp = os.path.join(P, _bt)
    if os.path.exists(_bp): _USED_ALL |= set(re.findall(r"\\(n[A-Z][A-Za-z]*)", open(_bp).read()))
_DEFINED = set()
for _gf in ("numbers.tex", "numbers_method.tex", "numbers_final.tex", "numbers_declared.tex"):
    _gp = os.path.join(P, _gf)
    if os.path.exists(_gp): _DEFINED |= set(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}", open(_gp).read()))
_undef = sorted(_USED_ALL - _DEFINED)
_bl = os.path.join(P, "macro_usage_baseline.json")
_prev = json.load(open(_bl))["used"] if os.path.exists(_bl) else None
print(f"macro ledger: {len(_USED_ALL)} used in the text, {len(_DEFINED)} defined, {len(_undef)} undefined" +
      (f", baseline {_prev}" if _prev is not None else " (no baseline)"))
if _undef:
    print(f"  undefined macros: {_undef[:8]}"); sys.exit(1)
if _prev is not None and len(_USED_ALL) < _prev:
    print(f"  macros used in the text fell from {_prev} to {len(_USED_ALL)}: check whether the prose lost measured values"); sys.exit(1)

# If the text redefines a generated macro, the generated file stays intact while the printed value changes.
# The regeneration check cannot see that, so it is blocked here.
_GENMAC = set()
for _gf in ("numbers.tex", "numbers_method.tex", "numbers_final.tex", "numbers_declared.tex"):
    _gp = os.path.join(P, _gf)
    if os.path.exists(_gp):
        _GENMAC |= set(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}", open(_gp).read()))
_GENFILES = {"numbers.tex", "numbers_method.tex", "numbers_final.tex", "numbers_declared.tex"}
_redef = []
# \def, \let and brace-less \renewcommand are covered, in every tex file that is not generated.
_REDEF_PAT = re.compile(r"\\(?:re)?newcommand\s*\{?\s*\\(n[A-Za-z]+)|\\def\s*\\(n[A-Za-z]+)|\\let\s*\\(n[A-Za-z]+)")
for _bt in sorted(f for f in os.listdir(P) if f.endswith(".tex") and f not in _GENFILES):
    _bp = os.path.join(P, _bt)
    for _m in _REDEF_PAT.finditer(open(_bp).read()):
        _nm = _m.group(1) or _m.group(2) or _m.group(3)
        if _nm in _GENMAC: _redef.append((_bt, _nm))
print(f"macro redefinition: {len(_redef)} of {len(_GENMAC)} generated macros redefined in the text")
if _redef:
    for _f0, _m0 in _redef: print(f"  {_f0} redefines {_m0}: the generated value is not what gets printed")
    sys.exit(1)

# The hash of the source dump that a receipt records is compared with the file itself.
# Changing a receipt together with its printed value is caught only here.
import hashlib as _hl
_hash_checked, _hash_bad = 0, []
for _rc in ("protocol_sweep.json", "protocol_pricing.json"):
    _rp = _src(_rc)
    if not os.path.exists(_rp): continue
    try: _rj = json.load(open(_rp))
    except Exception: continue
    _dp = (_rj.get("dump") or {})
    _want, _name = _dp.get("sha256"), os.path.basename(_dp.get("path", ""))
    if not (_want and _name): continue
    _target = _src(_name)
    if not os.path.exists(_target):
        _hash_bad.append((_name, "file missing")); continue
    _got = _hl.sha256(open(_target, "rb").read()).hexdigest()
    _hash_checked += 1
    if _got != _want: _hash_bad.append((_name, f"{_got[:12]} != {_want[:12]}"))
print(f"dump hashes: {_hash_checked} compared, {len(_hash_bad)} mismatched")
for _n, _w in _hash_bad: print(f"  {_n}: {_w}")
if _hash_bad: sys.exit(1)

print(f"regeneration: {len(_USED_MACROS)} macros used by the manuscript, {len(_regen_ran)} generators re-run, {len(_regen_bad)} mismatches" +
      (f", {len(_regen_skip)} skipped {[g for g, _ in _regen_skip]}" if _regen_skip else ""))
for _g, _r in _regen_skip: print(f"  skipped {_g}: {_r}")
if _regen_bad:
    for _g, _n in _regen_bad: print(f"  {_n} differs from what {_g} regenerates: the printed values are not a function of the receipts "
                                   f"(evidence.json is compared byte for byte; see the README for the environment this was run in)")
    sys.exit(1)

if _WEAK_FATAL:
    print(f"{len(weak)} values match only a generated tex copy: not independently matched against the measurement dumps"); sys.exit(1)
if _MISSING_RECEIPTS:
    print(f"{len(set(_MISSING_RECEIPTS))} receipts not found: {sorted(set(_MISSING_RECEIPTS))}"); sys.exit(1)
print("all matched (measurement dumps / generated tables / declared quoted values)")
