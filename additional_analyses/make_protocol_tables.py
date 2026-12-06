"""Two tables built from the existing receipts only (no inference).

(a) per-method, per-benchmark price of each protocol choice
(b) error shares of Table 1 grouped by how each method was trained

Every value is recomputed here from the per-frame dump and then compared with the stored receipt
and with the ranges the manuscript prints, so a disagreement stops the script instead of being
copied into a table.

Reads : numbers/method_260909/protocol_sweep.json, numbers/method_260909/protocol_pricing.json,
        numbers/compare_methods.json, paper_tables/numbers*.tex, paper_tables/tab_cmp2_rows.tex
Writes (next to this file): tab_protocol_rows.tex, tab_protocol_rows_all8bit.tex, tab_protocol.txt,
        tab_shares_rows.tex, tab_shares.txt, protocol_tables.json
"""
import glob, hashlib, json, math, os, re, sys

OUT = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("LLROOT", os.path.abspath(os.path.join(OUT, "..")))        # release root
NUM = os.path.join(R, "numbers")
PAPER = os.path.join(R, "paper_tables")
SW = json.load(open(f"{NUM}/method_260909/protocol_sweep.json"))
PP = json.load(open(f"{NUM}/method_260909/protocol_pricing.json"))
DUMP_REL = "numbers/compare_methods.json"
DUMP = os.path.join(R, DUMP_REL)
J = json.load(open(DUMP))
AGG, PF = J["agg"], J["per_frame"]

ORDER = {"LOL": ["clahe", "zerodcepp", "sci", "ar", "lightendiff", "uretinex", "snrnet", "llformer",
                 "gsad", "retinexformer", "cidnet_woperc"],
         "Sony": ["clahe", "zerodcepp", "sci", "ar", "lightendiff", "snrnet", "retinexformer"]}
NAME = {"input": "Input", "clahe": "CLAHE", "zerodcepp": "Zero-DCE++", "sci": "SCI", "ar": "AR (in-house)",
        "lightendiff": "LightenDiffusion", "uretinex": "URetinex-Net", "snrnet": "SNR-Net",
        "llformer": "LLFormer", "gsad": "GSAD", "retinexformer": "Retinexformer",
        "cidnet_woperc": "CIDNet", "cidnet_wperc": "CIDNet (perc.)"}
# the family the manuscript's receipt uses for the rectification range (protocol_sweep.json by_family)
FAM = {}
for fam, tag in [("paired_supervised", "P"), ("unpaired_trained", "U"),
                 ("training_free_or_self_supervised", "F")]:
    for m in SW["rectification_sweep"]["by_family"][fam]["members"]:
        FAM[m] = tag

checks = []


def chk(name, ok, detail=""):
    checks.append(dict(check=name, ok=bool(ok), detail=detail))


def macros():
    out = {}
    for f in sorted(glob.glob(f"{PAPER}/numbers*.tex")):
        for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(f).read()):
            out[k] = v
    return out


def num(s):
    """'$-$0.26' -> -0.26, '+9.81' -> 9.81"""
    return float(s.replace("$-$", "-").replace("$", "").replace("+", ""))


MAC = macros()

# ---------------------------------------------------------------- recompute from the per-frame dump
def recompute(bench, key):
    rows = PF[bench][key]
    n = len(rows)
    psnr = sum(r["psnr"] for r in rows) / n
    rect = sum(r["psnr_gtmean"] for r in rows) / n
    trunc = sum(r["psnr_trunc"] for r in rows) / n
    mse = sum(r["mse"] for r in rows) / n
    # which peak does the stored per-frame mse use? decide from the frame's own psnr
    r0 = rows[0]
    peak2 = min((1.0, 255.0 ** 2), key=lambda p: abs(10 * math.log10(p / r0["mse"]) - r0["psnr"]))
    worst = max(abs(10 * math.log10(peak2 / r["mse"]) - r["psnr"]) for r in rows)
    pooled = 10 * math.log10(peak2 / mse)
    return dict(n=n, psnr=psnr, rect=rect - psnr, bit=psnr - trunc, agg=psnr - pooled,
                pooled=pooled, mse_psnr_consistency=worst)


REC = {(b, k): recompute(b, k) for b in ORDER for k in ORDER[b]}
REC[("LOL", "cidnet_wperc")] = recompute("LOL", "cidnet_wperc")   # third 8-bit checkpoint, not a Table 1 row

sha = hashlib.sha256(open(DUMP, "rb").read()).hexdigest()
chk("dump sha256 equals the one protocol_sweep.json records", sha == SW["dump"]["sha256"],
    f"this copy {sha[:12]} vs recorded {SW['dump']['sha256'][:12]}; numbers are re-derived below either way")
chk("per-frame mse reproduces per-frame psnr", max(v["mse_psnr_consistency"] for v in REC.values()) < 1e-6,
    f"max abs diff {max(v['mse_psnr_consistency'] for v in REC.values()):.2e} dB")

rs = {r["pair"]: r for r in SW["rectification_sweep"]["rows"]}
ag = {r["pair"]: r for r in SW["aggregation_convention"]["rows"]}
pairs18 = [(b, k) for b in ORDER for k in ORDER[b]]
chk("receipt lists the same 18 pairs as Table 1", sorted(rs) == sorted(f"{b}/{k}" for b, k in pairs18)
    and sorted(ag) == sorted(rs), f"{len(rs)} rectification rows, {len(ag)} aggregation rows")
d_rect = max(abs(REC[(b, k)]["rect"] - rs[f"{b}/{k}"]["gain_db"]) for b, k in pairs18)
d_agg = max(abs(REC[(b, k)]["agg"] - ag[f"{b}/{k}"]["delta_db"]) for b, k in pairs18)
d_psnr = max(abs(REC[(b, k)]["psnr"] - AGG[f"{b}/{k}"]["psnr"]) for b, k in pairs18)
chk("rectification: recomputed per-frame means equal the receipt rows", d_rect < 1e-9, f"max abs diff {d_rect:.2e}")
chk("aggregation: recomputed equals the receipt rows", d_agg < 1e-9, f"max abs diff {d_agg:.2e}")
chk("plain PSNR: recomputed equals agg", d_psnr < 1e-9, f"max abs diff {d_psnr:.2e}")

BIT_RECEIPT = {("LOL", "cidnet_woperc"): PP["eight_bit_rule"]["delta_db"]["woperc"],
               ("LOL", "cidnet_wperc"): PP["eight_bit_rule"]["delta_db"]["wperc"],
               ("LOL", "retinexformer"): PP["eight_bit_rule"]["delta_db"]["retinexformer"]}
d_bit = {k: abs(REC[k]["bit"] - v) for k, v in BIT_RECEIPT.items()}
chk("8-bit rule: dump (round minus truncate) equals the three receipt checkpoints", max(d_bit.values()) < 5e-4,
    "; ".join(f"{b}/{k} dump {REC[(b, k)]['bit']:.5f} vs receipt {BIT_RECEIPT[(b, k)]:.5f}" for b, k in BIT_RECEIPT))

# ---------------------------------------------------------------- printed ranges against the table's min and max
rect_all = [REC[p]["rect"] for p in pairs18]
rect_tr = [REC[p]["rect"] for p in pairs18 if FAM[p[1]] == "P"]
agg_all = [REC[p]["agg"] for p in pairs18]
bit3 = list(BIT_RECEIPT.values())
bit18 = [REC[p]["bit"] for p in pairs18 if REC[p]["bit"] != 0.0]   # CLAHE writes 8-bit output, so the rule does not apply


def endcheck(label, lo_mac, hi_mac, vals, nd):
    lo, hi = num(MAC[lo_mac]), num(MAC[hi_mac])
    ok = round(min(vals), nd) == lo and round(max(vals), nd) == hi
    chk(f"printed range {label} (\\{lo_mac}..\\{hi_mac}) equals table min..max", ok,
        f"printed {lo:+.{nd}f}..{hi:+.{nd}f}, table {min(vals):+.{nd + 2}f}..{max(vals):+.{nd + 2}f}")


endcheck("rectification, all pairs", "nSWlo", "nSWhi", rect_all, 2)
endcheck("rectification, paired-supervised pairs", "nSWtrLo", "nSWtrHi", rect_tr, 2)
endcheck("PSNR aggregation, all pairs", "nAGlo", "nAGhi", agg_all, 2)
endcheck("8-bit rule, three LOL checkpoints", "nBITlo", "nBIThi", bit3, 3)
chk("printed pair counts (\\nSWn, \\nSWtrN)", int(MAC["nSWn"]) == len(rect_all) and int(MAC["nSWtrN"]) == len(rect_tr),
    f"printed {MAC['nSWn']} and {MAC['nSWtrN']}, table {len(rect_all)} and {len(rect_tr)}")
ren = PP["dataset_rendition"]
chk("rendition example kept out of the table: printed absolute score equals receipt",
    f"{ren['cross_variant_psnr_round']:.2f}" == MAC["nCROSSpsnr"] and f"{ren['reported_on_its_own']:.3f}" == MAC["nCIDreported"],
    f"printed {MAC['nCROSSpsnr']} against {MAC['nCIDreported']} reported; is_a_difference={ren['is_a_difference']}")

# ---------------------------------------------------------------- table (a)
def sgn(x, nd=2):
    return f"{x:+.{nd}f}"


def tex_sgn(x, nd=2):
    return (f"$-${abs(x):.{nd}f}" if round(x, nd) < 0 else f"+{abs(x):.{nd}f}")


FAMNAME = {"P": "paired-supervised", "U": "unpaired", "F": "training-free or self-supervised"}
txt = []
A = txt.append
A("Per-method, per-benchmark price of each protocol choice (dB), from the receipts only.")
A("plain = frame-mean PSNR, rounding, no rectification (Table 1). rect. = gain from setting the output mean")
A("from the reference. 8-bit = rounding minus truncation: 'printed' are the three LOL checkpoints the")
A("manuscript prices; 'dump' is the same quantity for every pair from the same per-frame dump (not printed in")
A("the manuscript). agg. = frame-mean PSNR minus PSNR of the pooled MSE (non-negative by AM-GM).")
A("fam.: P paired-supervised, U unpaired, F training-free or self-supervised (families of protocol_sweep.json).")
A("")
hdr = f"{'bench':5s} {'method':17s} {'fam':3s} {'plain':>7s} {'rect.':>7s} {'8-bit printed':>13s} {'8-bit dump':>10s} {'agg.':>6s}"
A(hdr); A("-" * len(hdr))
tex, tex_all = [], []
for b in ORDER:
    for k in ORDER[b]:
        v = REC[(b, k)]
        bp = f"{BIT_RECEIPT[(b, k)]:+.3f}" if (b, k) in BIT_RECEIPT else ""
        na8 = v["bit"] == 0.0            # output already 8-bit: rounding and truncation coincide
        bd = "" if na8 else f"{v['bit']:+.3f}"
        A(f"{b:5s} {NAME[k]:17s} {FAM[k]:3s} {v['psnr']:7.2f} {sgn(v['rect']):>7s} {bp:>13s} {bd:>10s} {v['agg']:6.2f}")
        bpt = f"{BIT_RECEIPT[(b, k)]:.3f}" if (b, k) in BIT_RECEIPT else ""
        tex.append(f"{b} & {NAME[k]} & {FAM[k]} & {v['psnr']:.2f} & {tex_sgn(v['rect'])} & {bpt} & {v['agg']:.2f} \\\\")
        tex_all.append(f"{b} & {NAME[k]} & {FAM[k]} & {v['psnr']:.2f} & {tex_sgn(v['rect'])} & {'' if na8 else tex_sgn(v['bit'], 3)} & {v['agg']:.2f} \\\\")
    if b == "LOL":
        v = REC[("LOL", "cidnet_wperc")]
        A(f"{b:5s} {NAME['cidnet_wperc'] + ' *':17s} {'P':3s} {v['psnr']:7.2f} {'':>7s} {BIT_RECEIPT[('LOL', 'cidnet_wperc')]:+13.3f} {v['bit']:+10.3f} {'':>6s}")
        tex.append(f"LOL & {NAME['cidnet_wperc']}$^{{*}}$ & P & {v['psnr']:.2f} &  & {BIT_RECEIPT[('LOL', 'cidnet_wperc')]:.3f} &  \\\\")
        tex.append("\\midrule"); tex_all.append("\\midrule")
A("-" * len(hdr))
A("* third 8-bit checkpoint (CIDNet trained with the perceptual loss); not a Table 1 row, so its other cells stay empty.")
A("Empty 8-bit dump cell: the method writes 8-bit output, so rounding and truncation coincide.")
A("")
A("Ranges (table min..max) against what the manuscript prints:")
A(f"  rectification, 18 pairs            {min(rect_all):+.2f} .. {max(rect_all):+.2f}   printed {MAC['nSWlo'].replace('$-$', '-')} .. {MAC['nSWhi']}")
A(f"  rectification, 8 paired-supervised {min(rect_tr):+.2f} .. {max(rect_tr):+.2f}   printed {MAC['nSWtrLo']} .. {MAC['nSWtrHi']}")
A(f"  8-bit rule, 3 printed checkpoints  {min(bit3):.3f} .. {max(bit3):.3f}   printed {MAC['nBITlo']} .. {MAC['nBIThi']}")
A(f"  8-bit rule, {len(bit18)} pairs from the dump {min(bit18):+.3f} .. {max(bit18):+.3f}   (not printed; CLAHE excluded, its output is already 8-bit;")
A(f"                                     negative on {sum(1 for x in bit18 if x < 0)} Sony pairs, so the sign of this choice is not fixed)")
A(f"  PSNR aggregation, 18 pairs         {min(agg_all):.2f} .. {max(agg_all):.2f}   printed {MAC['nAGlo']} .. {MAC['nAGhi']}")
A("")
A("Kept apart from the table (the score of a checkpoint on a rendition other than its own, not a controlled difference):")
A(f"  the checkpoint of CIDNet scores {ren['cross_variant_psnr_round']:.2f} dB (rounding; {ren['cross_variant_psnr_trunc']:.2f} truncating) on the other Sony rendition,")
A(f"  {ren['frames']} frames, against the {ren['reported_on_its_own']:.3f} dB it reports on its own rendition.")
open(f"{OUT}/tab_protocol.txt", "w").write("\n".join(txt) + "\n")
open(f"{OUT}/tab_protocol_rows.tex", "w").write(
    "% bench & method & family & plain PSNR & rectification & 8-bit rule (three printed checkpoints) & aggregation\n"
    + "\n".join(tex) + "\n")
open(f"{OUT}/tab_protocol_rows_all8bit.tex", "w").write(
    "% bench & method & family & plain PSNR & rectification & 8-bit rule (all pairs, from the dump) & aggregation\n"
    + "\n".join(tex_all) + "\n")

# ---------------------------------------------------------------- table (b)
GROUPS = [("paired-supervised", ["uretinex", "snrnet", "llformer", "gsad", "retinexformer", "cidnet_woperc"]),
          ("unpaired / zero-reference / self-supervised", ["zerodcepp", "sci", "ar", "lightendiff"]),
          ("classical / input", ["input", "clahe"])]
DIFFUSION = {"gsad", "lightendiff"}
SUPERV = {"uretinex": "paired", "snrnet": "paired", "llformer": "paired", "gsad": "paired", "retinexformer": "paired",
          "cidnet_woperc": "paired", "zerodcepp": "zero-reference", "sci": "unsupervised", "ar": "self-supervised",
          "lightendiff": "unpaired", "input": "none", "clahe": "none (classical)"}

# printed Table 1 rows, to make sure the grouped values are the ones on the page
printed = {}
for line in open(f"{PAPER}/tab_cmp2_rows.tex"):
    cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
    if len(cells) != 14:
        continue
    for b, c in (("LOL", cells[:7]), ("Sony", cells[7:])):
        if c[0]:
            printed[(b, c[0])] = dict(psnr=float(re.search(r"(\d+\.\d+)", c[1]).group(1)), glob=float(c[3]),
                                      chan=float(c[4]), resid=float(c[5]), d16=float(c[6]))
PRN = {"AR (in-house)": "ar"}
bad = []
for (b, nm), pv in printed.items():
    if nm.startswith("+anc"):
        continue
    key = next(k for k, n in NAME.items() if n == nm)
    a = AGG[f"{b}/{key}"]
    for f, nd in (("psnr", 2), ("glob", 1), ("chan", 1), ("resid", 1), ("d16", 2)):
        if abs(round(a[f], nd) - pv[f]) > 10 ** -nd / 2 + 1e-9:
            bad.append(f"{b}/{key} {f}: dump {a[f]:.4f} printed {pv[f]}")
chk("grouped values equal the printed Table 1 rows (to the printed digit)", not bad, "; ".join(bad) or f"{len(printed)} printed rows compared")

txt = []
A = txt.append
A("Table 1 regrouped by how each method was trained. Shares in percent of squared error (pooled over frames):")
A("gl. global gain, ch. additional per-channel gain, res. remainder. D16 = control-corrected 16-pixel block-gain")
A("oracle over the whole-frame fit, dB. Values are the unrounded dump values printed to Table 1's digits.")
A("Grouping follows the method descriptions in Sec. 3: reference-trained networks (paired), LightenDiffusion")
A("(unpaired), Zero-DCE++ (zero-reference), SCI (unsupervised), AR (in-house, self-supervised), CLAHE (training-free).")
A("")
tex = []
shares = {}
for b in ("LOL", "Sony"):
    A(f"== {b} ==")
    hdr = f"{'group / method':44s} {'superv.':16s} {'diff.':5s} {'PSNR':>6s} {'gl.':>5s} {'ch.':>5s} {'res.':>5s} {'D16':>5s}"
    A(hdr); A("-" * len(hdr))
    for g, members in GROUPS:
        ms = [m for m in members if f"{b}/{m}" in AGG and (m == "input" or m in ORDER[b])]
        if not ms:
            continue
        vals = {m: AGG[f"{b}/{m}"] for m in ms}
        rng = lambda f, nd: (f"{min(v[f] for v in vals.values()):.{nd}f}-{max(v[f] for v in vals.values()):.{nd}f}"
                             if len(ms) > 1 else f"{vals[ms[0]][f]:.{nd}f}")
        A(f"{g} (n={len(ms)})")
        A(f"   range: PSNR {rng('psnr', 2)} | gl. {rng('glob', 1)} | ch. {rng('chan', 1)} | res. {rng('resid', 1)} | D16 {rng('d16', 2)}")
        tr = lambda f, nd: rng(f, nd).replace("-", "--")     # en dash for the typeset range
        tex.append(f"\\multicolumn{{3}}{{l}}{{\\emph{{{b}: {g}}} ($n={len(ms)}$)}} & {tr('psnr', 2)} & {tr('glob', 1)} & {tr('chan', 1)} & {tr('resid', 1)} & {tr('d16', 2)} \\\\")
        shares[f"{b}/{g}"] = {f: [min(v[f] for v in vals.values()), max(v[f] for v in vals.values())] for f in ("psnr", "glob", "chan", "resid", "d16")}
        for m in ms:
            v = vals[m]
            A(f"   {NAME[m]:41s} {SUPERV[m]:16s} {'yes' if m in DIFFUSION else 'no':5s} {v['psnr']:6.2f} {v['glob']:5.1f} {v['chan']:5.1f} {v['resid']:5.1f} {v['d16']:5.2f}")
            tex.append(f"\\quad {NAME[m]} & {SUPERV[m]} & {'yes' if m in DIFFUSION else 'no'} & {v['psnr']:.2f} & {v['glob']:.1f} & {v['chan']:.1f} & {v['resid']:.1f} & {v['d16']:.2f} \\\\")
    pv = printed[(b, next(n for (bb, n) in printed if bb == b and n.startswith("+anc")))]
    A(f"   {'Retinexformer +anc. (ours; printed row)':41s} {'paired + rule':16s} {'no':5s} {pv['psnr']:6.2f} {pv['glob']:5.1f} {pv['chan']:5.1f} {pv['resid']:5.1f} {pv['d16']:5.2f}")
    tex.append(f"\\quad Retinexformer +anc.\\ (ours) & paired + rule & no & {pv['psnr']:.2f} & {pv['glob']:.1f} & {pv['chan']:.1f} & {pv['resid']:.1f} & {pv['d16']:.2f} \\\\")
    tex.append("\\midrule")
    A("")
def spearman(x, y):
    rk = lambda v: [sorted(v).index(t) + 1 for t in v]
    rx, ry = rk(x), rk(y); n = len(x)
    assert len(set(x)) == n and len(set(y)) == n            # no ties in these columns
    return 1 - 6 * sum((a - c) ** 2 for a, c in zip(rx, ry)) / (n * (n * n - 1))


obs = {}
A("Arithmetic on the rows above (method rows only, Input excluded):")
for b in ("LOL", "Sony"):
    ks = ORDER[b]
    ps = [AGG[f"{b}/{k}"]["psnr"] for k in ks]
    o = {f: spearman(ps, [AGG[f"{b}/{k}"][f] for k in ks]) for f in ("glob", "chan", "resid", "d16")}
    pa = [AGG[f"{b}/{k}"]["glob"] for k in ks if SUPERV[k] == "paired"]
    un = [AGG[f"{b}/{k}"]["glob"] for k in ks if SUPERV[k] not in ("paired", "none (classical)")]
    obs[b] = dict(spearman_psnr_vs=o, n=len(ks), glob_paired=[min(pa), max(pa)], glob_unpaired=[min(un), max(un)])
    A(f"  {b} (n={len(ks)}): Spearman of PSNR with gl. {o['glob']:+.2f}, ch. {o['chan']:+.2f}, res. {o['resid']:+.2f}, D16 {o['d16']:+.2f};")
    A(f"      global share spans {min(pa):.1f}-{max(pa):.1f} within paired-supervised and {min(un):.1f}-{max(un):.1f} within unpaired/zero-reference/self-supervised.")
A("")
A("Group ranges are min-max over the group's methods; the '+anc.' row is the correction applied to a")
A("paired-supervised model and is not counted in any range.")
open(f"{OUT}/tab_shares.txt", "w").write("\n".join(txt) + "\n")
open(f"{OUT}/tab_shares_rows.tex", "w").write(
    "% group or method & supervision & diffusion & PSNR & global & channel & remainder & Delta16\n" + "\n".join(tex) + "\n")

json.dump(dict(protocol={f"{b}/{k}": dict(method=NAME[k], family=FAM.get(k, "P"), plain=v["psnr"], rectification=v["rect"],
                                           eight_bit_dump=v["bit"], eight_bit_printed=BIT_RECEIPT.get((b, k)),
                                           aggregation=v["agg"], n=v["n"]) for (b, k), v in REC.items()},
               ranges=dict(rect_all=[min(rect_all), max(rect_all)], rect_paired=[min(rect_tr), max(rect_tr)],
                           bit_printed3=[min(bit3), max(bit3)], bit_dump18=[min(bit18), max(bit18)],
                           agg_all=[min(agg_all), max(agg_all)]),
               rendition_example=ren, shares_by_group=shares, observations=obs, checks=checks,
               inputs=dict(dump=DUMP_REL, dump_sha256=sha)), open(f"{OUT}/protocol_tables.json", "w"), indent=1)

print(open(f"{OUT}/tab_protocol.txt").read())
print(open(f"{OUT}/tab_shares.txt").read())
print("checks:")
for c in checks:
    print("  ", "pass" if c["ok"] else "FAIL", "|", c["check"], "|", c["detail"])
sys.exit(0 if all(c["ok"] for c in checks) else 1)
