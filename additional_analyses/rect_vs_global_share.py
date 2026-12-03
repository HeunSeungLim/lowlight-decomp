"""Does the decomposition explain which methods reference-mean rectification promotes?

For every Table 1 method (Input excluded), from the manuscript's own per-frame dump:
  rect gain  = frame-mean PSNR with the output mean set from the reference, minus the plain frame-mean PSNR
  gl. share  = share of squared error removed by the oracle global gain (Table 1, pooled over frames)
Reports the Spearman rank correlation of the two per benchmark, with and without the in-house model,
and the same for the top-five LOL methods.

Also compares the rectified score with the score after the oracle global gain (both 8-bit, frame mean):
their difference per method, and how many method pairs the two scores order differently.

Reads : numbers/compare_methods.json
Writes: rect_vs_global_share.json (next to this file)
CPU; reads JSON only.
"""
import json, os
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("LLROOT", os.path.abspath(os.path.join(HERE, "..")))        # release root
J = json.load(open(os.path.join(R, "numbers", "compare_methods.json")))
AGG, PF = J["agg"], J["per_frame"]
ORDER = {"LOL": ["clahe", "zerodcepp", "sci", "ar", "lightendiff", "uretinex", "snrnet", "llformer",
                 "gsad", "retinexformer", "cidnet_woperc"],
         "Sony": ["clahe", "zerodcepp", "sci", "ar", "lightendiff", "snrnet", "retinexformer"]}
out = {}
for b, keys in ORDER.items():
    rows = []
    for k in keys:
        fr = PF[b][k]
        plain = sum(r["psnr"] for r in fr) / len(fr)
        rect = sum(r["psnr_gtmean"] for r in fr) / len(fr)
        orac = sum(r["psnr_gainfix"] for r in fr) / len(fr)        # after the oracle global gain, clipped, 8-bit
        rows.append(dict(method=k, plain=plain, rect_gain=rect - plain, glob=AGG[f"{b}/{k}"]["glob"],
                         rect_psnr=rect, oracle_gain_psnr=orac, oracle_gain_gain=orac - plain,
                         rect_minus_oracle=rect - orac))
    def rho(sel):
        return float(spearmanr([r["glob"] for r in sel], [r["rect_gain"] for r in sel])[0])
    pub = [r for r in rows if r["method"] != "ar"]
    top5 = sorted(rows, key=lambda r: -r["plain"])[:5]
    import itertools
    def differ(sel):
        return sum(1 for u, v in itertools.combinations(sel, 2)
                   if (u["rect_psnr"] - v["rect_psnr"]) * (u["oracle_gain_psnr"] - v["oracle_gain_psnr"]) < 0)
    dall = [r["rect_minus_oracle"] for r in rows]
    out[b] = dict(n=len(rows), spearman_all=rho(rows), n_published=len(pub), spearman_published=rho(pub),
                  rect_minus_oracle_all=[min(dall), max(dall)],
                  rect_minus_oracle_top5=[min(r["rect_minus_oracle"] for r in top5), max(r["rect_minus_oracle"] for r in top5)],
                  rect_order=[r["method"] for r in sorted(rows, key=lambda r: -r["rect_psnr"])],
                  oracle_gain_order=[r["method"] for r in sorted(rows, key=lambda r: -r["oracle_gain_psnr"])],
                  pairs_ordered_differently=[differ(rows), len(rows) * (len(rows) - 1) // 2],
                  pairs_ordered_differently_published=[differ(pub), len(pub) * (len(pub) - 1) // 2],
                  spearman_rect_vs_oracle_psnr=float(spearmanr([r["rect_psnr"] for r in rows], [r["oracle_gain_psnr"] for r in rows])[0]),
                  top5=[dict(method=r["method"], plain=round(r["plain"], 3), glob=round(r["glob"], 2),
                             rect_gain=round(r["rect_gain"], 3)) for r in top5],
                  spearman_top5=rho(top5), rows=rows)
    print(f"{b}: n={len(rows)} Spearman(gl. share, rect gain) {out[b]['spearman_all']:+.3f} | "
          f"published only n={len(pub)} {out[b]['spearman_published']:+.3f} | top five {out[b]['spearman_top5']:+.3f}")
    for r in sorted(rows, key=lambda r: -r["plain"]):
        print(f"   {r['method']:16s} plain {r['plain']:6.2f}  gl. {r['glob']:5.1f}%  rect gain {r['rect_gain']:+6.2f}"
              f"  oracle-gain gain {r['oracle_gain_gain']:+6.2f}  rect - oracle {r['rect_minus_oracle']:+5.2f}")
    print(f"   rectified minus oracle-gain score: all {out[b]['rect_minus_oracle_all'][0]:+.2f} to {out[b]['rect_minus_oracle_all'][1]:+.2f} dB, "
          f"plain top five {out[b]['rect_minus_oracle_top5'][0]:+.2f} to {out[b]['rect_minus_oracle_top5'][1]:+.2f} dB; "
          f"pairs ordered differently {out[b]['pairs_ordered_differently']} (published only {out[b]['pairs_ordered_differently_published']})")
json.dump(out, open(os.path.join(HERE, "rect_vs_global_share.json"), "w"), indent=1)
