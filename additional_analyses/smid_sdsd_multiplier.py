"""Prescribed multiplier against the oracle global gain on the SMID / SDSD test frames.
Descriptive; added after the results of smid_sdsd_analyze.py had been seen.

For each of the three pairs, on the test frames the rule changes (abs(p - 1) > 1e-4, the threshold of
multiplier_ratio_all.py): the Spearman rank correlation of log p with log a*, and the share of frames
with a* > 1 among the changed frames and among all test frames. The range of the rank correlation over
the pairs outside Sony of multiplier_ratio_all.json is repeated with these three pairs added.

Reads : stats_smid_sdsd/<benchmark>__test.npz, multiplier_ratio_all.json
Writes: smid_sdsd_multiplier.json (next to this file)
CPU, receipts only.
"""
import json, os
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
STAT = os.path.join(HERE, "stats_smid_sdsd")
EPS = 1e-4          # as in multiplier_ratio_all.py

rows = []
for bench in ("SMID", "SDSD_indoor", "SDSD_outdoor"):
    z = np.load(os.path.join(STAT, f"{bench}__test.npz"), allow_pickle=False)
    p, a = z["p"], z["a"]
    act = np.abs(p - 1) > EPS
    rows.append(dict(bench=bench, n=int(len(p)), changed=int(act.sum()), changed_frac=float(act.mean()),
                     spearman=float(spearmanr(np.log(p[act]), np.log(a[act]))[0]),
                     need_brighten_changed=float((a[act] > 1).mean()), need_brighten_all=float((a > 1).mean()),
                     p_below_one=int((p < 1 - EPS).sum())))
    r = rows[-1]
    print(f"{bench:13s} changed {r['changed']:5d}/{r['n']:<5d} Spearman {r['spearman']:+.3f}  "
          f"a*>1 among changed {100 * r['need_brighten_changed']:.1f}%  among all {100 * r['need_brighten_all']:.1f}%")
other = [x["spearman"] for x in json.load(open(os.path.join(HERE, "multiplier_ratio_all.json")))["rows"]
         if not x["pair"].startswith("Sony")]
both = other + [r["spearman"] for r in rows]
out = dict(eps=EPS, rows=rows,
           outside_sony=dict(pairs=len(other), spearman_range=[min(other), max(other)]),
           outside_sony_with_these=dict(pairs=len(both), spearman_range=[min(both), max(both)]))
print("pairs outside Sony:", out["outside_sony"], "| with these three:", out["outside_sony_with_these"])
json.dump(out, open(os.path.join(HERE, "smid_sdsd_multiplier.json"), "w"), indent=1)
