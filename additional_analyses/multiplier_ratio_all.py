"""The prescribed multiplier p against the oracle global gain a*, frame by frame,
for all 18 model-benchmark pairs (10 of the manuscript, 6 on LOL-v2, 2 further on LOL-v1).

Per pair, on the frames the rule changes (p > 1):
  - over-correction rate: share of frames with p > a*
  - median of p / a*
  - share of frames with a* > 1 (the rule can only brighten) and that share over all frames
  - Spearman rank correlation of log p with log a*
Reads per-frame values (multiplier_vs_oracle_all_frames.npz, newbench_anchor.json) and, for the two LOL-v1
pairs, the float outputs under $LLNEW through newbench_anchor.py; CPU.
"""
import os, json
import numpy as np
from scipy.stats import spearmanr

import newbench_anchor as N

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 1e-4          # same acting threshold as multiplier_vs_oracle_all.py (148 Sony Retinexformer frames, as in the manuscript)


def summarise(name, p, a, gain, trained_on_bench):
    p, a, gain = map(np.asarray, (p, a, gain))
    act = p > 1 + EPS
    r = dict(pair=name, n=int(len(p)), acting=int(act.sum()), acting_frac=float(act.mean()),
             gain_db=float(gain.mean()), trained_on_benchmark=bool(trained_on_bench))
    if act.sum() >= 5:
        pa = p[act] / a[act]
        r.update(over_rate=float((pa > 1).mean()), median_p_over_a=float(np.median(pa)),
                 need_brighten_acting=float((a[act] > 1).mean()), need_brighten_all=float((a > 1).mean()),
                 spearman=float(spearmanr(np.log(p[act]), np.log(a[act]))[0]) if np.ptp(p[act]) > 0 else None)
    return r


def main():
    rows = []
    z = np.load(os.path.join(HERE, "multiplier_vs_oracle_all_frames.npz"), allow_pickle=False)
    trained = {("Sony", "retinexformer"), ("Sony", "snrnet"), ("LOL", "snrnet"), ("LOL", "llformer"), ("LOL", "gsad"),
               ("LOL", "uretinex")}
    for bench, models in (("Sony", ("retinexformer", "snrnet", "lightendiff", "zerodcepp")),
                          ("LOL", ("zerodcepp", "snrnet", "llformer", "gsad", "lightendiff", "uretinex"))):
        for m in models:
            rows.append(summarise(f"{bench}/{m}", z[f"{bench}__{m}__p"], z[f"{bench}__{m}__a"], z[f"{bench}__{m}__gain"],
                                  (bench, m) in trained))
    res = json.load(open(os.path.join(HERE, "newbench_anchor.json")))
    for key, fr in res["frames"].items():
        rows.append(summarise(key.replace("|", "/"), [q["p"] for q in fr], [q["a"] for q in fr], [q["gain"] for q in fr],
                              "Zero-DCE" not in key))
    for model, d in (("Retinexformer", "rf_LOLv1__LOLv1_test"), ("CIDNet", "cid_LOLv1__LOLv1_test")):
        fr = N.analyse_dir(f"{N.NEW}/{d}", N.GT["LOLv1"][1])
        rows.append(summarise(f"LOLv1/{model}", [q["p"] for q in fr], [q["a"] for q in fr], [q["gain"] for q in fr], True))
    print(f"{'pair':28s} {'act/n':>9s} {'over%':>6s} {'med p/a':>8s} {'a>1 act%':>9s} {'a>1 all%':>9s} {'rho':>6s} {'gain':>7s}")
    for r in rows:
        print(f"{r['pair']:28s} {r['acting']:4d}/{r['n']:<4d} {r['over_rate']*100:6.1f} {r['median_p_over_a']:8.3f} "
              f"{r['need_brighten_acting']*100:9.1f} {r['need_brighten_all']*100:9.1f} {r['spearman']:+6.2f} {r['gain_db']:+7.3f}")
    sony = [r for r in rows if r["pair"].startswith("Sony")]
    other = [r for r in rows if not r["pair"].startswith("Sony")]
    summ = dict(
        sony_over_rate={r["pair"]: r["over_rate"] for r in sony},
        other_over_rate_range=[min(r["over_rate"] for r in other), max(r["over_rate"] for r in other)],
        other_pairs_majority_over=int(sum(r["over_rate"] > 0.5 for r in other)), other_pairs=len(other),
        sony_median_ratio={r["pair"]: r["median_p_over_a"] for r in sony},
        other_median_ratio_range=[min(r["median_p_over_a"] for r in other), max(r["median_p_over_a"] for r in other)],
        sony_spearman_range=[min(r["spearman"] for r in sony), max(r["spearman"] for r in sony)],
        other_spearman_range=[min(r["spearman"] for r in other), max(r["spearman"] for r in other)])
    print(json.dumps(summ, indent=1))
    json.dump(dict(rows=rows, summary=summ), open(os.path.join(HERE, "multiplier_ratio_all.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
