"""Robustness of the scene-level multiplier-versus-oracle correlation (Retinexformer, Sony).
Scene values are means of log p and log a* over the scene's frames; acting scenes have at least one changed frame."""
import os, json
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "multiplier_vs_oracle_all_frames.npz"), allow_pickle=False)
P, A, G = z["Sony__retinexformer__p"], z["Sony__retinexformer__a"], z["Sony__retinexformer__gain"]
S = np.array([str(i).split("_")[0] for i in z["Sony__ids"]])
lp, la = np.log(P), np.log(A)
act = np.abs(P - 1) > 1e-4
us = sorted(set(S.tolist()))
sp = np.array([lp[S == s].mean() for s in us]); sa = np.array([la[S == s].mean() for s in us])
sact = np.array([act[S == s].any() for s in us])
x, y, names = sp[sact], sa[sact], np.array(us)[sact]
pear = float(np.corrcoef(x, y)[0, 1]); sr = stats.spearmanr(x, y)
loo = sorted(((str(names[i]), float(np.corrcoef(np.delete(x, i), np.delete(y, i))[0, 1])) for i in range(len(x))), key=lambda t: t[1])
rng = np.random.default_rng(20261203); bp, bs = [], []
for _ in range(20000):
    i = rng.integers(0, len(x), len(x))
    if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
        bp.append(np.corrcoef(x[i], y[i])[0, 1]); bs.append(stats.spearmanr(x[i], y[i]).correlation)
sg = {s: float(G[S == s].sum()) for s in us}; best = max(sg, key=sg.get)
out = dict(n_scenes=len(us), acting_scenes=int(len(x)), pearson=pear, spearman=float(sr.correlation), spearman_p=float(sr.pvalue),
           direction_right=int((y > 0).sum()), base_rate_scenes=[int((sa > 0).sum()), len(sa)],
           loo_min_pearson=loo[0][1], loo_min_scene=loo[0][0], loo_max_pearson=loo[-1][1],
           boot95_pearson=[float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))],
           boot95_spearman=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           pooled_gain_db=float(G.mean()), best_scene=best, best_scene_share_of_summed_gain=sg[best] / float(G.sum()),
           frames_acting=int(act.sum()), frames_need_brighten=int((A > 1).sum()),
           frames_need_brighten_untouched=int(((A > 1) & ~act).sum()))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "scene_level_robustness.json"), "w"), indent=1)
