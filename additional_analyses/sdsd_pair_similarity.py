"""Are the SDSD test folders X and X_2 the same content? Thumbnail correlation of the first reference frame
of each test folder with its `_2` partner, against the same correlation between folders of different names.
Descriptive; added after the results of smid_sdsd_analyze.py had been seen.

Reads : $LLDATA/lowlight_model/data/SDSD/{indoor_static_np,outdoor_static_np}/GT (README of this folder)
Writes: sdsd_pair_similarity.json (next to this file)
usage: python3 -I sdsd_pair_similarity.py
"""
import glob, itertools, json, os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.environ.get("LLROOT", os.path.abspath(os.path.join(HERE, "..")))      # release root


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(RELEASE, p)


ROOT = _from_root(os.environ.get("LLDATA", "data")) + "/lowlight_model/data/SDSD"
OUT = os.path.join(HERE, "sdsd_pair_similarity.json")
SETS = {"SDSD_indoor": ("indoor_static_np", ["pair1", "pair4", "pair9", "pair11", "pair19", "pair21"]),
        "SDSD_outdoor": ("outdoor_static_np", ["MVI_0898", "MVI_0906", "MVI_0928", "MVI_0975", "MVI_0997", "MVI_1001",
                                               "MVI_1003", "MVI_1026", "MVI_1030", "MVI_1032"])}


def thumb(sub, name):
    f = sorted(glob.glob(f"{ROOT}/{sub}/GT/{name}/*"))[0]
    a = np.load(f, allow_pickle=False)
    return cv2.resize(a, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float64).mean(2).ravel()


res = {}
for bench, (sub, names) in SETS.items():
    t = {n: thumb(sub, n) for n in names}; t2 = {n: thumb(sub, n + "_2") for n in names}
    pair = {n: float(np.corrcoef(t[n], t2[n])[0, 1]) for n in names}
    ctrl = [float(np.corrcoef(t[x], t[y])[0, 1]) for x, y in itertools.combinations(names, 2)]
    res[bench] = dict(pairs=pair, pair_min=min(pair.values()), pair_median=float(np.median(list(pair.values()))),
                      pair_max=max(pair.values()), control_n=len(ctrl), control_median=float(np.median(ctrl)),
                      control_max=max(ctrl))
    print(bench, {k: round(v, 3) for k, v in res[bench].items() if k != "pairs"})
json.dump(res, open(OUT, "w"), indent=1)
