"""Per-unit summary of the SMID / SDSD test frames. Descriptive; added after the results had been seen.

For every test unit (a scene of SMID, a folder of SDSD): the number of frames, whether its reference
saturates (Q_99.9 of the reference of its first frame >= 0.999, the flag smid_sdsd_analyze.py uses),
the mean 99.9th percentile of the output, the mean multiplier, the frames the rule changes, the mean
oracle global gain and the mean gain of the rule in dB. Per benchmark the units are also counted by
reference group.

Reads : stats_smid_sdsd/<benchmark>__test.npz
Writes: smid_sdsd_units.json (next to this file)
CPU, receipts only.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAT = os.path.join(HERE, "stats_smid_sdsd")
SAT_TH, I999, EPS = 0.999, 4, 1e-9          # as in smid_sdsd_analyze.py; index 4 of QL is the 99.9th percentile

out = {}
for bench in ("SMID", "SDSD_indoor", "SDSD_outdoor"):
    z = np.load(os.path.join(STAT, f"{bench}__test.npz"), allow_pickle=False)
    units = z["unit"].astype(str)
    gain = z["anc8"] - z["psnr8"]
    rows = []
    for n in sorted(set(units.tolist())):
        m = np.flatnonzero(units == n)
        rows.append(dict(unit=n, frames=int(len(m)), ref_q999=float(z["qg"][m[0], I999]),
                         ref_saturates=bool(z["qg"][m[0], I999] >= SAT_TH),
                         out_q999_mean=float(z["qy"][m, I999].mean()), p_mean=float(z["p"][m].mean()),
                         changed_frames=int((z["p"][m] > 1 + EPS).sum()), a_mean=float(z["a"][m].mean()),
                         gain_mean=float(gain[m].mean())))
    grp = {}
    for key, flag in (("ref_saturates", True), ("ref_does_not_saturate", False)):
        g = [r for r in rows if r["ref_saturates"] == flag]
        grp[key] = dict(units=len(g), frames=int(sum(r["frames"] for r in g)),
                        units_with_a_changed_frame=int(sum(r["changed_frames"] > 0 for r in g)),
                        units_with_negative_gain=int(sum(r["gain_mean"] < 0 for r in g)),
                        units_with_positive_gain=int(sum(r["gain_mean"] > 0 for r in g)),
                        mean_of_unit_gains=float(np.mean([r["gain_mean"] for r in g])) if g else None,
                        mean_of_unit_gains_changed_units=(float(np.mean([r["gain_mean"] for r in g if r["changed_frames"] > 0]))
                                                          if any(r["changed_frames"] > 0 for r in g) else None))
        if g:       # how far the group mean rests on its best unit
            best = max(g, key=lambda r: r["gain_mean"])
            rest = [r["gain_mean"] for r in g if r is not best]
            grp[key].update(best_unit=best["unit"], best_unit_gain=best["gain_mean"],
                            worst_unit_gain=min(r["gain_mean"] for r in g),
                            mean_of_unit_gains_without_best=float(np.mean(rest)) if rest else None)
    out[bench] = dict(units=len(rows), frames=int(len(gain)), groups=grp, rows=rows)
    print(bench, "units", len(rows), "frames", len(gain))
    for key, g in grp.items():
        print(f"   {key:22s} units {g['units']:3d} changed {g['units_with_a_changed_frame']:3d} negative {g['units_with_negative_gain']:3d} "
              f"positive {g['units_with_positive_gain']:3d} mean {g['mean_of_unit_gains']}")
json.dump(out, open(os.path.join(HERE, "smid_sdsd_units.json"), "w"), indent=1)
