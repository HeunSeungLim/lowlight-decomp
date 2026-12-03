"""How the protocol choices reorder methods: ranks under the plain protocol (Table 1), under reference-mean
rectification, and under pooled-MSE aggregation, from the per-pair receipts in protocol_tables.json."""
import os, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "protocol_tables.json")))
rows = [dict(bench=k.split("/")[0], key=k, method=v["method"], plain=v["plain"], rect=v.get("rectification"), agg=v.get("aggregation"))
        for k, v in d["protocol"].items() if k != "LOL/cidnet_wperc"]      # the extra 8-bit checkpoint is not a Table 1 row
out = {}
for bench in ("LOL", "Sony"):
    R = [r for r in rows if r.get("bench") == bench and r.get("rect") is not None and r.get("plain") is not None]
    plain = {r["method"]: r["plain"] for r in R}
    rect = {r["method"]: r["plain"] + r["rect"] for r in R}
    pooled = {r["method"]: r["plain"] - r["agg"] for r in R if r.get("agg") is not None}
    def order(x): return sorted(x, key=lambda k: -x[k])
    def swaps(a, b):
        ks = [k for k in a if k in b]
        return sum(1 for u, v in itertools.combinations(ks, 2) if (a[u] - a[v]) * (b[u] - b[v]) < 0), len(ks) * (len(ks) - 1) // 2
    out[bench] = dict(n=len(R), plain_order=order(plain), rect_order=order(rect), pooled_order=order(pooled),
                      swaps_plain_vs_rect=swaps(plain, rect), swaps_plain_vs_pooled=swaps(plain, pooled),
                      plain={k: round(v, 3) for k, v in plain.items()}, rect={k: round(v, 3) for k, v in rect.items()},
                      pooled={k: round(v, 3) for k, v in pooled.items()})
    print(bench, "n", len(R))
    print("  plain :", [f"{k} {plain[k]:.2f}" for k in order(plain)])
    print("  rect  :", [f"{k} {rect[k]:.2f}" for k in order(rect)])
    print("  pooled:", [f"{k} {pooled[k]:.2f}" for k in order(pooled)])
    print("  swaps plain vs rect:", swaps(plain, rect), "| plain vs pooled:", swaps(plain, pooled))
json.dump(out, open(os.path.join(HERE, "rank_under_protocol.json"), "w"), indent=1)
