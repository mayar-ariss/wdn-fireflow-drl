"""Paired statistics over a rescue_gate run: survival, band, return.

rescue_gate stores per-scenario records for every arm measured in ONE env, so the
arms are paired by construction rather than joined after the fact. This turns
those records into the table a paper can defend.

WHAT IT REPORTS AND WHY EACH ONE IS HERE.

  survival        exact two-sided McNemar over DISCORDANT pairs. The floor on an
                  all-one-way result with k discordants is 2 * 2^-k, so k=5 can
                  only ever reach p=0.0625: a non-significant row with every pair
                  pointing one way is UNDERPOWERED, not negative, and is labelled
                  as such rather than reported as a null.
  band_full       band compliance over the full horizon, post-collapse steps
                  scored zero. This is the statistic a controller moves by
                  preventing a collapse.
  return          mean with a 95 % interval, the MEDIAN beside it, and the sign
                  test under BOTH tie conventions with the tie fraction. A warm-
                  started policy reproduces its reference exactly on some
                  scenarios, and at a high tie fraction the two conventions can
                  disagree on direction, so neither is reported alone.

    python scripts/analysis/gate_stats.py <rescue_gate --json-out file> --ref 0.0
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial tail at p=0.5, by summing outcomes at most as likely."""
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) for i in range(n + 1)]
    # exact integer comparison: a float threshold drops the observed outcome from n = 59 up
    return min(1.0, sum(v for v in pk if v <= pk[k]) / sum(pk))


def mcnemar(a_surv, b_surv):
    """Exact McNemar on survival. Returns (b_only, a_only, p, floor_at_this_k)."""
    n01 = sum(1 for x, y in zip(a_surv, b_surv) if x and not y)   # arm survives, ref dies
    n10 = sum(1 for x, y in zip(a_surv, b_surv) if y and not x)   # ref survives, arm dies
    k = n01 + n10
    p = _binom_two_sided(min(n01, n10), k) if k else 1.0
    floor = min(1.0, 2.0 * (2.0 ** -k)) if k else 1.0
    return n01, n10, p, floor


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json", help="a rescue_gate --json-out file")
    ap.add_argument("--ref", default="0.0", help="arm key used as the paired reference")
    ap.add_argument("--tiers", action="store_true", help="also split by severity tier")
    a = ap.parse_args()

    doc = json.loads(Path(a.json).read_text(encoding="utf-8"))
    recs = doc["per_scenario"]
    keys = [k for k in recs[0] if k != "id" and isinstance(recs[0][k], dict)]
    if a.ref not in keys:
        raise SystemExit(f"reference {a.ref!r} not among {keys}")

    ref = a.ref
    n = len(recs)
    print(f"n = {n} scenarios, paired against {ref!r}")
    print()
    hdr = (f"{'arm':>24}{'surv':>10}{'band_full':>11}{'dBand':>8}"
           f"{'return':>9}{'dRet':>8}{'95% CI':>18}{'med':>8}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    rows = {}
    for k in keys:
        sv = [r[k]["survives"] for r in recs]
        bf = np.array([r[k]["band_full"] for r in recs])
        rt = np.array([r[k]["return"] for r in recs])
        d = rt - np.array([r[ref]["return"] for r in recs])
        db = bf.mean() - np.mean([r[ref]["band_full"] for r in recs])
        se = d.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
        ci = f"[{d.mean()-1.96*se:+7.2f},{d.mean()+1.96*se:+7.2f}]"
        print(f"{k:>24}{sum(sv):>7}/{n:<3}{bf.mean():>11.4f}{db:>+8.4f}"
              f"{rt.mean():>9.1f}{d.mean():>+8.1f}{ci:>18}{np.median(d):>+8.2f}")
        rows[k] = (sv, bf, rt, d)
    print()
    print(f"  {'arm':>24}{'W':>6}{'T':>6}{'L':>6}{'tie%':>7}"
          f"{'p(ties=loss)':>14}{'p(excl ties)':>14}{'direction':>11}")
    for k in keys:
        if k == ref:
            continue
        d = rows[k][3]
        w = int((d > 0).sum()); t = int((d == 0).sum()); l = int((d < 0).sum())
        p_tl = _binom_two_sided(min(w, t + l), n)
        p_ex = _binom_two_sided(min(w, l), w + l) if (w + l) else 1.0
        direction = "FOR" if w > l else ("AGAINST" if l > w else "tied")
        print(f"  {k:>22}{w:>6}{t:>6}{l:>6}{100*t/n:>6.1f}%"
              f"{p_tl:>14.3g}{p_ex:>14.3g}{direction:>11}")
    print()
    print(f"  {'arm':>24}{'rescues':>9}{'harms':>7}{'McNemar p':>12}{'floor':>9}  verdict")
    for k in keys:
        if k == ref:
            continue
        n01, n10, p, floor = mcnemar(rows[k][0], rows[ref][0])
        if p <= 0.05:
            v = "significant"
        elif n10 == 0 and n01 > 0 and floor > 0.05:
            v = f"UNDERPOWERED (k={n01+n10}, floor {floor:.3g})"
        else:
            v = "not significant"
        print(f"  {k:>22}{n01:>9}{n10:>7}{p:>12.3g}{floor:>9.3g}  {v}")

    if a.tiers and "tier" in recs[0]:
        print()
        for k in keys:
            if k == ref:
                continue
            print(f"  {k} by tier:")
            for tv in sorted({r.get("tier") for r in recs}):
                idx = [i for i, r in enumerate(recs) if r.get("tier") == tv]
                d = rows[k][3][idx]
                print(f"    tier {tv}: n={len(idx):>4} dRet {d.mean():+8.2f} "
                      f"med {np.median(d):+7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
