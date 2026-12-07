"""Store the Kentucky networks that carry both pumps and PRVs, give every junction a demand, and run normal days.

These networks sit OUTSIDE the network pin (scripts.common.NETWORKS). They are stored data that nothing in the
training stack loads.

Source: ../salhab_netmatch. Its published WDSRD files (data/raw/<net>.inp, checked against its SHA256SUMS) and
its customer record (results/deposit/customers_{addresses,structures}.csv.gz: every served address and building,
attached to a model junction). Six of the 24 files carry at least one pump and one PRV: ky6, ky9, ky10, ky11,
ky12, ky15.

Demand follows salhab_tunable's rule (outputs/law_final/final/demand_rule/v2/alloc_rule.py), applied to
netmatch's attachment. The file's total T is kept:
- A share FL of T is losses, spread by half the length of the pipes meeting at each junction. Every junction on a
  pipe therefore gets a demand.
- The rest goes to the served customers attached to each junction, estimated in physical units and scaled
  together. A served address is a home at 70 US gal/person/day x 2.31 people. A served non-residential building
  draws its footprint times the EPA median water-use intensity of its type.
- The file's single diurnal pattern stays on every junction, so only the [JUNCTIONS] demand column changes.

Normal days: DAYS x 24 h, demand-driven as the files declare, under each file's own pattern, controls and
hydraulic step, with the published and the assigned demand. Pressure is scored at the junctions serving an
address against Kentucky's service rule (807 KAR 5:066, 30-150 psig), as
salhab_netmatch/scripts/check_hydraulics.py scores it.

Writes:
- data/pump_prv_networks/<net>/{<net>_published.inp, <net>.inp, demand.csv}
- data/pump_prv_networks/normal_days.{json,md}

    python scripts/data/build_pump_prv_networks.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import shutil
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import wntr

from scripts.common import epanet_scratch_prefix

warnings.filterwarnings("ignore", message="Not all curves were used")
NETMATCH = ROOT.parent / "salhab_netmatch"
RAW, DEP = NETMATCH / "data" / "raw", NETMATCH / "results" / "deposit"
OUT = ROOT / "data" / "pump_prv_networks"
EXPECTED = ("ky6", "ky9", "ky10", "ky11", "ky12", "ky15")   # the pump+PRV files among all 24 raw files
DAYS = 7

# ---- the demand rule's constants, copied from salhab_tunable/.../demand_rule/v2/alloc_rule.py ------------------
GAL = 3.785411784                        # L per US gallon
FT2_M2 = 0.09290304                      # m2 per ft2 (netmatch converted SQFEET to m2)
HOME_LS = 70.0 * 2.31 * GAL / 86400.0    # USGS Circular 1441 KY domestic 70 gal/person/day x 2.31 people per address
FL = 0.15                                # losses' share of T (DEFAULTS fL)
GPM_PER_LS = 60.0 / GAL
# EPA ENERGY STAR / WaterSense, U.S. Water Use Intensity by Property Type, June 2023, median gal/ft2/yr
EPA_MEDIAN = {"office": 14.48, "retail": 5.24, "warehouse": 3.43, "k12": 10.84, "college": 13.40, "medical": 23.40,
              "hospital": 55.71, "hotel": 52.02, "fire": 28.90, "senior": 56.41, "multifamily": 45.15, "none": 0.0}
ROW = {("Commercial", "Retail Trade"): "retail", ("Commercial", "Professional/Technical Services"): "office",
       ("Commercial", "Personal and Repair Services"): "retail", ("Commercial", "Wholesale Trade"): "warehouse",
       ("Commercial", "Entertainment and Recreation"): "office", ("Commercial", "Medical Office/Clinic"): "medical",
       ("Commercial", "Hospital"): "hospital", ("Commercial", "Parking"): "none",
       ("Commercial", "Veterinary/Pet "): "medical", ("Commercial", "Veterinary/Pet"): "medical",
       ("Commercial", "Theaters"): "office", ("Commercial", "Banks"): "office",
       ("Assembly", "Religious"): "retail", ("Assembly", "Community Center"): "office",
       ("Assembly", "Indoor Arena"): "office",
       ("Education", "Pre-K - 12 Schools"): "k12", ("Education", "Other Educational Buildings"): "k12",
       ("Education", "Colleges/Universities"): "college",
       ("Government", "General Services"): "office", ("Government", "Emergency Response"): "fire",
       ("Government", "Non-Civilian Structures"): "office",
       ("Residential", "Temporary Lodging"): "hotel", ("Residential", "Nursing Home"): "senior",
       ("Residential", "Institutional Dormitory"): "multifamily"}
for _p in ("Light", "Construction", "Food/Drugs/Chemicals", "Metals/Minerals Processing", "Heavy", "High Technology"):
    ROW[("Industrial", _p)] = "warehouse"
for _p in ("Ground", "Aviation", "Marine", "Rail", "Energy Control Monitoring"):
    ROW[("Utility and Misc", _p)] = "warehouse"

# ---- the normal-day score, as salhab_netmatch/scripts/check_hydraulics.py --------------------------------------
KPA_PER_M, PSI_KPA = 9.80665, 6.894757
BAND_M = (30 * PSI_KPA / KPA_PER_M, 150 * PSI_KPA / KPA_PER_M)   # 807 KAR 5:066 Section 5(1): 21.09-105.46 m
IN_BAND_MIN = 0.98        # netmatch's break between the files that hold the band at time zero and the rest
TANK_DRIFT_MAX = 0.05     # a repeatable day: each tank ends the last day within 5 % of its range of where it began it
FLOW_EPS = 1e-6           # m3/s; a pump or valve below it passes no water


def select_networks() -> list[str]:
    nets = []
    for p in sorted(RAW.glob("ky*.inp"), key=lambda p: int(p.stem[2:])):
        wn = wntr.network.WaterNetworkModel(str(p))
        if wn.num_pumps and any(wn.get_link(v).valve_type == "PRV" for v in wn.valve_name_list):
            nets.append(p.stem)
    assert tuple(nets) == EXPECTED, f"pump+PRV networks changed: {nets}"
    return nets


def copy_published(net: str) -> tuple[Path, str]:
    sums = {}
    for line in (RAW / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            parts = line.split()
            sums[parts[-1].lstrip("*")] = parts[0]
    dst = OUT / net / f"{net}_published.inp"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RAW / f"{net}.inp", dst)
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    assert h == sums[f"{net}.inp"], f"{net}: copy does not match netmatch's SHA256SUMS"
    return dst, h


def customers(nets) -> tuple[dict, Counter, Counter]:
    """Physical load (L/s) and counts of the served customers attached to each (net, junction)."""
    load, addr, bld = defaultdict(float), Counter(), Counter()
    with gzip.open(DEP / "customers_addresses.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["net"] in nets and r["served"] == "true":
                k = (r["net"], r["junction_id"])
                load[k] += HOME_LS
                addr[k] += 1
    with gzip.open(DEP / "customers_structures.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["net"] not in nets or r["served"] != "true":
                continue
            key = (r["occ_cls"], r["prim_occ"])
            if key not in ROW:                      # homes count through their addresses, as in the rule
                if r["occ_cls"] in ("Residential", "Agriculture", "Unclassified", ""):
                    continue
                raise SystemExit(f"{r['net']}: no EPA row for {key}")
            k = (r["net"], r["junction_id"])
            load[k] += float(r["footprint_m2"] or 0.0) / FT2_M2 * EPA_MEDIAN[ROW[key]] * GAL / (365.0 * 86400.0)
            bld[k] += 1
    return load, addr, bld


def assign(net: str, wn, load) -> dict:
    J = list(wn.junction_name_list)
    idx = {j: i for i, j in enumerate(J)}
    base = np.array([sum(d.base_value for d in wn.get_node(j).demand_timeseries_list) for j in J]) * 1e3   # L/s
    T = float(base.sum())
    q = np.zeros(len(J))
    for (n, j), v in load.items():
        if n == net:
            if j not in idx:
                raise SystemExit(f"{net}: a customer attaches to {j}, which is not a junction of the file")
            q[idx[j]] += v
    cl = np.zeros(len(J))
    for _, p in wn.pipes():
        for end in (p.start_node_name, p.end_node_name):
            if end in idx:
                cl[idx[end]] += p.length / 2.0
    cust = (1.0 - FL) * T * q / q.sum()
    loss = FL * T * cl / cl.sum()
    new = cust + loss
    assert (new > 0).all(), f"{net}: {[J[i] for i in np.where(new <= 0)[0]]} still have no demand"
    assert abs(new.sum() / T - 1.0) < 1e-12, f"{net}: total {new.sum()} is not T {T}"
    return dict(J=J, base=base, new=new, cust=cust, loss=loss, cl=cl, T=T, q=q)


def write_assigned(src: Path, dst: Path, gpm: dict) -> None:
    """The file with only the [JUNCTIONS] demand column rewritten; every other byte is kept."""
    lines = src.read_bytes().decode("latin-1").splitlines(keepends=True)
    section, seen, out = None, set(), []
    for line in lines:
        s = line.strip()
        if s.startswith("["):
            section = s.upper()
        elif section == "[JUNCTIONS]" and s and not s.startswith(";"):
            body, _, comment = line.partition(";")
            tok = body.split()
            if tok[0] in gpm:
                eol = line[len(line.rstrip("\r\n")):]
                tok = tok + [""] * (3 - len(tok))
                tok[2] = f"{gpm[tok[0]]:.8g}"
                line = " " + "\t".join(f"{t:<12}" for t in tok).rstrip() + "\t;" + comment.rstrip("\r\n") + eol
                seen.add(tok[0])
        out.append(line)
    assert seen == set(gpm), f"{dst.name}: {len(set(gpm) - seen)} junctions not found in [JUNCTIONS]"
    dst.write_bytes("".join(out).encode("latin-1"))
    a, b = lines, dst.read_bytes().decode("latin-1").splitlines(keepends=True)
    assert len(a) == len(b)
    section = None
    for x, y in zip(a, b):                      # nothing outside [JUNCTIONS] moved
        if x.strip().startswith("["):
            section = x.strip().upper()
        assert x == y or section == "[JUNCTIONS]", f"{dst.name}: a line outside [JUNCTIONS] changed: {x!r}"


def simulate(inp: Path, days: int):
    wn = wntr.network.WaterNetworkModel(str(inp))
    t = wn.options.time
    t.duration, t.report_timestep, t.report_start = days * 86400, 3600, 0
    prefix = epanet_scratch_prefix(f"normal_{inp.stem}")
    try:
        res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=prefix, version=2.2)
        rpt = Path(prefix + ".rpt").read_text(errors="replace")
    finally:
        for ext in (".inp", ".rpt", ".bin"):
            Path(prefix + ext).unlink(missing_ok=True)
    return wn, res, rpt


def warnings_of(rpt: str) -> dict:
    """EPANET's hydraulic warnings by kind, with link and node ids dropped."""
    kinds = Counter()
    for m in re.finditer(r"WARNING:\s*(.+?)\s+at\s+\d+:\d\d:\d\d\s+hrs", rpt):
        kinds[re.sub(r"\b(Pump|Valve|Link|Node)\s+\S+", r"\1", m.group(1))] += 1
    return dict(sorted(kinds.items()))


def score(wn, res, rpt, served: list[str], days: int) -> dict:
    P, Q = res.node["pressure"], res.link["flowrate"]
    missing = set(served) - set(P.columns)
    assert not missing, f"{len(missing)} served junctions missing from the run"
    t = P.index.to_numpy()
    S = P[served].to_numpy()
    real = [j for j in wn.junction_name_list if wn.get_node(j).elevation != 0.0]    # elevation-0 placeholders read nothing
    per_day = []
    for d in range(days):
        rows = (t >= d * 86400) & (t < (d + 1) * 86400)
        A = S[rows]
        per_day.append(dict(
            in_band=round(float(np.mean((A >= BAND_M[0]) & (A <= BAND_M[1]))), 4),
            below=round(float(np.mean(A < BAND_M[0])), 4), above=round(float(np.mean(A > BAND_M[1])), 4),
            negative_junctions=int((A.min(axis=0) < 0).sum()),
            min_m=round(float(A.min()), 2), median_m=round(float(np.median(A)), 2),
            min_any_real_junction_m=round(float(P.loc[rows, real].to_numpy().min()), 2)))
    tanks = {}
    for name, tk in wn.tanks():
        L = P[name].to_numpy()
        span = tk.max_level - tk.min_level
        at = [float(L[np.argmin(np.abs(t - d * 86400))]) for d in range(days + 1)]
        tanks[name] = dict(
            start_m=round(at[0], 3), end_of_day_m=[round(x, 3) for x in at[1:]],
            emptied_days=[d + 1 for d in range(days) if (L[(t >= d * 86400) & (t <= (d + 1) * 86400)] <= tk.min_level + 0.01).any()],
            filled_days=[d + 1 for d in range(days) if (L[(t >= d * 86400) & (t <= (d + 1) * 86400)] >= tk.max_level - 0.01).any()],
            last_day_drift=round((at[-1] - at[-2]) / span, 4) if span > 0 else 0.0)
    def hours_flowing(names, signed):
        return {n: [int(((Q[n].to_numpy() if signed else np.abs(Q[n].to_numpy()))[(t >= d * 86400) & (t < (d + 1) * 86400)] > FLOW_EPS).sum())
                    for d in range(days)] for n in names}
    pumps = hours_flowing(wn.pump_name_list, signed=True)
    prvs = hours_flowing([v for v in wn.valve_name_list if wn.get_link(v).valve_type == "PRV"], signed=False)
    w = warnings_of(rpt)
    solver_ok = not any(k for k in w if "unbalanced" in k.lower() or "disconnected" in k.lower())
    pressure_ok = all(d["in_band"] >= IN_BAND_MIN and d["negative_junctions"] == 0 for d in per_day)
    tanks_ok = all(not v["emptied_days"] and abs(v["last_day_drift"]) <= TANK_DRIFT_MAX for v in tanks.values())
    return dict(
        verdict=dict(normal=solver_ok and pressure_ok and tanks_ok, solver_ok=solver_ok,
                     pressure_ok=pressure_ok, tanks_ok=tanks_ok),
        warnings=w, served_junctions=len(served), per_day=per_day, tanks=tanks,
        pumps_never_flowing=[n for n, h in pumps.items() if not any(h)],
        prvs_never_flowing=[n for n, h in prvs.items() if not any(h)],
        pump_hours_per_day=pumps, prv_hours_per_day=prvs)


def served_junctions(net: str) -> list[str]:
    with open(DEP / "junction_customers.csv", newline="", encoding="utf-8") as fh:
        return sorted(r["junction_id"] for r in csv.DictReader(fh) if r["net"] == net and int(r["addresses"]) > 0)


def report_md(report: dict) -> str:
    L = ["# Pump + PRV networks: nodal demand and normal days",
         "",
         "Written by `scripts/data/build_pump_prv_networks.py` (its docstring states the rule). "
         f"{DAYS} days per run; pressure at the junctions serving an address against Kentucky's 30-150 psig "
         f"({BAND_M[0]:.2f}-{BAND_M[1]:.2f} m). `normal` = no unbalanced or disconnected solve, "
         f">= {IN_BAND_MIN:.0%} of served junction-hours in the band on every day with none negative, "
         f"and no tank emptied, each tank ending the last day within {TANK_DRIFT_MAX:.0%} of its range of its start.",
         "",
         "| network | demand | T, L/s | zero-demand junctions | served in band, worst day | negative served junctions | "
         "tanks emptied | worst last-day tank drift | pumps never on | warnings | normal |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for net, r in report.items():
        for k in ("published", "assigned"):
            s = r[k]
            drift = max((abs(v["last_day_drift"]) for v in s["tanks"].values()), default=0.0)
            L.append(f"| {net} | {k} | {r['demand']['T_ls']:.2f} | {r['demand'][f'zero_{k}']} | "
                     f"{min(d['in_band'] for d in s['per_day']):.3f} | "
                     f"{max(d['negative_junctions'] for d in s['per_day'])} | "
                     f"{sum(1 for v in s['tanks'].values() if v['emptied_days'])} of {len(s['tanks'])} | "
                     f"{drift:.1%} | {len(s['pumps_never_flowing'])} of {len(s['pump_hours_per_day'])} | "
                     f"{sum(s['warnings'].values())} | {'yes' if s['verdict']['normal'] else 'NO'} |")
    return "\n".join(L) + "\n"


def main() -> None:
    nets = select_networks()
    load, addr, bld = customers(nets)
    report = {}
    for net in nets:
        pub, h = copy_published(net)
        wn = wntr.network.WaterNetworkModel(str(pub))
        a = assign(net, wn, load)
        dst = OUT / net / f"{net}.inp"
        write_assigned(pub, dst, {j: v * GPM_PER_LS for j, v in zip(a["J"], a["new"])})
        back = wntr.network.WaterNetworkModel(str(dst))
        got = np.array([sum(d.base_value for d in back.get_node(j).demand_timeseries_list) for j in a["J"]]) * 1e3
        assert np.allclose(got, a["new"], rtol=1e-6, atol=0.0), f"{net}: the written demands do not read back"
        with open(OUT / net / "demand.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["junction_id", "published_lps", "assigned_lps", "customers_lps", "losses_lps",
                        "served_addresses", "served_buildings", "half_pipe_length_m"])
            for i, j in enumerate(a["J"]):
                w.writerow([j, f"{a['base'][i]:.6g}", f"{a['new'][i]:.6g}", f"{a['cust'][i]:.6g}",
                            f"{a['loss'][i]:.6g}", addr[(net, j)], bld[(net, j)], f"{a['cl'][i]:.2f}"])
        served = served_junctions(net)
        runs = {k: score(*simulate(p, DAYS), served, DAYS) for k, p in (("published", pub), ("assigned", dst))}
        report[net] = dict(
            sha256_published=h,
            demand=dict(T_ls=round(a["T"], 4), junctions=len(a["J"]), zero_published=int((a["base"] <= 0).sum()),
                        zero_assigned=int((a["new"] <= 0).sum()), losses_share=FL,
                        served_addresses=sum(v for (n, _), v in addr.items() if n == net),
                        served_buildings_with_epa_row=sum(v for (n, _), v in bld.items() if n == net),
                        junctions_with_customers=int((a["q"] > 0).sum()),
                        largest_junction_ls=round(float(a["new"].max()), 4)),
            **runs)
        v = {k: runs[k]["verdict"]["normal"] for k in runs}
        print(f"{net}: T {a['T']:.2f} L/s, zero-demand {report[net]['demand']['zero_published']} -> 0; "
              f"normal published={v['published']} assigned={v['assigned']}")
    (OUT / "normal_days.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (OUT / "normal_days.md").write_text(report_md(report), encoding="utf-8")
    print(f"wrote {OUT / 'normal_days.md'}")


if __name__ == "__main__":
    main()
