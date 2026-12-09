#!/usr/bin/env python3
"""Estimated CPU charge and energy per inference on the OnePlus Open, from the phone's vendor power profile.

  python3 tools/energy_estimate.py [--voltage 3.87] [--out reports/energy]

Method (an ESTIMATE, not a measurement):
  * The power profile (/odm/etc/power_profile/power_profile.xml, saved in
    reports/energy/oneplus_open_cph2551_odm_power_profile.xml) gives, per CPU cluster and clock step, the current one
    active core draws (cpu.core_power.clusterN, mA). Android's battery statistics use the same table.
  * Each head-to-head run (reports/h2h/*/summary.json) is 1 thread pinned to one core at the clock recorded in its
    plan (reference_cap_khz, which matches a profile step exactly). Charge per inference = I(cluster, clock) x latency;
    energy = charge x the battery's nominal voltage (--voltage, an assumption: the phone reports only the present
    voltage, not the nominal one).
  * Only the core's own current is counted: no DRAM, no other cores, no screen. On the same core and clock the
    runtimes' energy ratios therefore equal their latency ratios; what the estimate adds is the absolute scale and the
    comparison across cores.
Writes <out>/estimate.json and <out>/estimate.md.
"""
import argparse
import json
import math
import os
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILE = os.path.join(ROOT, "reports", "energy", "oneplus_open_cph2551_odm_power_profile.xml")
# h2h device tag -> (summary file, profile cluster, core name); EXTRA: older summaries of the same core and clock that
# hold runtimes the newer one did not re-run (the X3 re-run of 2026-11-13 timed Bitino and LCE only; TFLite is unchanged)
EXTRA = {"cph2551": ("reports/h2h/2026-11-12/summary.json", ("tflite_fp32", "tflite_int8"))}
CORES = {
    "cph2551": ("reports/h2h/2026-11-13/summary.json", 2, "Cortex-X3"),
    "oneplus-a715": ("reports/h2h/2026-11-19/summary.json", 1, "Cortex-A715"),
    "oneplus-a510": ("reports/h2h/2026-11-19/summary.json", 0, "Cortex-A510"),
}
RUNTIMES = {"bitino_all": "Bitino", "lce": "LCE 0.16", "tflite_fp32": "TFLite fp32", "tflite_int8": "TFLite int8"}


def profile():
    r = ET.parse(PROFILE).getroot()
    arr = {e.get("name"): [float(v.text) for v in e.findall("value")] for e in r if e.tag == "array"}
    return {c: dict(zip(arr[f"cpu.core_speeds.cluster{c}"], arr[f"cpu.core_power.cluster{c}"])) for c in range(3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voltage", type=float, default=3.87, help="battery nominal voltage (V), an assumption")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "energy"))
    a = ap.parse_args()
    prof = profile()
    rows, core_rows = [], []
    for tag, (summ, cluster, core) in CORES.items():
        d = json.load(open(os.path.join(ROOT, summ)))
        khz = None
        plan = d["plans"].get(tag, {})
        s = json.dumps(plan)
        i = s.find('"reference_cap_khz"')
        if i >= 0:
            khz = float(s[i:].split(":", 1)[1].split(",")[0].split("}")[0])
        ma = prof[cluster].get(khz)
        if ma is None:
            raise SystemExit(f"{tag}: clock {khz} kHz is not a step of cluster {cluster}")
        per_rt = {}
        rows_in = list(d["rows"])
        if tag in EXTRA:
            ef, rts = EXTRA[tag]
            e = json.load(open(os.path.join(ROOT, ef)))
            es = json.dumps(e["plans"].get(tag, {}))
            j = es.find('"reference_cap_khz"')
            if j < 0 or float(es[j:].split(":", 1)[1].split(",")[0].split("}")[0]) != khz:
                raise SystemExit(f"{tag}: {ef} was not run at {khz} kHz")
            rows_in += [r for r in e["rows"] if r["device"] == tag and r["runtime"] in rts]
        for r in rows_in:
            if r["device"] != tag or r["runtime"] not in RUNTIMES or r.get("n_ok", 0) == 0:
                continue
            ms = r["median_of_means_ms"]
            uah = ma * ms / 3600.0                      # mA x ms -> uAh (1 mAh = 3600 mA*s)
            mj = ma * ms * a.voltage / 1000.0           # mA x ms x V -> uJ / 1000 = mJ
            rows.append({"core": core, "model": r["model"], "runtime": r["runtime"], "latency_ms": ms,
                         "clock_khz": khz, "core_current_ma": ma, "charge_uah": uah, "energy_mj": mj})
            per_rt.setdefault(r["runtime"], {})[r["model"]] = mj
        common = set.intersection(*[set(v) for v in per_rt.values()]) if per_rt else set()
        for rt, v in per_rt.items():
            g = math.exp(sum(math.log(v[m]) for m in common) / len(common)) if common else None
            core_rows.append({"core": core, "runtime": rt, "models": len(common), "geomean_energy_mj": g,
                              "clock_khz": khz, "core_current_ma": ma})
    os.makedirs(a.out, exist_ok=True)
    json.dump({"method": __doc__.split("Writes")[0].strip(), "voltage_v_assumed": a.voltage, "rows": rows,
               "per_core": core_rows}, open(os.path.join(a.out, "estimate.json"), "w"), indent=1)
    L = ["# Estimated CPU energy per inference (OnePlus Open, 1 thread)", "",
         f"Power profile current of the pinned core at the recorded clock x measured latency; energy at an assumed "
         f"{a.voltage} V nominal battery voltage. Core current only (no DRAM, other cores or screen). Geometric mean "
         "over the models every runtime ran on that core.", "",
         "| core | clock (GHz) | core current (mA) | runtime | models | geomean energy (mJ) |", "|---|---:|---:|---|---:|---:|"]
    for c in core_rows:
        L.append(f"| {c['core']} | {c['clock_khz'] / 1e6:.3f} | {c['core_current_ma']:.0f} | {RUNTIMES[c['runtime']]} | "
                 f"{c['models']} | {c['geomean_energy_mj']:.1f} |")
    L += ["", "Per model (Bitino, mJ per inference):", "", "| model | " + " | ".join(v[2] for v in CORES.values()) + " |",
          "|---|" + "---:|" * len(CORES)]
    for m in sorted({r["model"] for r in rows}):
        vals = []
        for v in CORES.values():
            x = [r for r in rows if r["model"] == m and r["core"] == v[2] and r["runtime"] == "bitino_all"]
            vals.append(f"{x[0]['energy_mj']:.1f}" if x else "–")
        L.append(f"| {m} | " + " | ".join(vals) + " |")
    open(os.path.join(a.out, "estimate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
