#!/usr/bin/env python3
"""Per-layer binary convolution micro-benchmark, daBNN vs Bitino, on one pinned phone core (daBNN paper, Fig. 4 style).

  python3 tools/layer_bench.py run --serial e3698ea7 --tag oneplus-x3 --cpu 7 --abi arm64 --out reports/layers/<date>
  python3 tools/layer_bench.py report --in reports/layers/<date> --md reports/layers/<date>/summary.md

The layers are the ones daBNN's own benchmark registers (benchmark/benchmark.cpp: BM_bnn_bconv_3x3_{64,128,256,
256_s2,512}): a 3x3 binary convolution on an input that is already padded, C_in = C_out, output fp32.
  daBNN : its google-benchmark binary (dabnn_benchmark, the build of scripts/h2h_dabnn.sh), one benchmark per run
          (--benchmark_filter), mean time per iteration (gbench real_time). Input pre-packed bits, raw popcount output.
  Bitino: runtime/tools/bitino_microbench (--op bconv --pad valid, same shape), 1 thread, mean of --iterations after
          --warmup. Input fp32 (so the time includes packing it to bits), output fp32 after the per-channel affine
          epilogue: Bitino does strictly more work per layer than daBNN's kernel.
Both run under build/h2h/h2h_run (affinity set before exec, placement sampled every 25 ms; a run that left the core is
repeated, up to 3 attempts), under the device lock /tmp/bitino-device-<serial>.lock, and every round waits for
thermal status 0 and the pinned policy at the reference cap (tools/h2h_bench.PinnedGate). --repeats rounds; within a
round the two runtimes run back to back per layer, in an order rotated from round to round. Report: median of rounds.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h2h_bench as hb  # noqa: E402

ROOT = hb.ROOT if hasattr(hb, "ROOT") else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = "/data/local/tmp/layer_bench"
hb.DEV = DEV
WORK = os.path.join(ROOT, ".cache", "dabnn-h2h")
# name -> (padded input H=W, C, stride); output = (H - 3) / stride + 1
LAYERS = {"3x3_64": (58, 64, 1), "3x3_128": (30, 128, 1), "3x3_256": (16, 256, 1), "3x3_256_s2": (16, 256, 2),
          "3x3_512": (9, 512, 1)}
RUNTIMES = ["dabnn", "bitino"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def bins(abi):
    sub = "arm64" if abi == "arm64" else "armv7"
    return {"dabnn_benchmark": os.path.join(WORK, f"build-{sub}/benchmark/dabnn_benchmark"),
            "bitino_microbench": os.path.join(ROOT, f"build/android-{sub}/bitino_microbench"),
            "h2h_run": os.path.join(ROOT, f"build/h2h/h2h_run_{sub}")}


def setup(abi):
    hb.sh(f"mkdir -p {DEV}/bin", check=True)
    out = {}
    for name, src in bins(abi).items():
        h = sha(src)
        have = hb.sh(f"sha256sum {DEV}/bin/{name} 2>/dev/null").stdout.split()
        if not have or have[0] != h:
            hb.adb("push", src, f"{DEV}/bin/{name}")
            hb.sh(f"chmod 755 {DEV}/bin/{name}")
        out[name] = {"local": src, "sha256": h}
    return out


def cmd_for(rt, layer, a):
    h, c, s = LAYERS[layer]
    if rt == "dabnn":
        return (f"{DEV}/bin/dabnn_benchmark --benchmark_filter='^BM_bnn_bconv_{layer}$' --benchmark_format=json "
                f"--benchmark_min_time={a.min_time}")
    return (f"{DEV}/bin/bitino_microbench --op bconv --h {h} --w {h} --ic {c} --oc {c} --k 3 --stride {s} "
            f"--pad valid --threads 1 --warmup {a.warmup} --iterations {a.iterations}")


def run_one(rt, layer, a):
    cmd = f"{DEV}/bin/h2h_run --cpus {a.cpu} -- " + cmd_for(rt, layer, a)
    p = hb.sh(cmd, timeout=600)
    text = p.stdout + p.stderr
    rec = {"runtime": rt, "layer": layer, "cmd": cmd, "exit": p.returncode,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    m = re.search(r"H2H_RUN (\{.*\})", text)
    rec["launcher"] = json.loads(m.group(1)) if m else None
    if rt == "dabnn":
        m = re.search(r"^\{.*^\}", p.stdout, re.S | re.M)
        if m:
            j = json.loads(m.group(0))
            b = [x for x in j["benchmarks"] if x.get("run_type", "iteration") == "iteration"][0]
            sc = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}[b.get("time_unit", "ns")]
            rec["timing"] = {"mean_ms": b["real_time"] * sc, "cpu_ms": b["cpu_time"] * sc, "n": int(b["iterations"])}
            rec["gbench_context"] = j.get("context")
    else:
        m = re.search(r"^(\{\"op\".*\})$", p.stdout, re.M)
        if m:
            j = json.loads(m.group(1))
            rec["timing"] = {"mean_ms": j["mean_ms"], "median_ms": j["median_ms"], "min_ms": j["min_ms"],
                             "n": a.iterations}
            rec["bitino"] = {"kernel": j.get("kernel"), "cpu": j.get("cpu")}
    la = rec["launcher"] or {}
    hist = la.get("cpu_hist") or {}
    rec["placement_ok"] = bool(hist) and set(hist) == {a.cpu} and la.get("allowed_mismatch_samples", 0) == 0
    rec["ok"] = p.returncode == 0 and "timing" in rec and rec["placement_ok"]
    rec["stdout_tail"] = [l for l in text.strip().splitlines() if not l.startswith("{")][-4:]
    return rec


def cmd_run(a):
    os.environ["ANDROID_SERIAL"] = a.serial
    import benchmark as bm  # freq_caps()

    raw = os.path.join(a.out, a.tag, "raw")
    os.makedirs(raw, exist_ok=True)
    with hb.DeviceLock(a.serial):
        pushed = setup(a.abi)
        info = hb.device_info(a.cpu)
    caps0 = bm.freq_caps()
    ppath = os.path.join(a.out, a.tag, "plan.json")
    old = json.load(open(ppath)) if os.path.exists(ppath) else {}
    ref = a.ref_cap_khz or old.get("reference_cap_khz") or caps0["policies"][hb.policy_of(caps0, a.cpu)][0]
    plan = {"tag": a.tag, "serial": a.serial, "cpu": a.cpu, "abi": a.abi, "device": info, "binaries": pushed,
            "layers": LAYERS, "warmup": a.warmup, "iterations": a.iterations, "dabnn_min_time_s": a.min_time,
            "repeats": a.repeats, "reference_cap_khz": ref, "caps_at_start": caps0,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gate_rule": hb.PinnedGate.RULE}
    if old and {k: v["sha256"] for k, v in old["binaries"].items()} != {k: v["sha256"] for k, v in pushed.items()}:
        raise SystemExit(f"{ppath}: binaries differ from this invocation")
    json.dump(plan, open(ppath, "w"), indent=1)
    gate = hb.PinnedGate(bm, a.cpu, ref, a.throttle_max)
    fails = 0
    for rep in range(a.repeats):
        if all(os.path.exists(os.path.join(raw, f"{l}__{r}__r{rep}.json")) for l in LAYERS for r in RUNTIMES):
            continue
        g = gate.wait()
        with hb.DeviceLock(a.serial) as lk:
            before = bm.freq_caps()
            recs = []
            for li, layer in enumerate(LAYERS):
                k = (rep + li) % len(RUNTIMES)
                for oi, rt in enumerate(RUNTIMES[k:] + RUNTIMES[:k]):
                    for att in range(3):
                        rec = run_one(rt, layer, a)
                        rec["attempt"] = att
                        if rec["ok"]:
                            break
                    rec["order_in_pair"] = oi
                    recs.append(rec)
            after = bm.freq_caps()
        thr = not gate.ok(before) or not gate.ok(after)
        for rec in recs:
            rec["round"] = {"repeat": rep, "gate": g, "caps_before": before, "caps_after": after, "throttled": thr,
                            "lock_wait_s": round(lk.waited, 1)}
            json.dump(rec, open(os.path.join(raw, f"{rec['layer']}__{rec['runtime']}__r{rep}.json"), "w"), indent=1)
            fails += 0 if rec["ok"] else 1
        line = " ".join(f"{r['layer']}:{r['runtime'][0]}={r['timing']['mean_ms']:.3f}" if r["ok"] else
                        f"{r['layer']}:{r['runtime']}=FAIL" for r in recs)
        print(f"[{a.tag} cpu{a.cpu} r{rep}] {line}" + (" THROTTLED" if thr else ""), flush=True)
    plan["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    plan["caps_at_end"] = bm.freq_caps()
    json.dump(plan, open(ppath, "w"), indent=1)
    return 1 if fails else 0


def cmd_report(a):
    rows, tags = [], sorted(d for d in os.listdir(a.indir) if os.path.isdir(os.path.join(a.indir, d, "raw")))
    out = {"tags": {}, "rows": []}
    for t in tags:
        plan = json.load(open(os.path.join(a.indir, t, "plan.json")))
        recs = [json.load(open(f)) for f in glob.glob(os.path.join(a.indir, t, "raw", "*.json"))]
        use = [r for r in recs if r["ok"] and not r["round"]["throttled"]]
        out["tags"][t] = {"device": plan["device"], "cpu": plan["cpu"], "abi": plan["abi"],
                          "reference_cap_khz": plan["reference_cap_khz"], "runs": len(recs), "used": len(use),
                          "throttled_rounds": len({r["round"]["repeat"] for r in recs if r["round"]["throttled"]})}
        for layer, (h, c, s) in LAYERS.items():
            o = (h - 3) // s + 1
            macs = o * o * c * 9 * c
            row = {"tag": t, "layer": layer, "in": f"{h}x{h}x{c}", "out": f"{o}x{o}x{c}", "stride": s, "macs": macs}
            for rt in RUNTIMES:
                v = [r["timing"]["mean_ms"] for r in use if r["layer"] == layer and r["runtime"] == rt]
                row[rt] = {"median_ms": statistics.median(v) if v else None, "rounds": len(v),
                           "gmacs": macs / (statistics.median(v) * 1e6) if v else None}
                if rt == "bitino":
                    ks = {r["bitino"]["kernel"] for r in use if r["layer"] == layer and r["runtime"] == rt}
                    row["bitino_kernel"] = sorted(ks)
            if row["dabnn"]["median_ms"] and row["bitino"]["median_ms"]:
                row["ratio_dabnn_over_bitino"] = row["dabnn"]["median_ms"] / row["bitino"]["median_ms"]
            out["rows"].append(row)
    json.dump(out, open(os.path.splitext(a.md)[0] + ".json", "w"), indent=1)
    L = ["# Per-layer binary convolution: daBNN vs Bitino (1 thread, pinned)", "", __doc__.split("Both run")[0].split(
        "\n\n", 1)[1].strip(), "", "| core | layer (in -> out) | daBNN ms | Bitino ms | ratio | daBNN G bMAC/s | Bitino G bMAC/s | Bitino kernel | rounds |",
         "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for r in out["rows"]:
        d, b = r["dabnn"], r["bitino"]
        f = lambda x, p=3: "–" if x is None else f"{x:.{p}f}"  # noqa: E731
        L.append(f"| {r['tag']} | {r['layer']} ({r['in']} -> {r['out']}) | {f(d['median_ms'])} | {f(b['median_ms'])} | "
                 f"{f(r.get('ratio_dabnn_over_bitino'), 2)} | {f(d['gmacs'], 1)} | {f(b['gmacs'], 1)} | "
                 f"{','.join(r.get('bitino_kernel') or [])} | {d['rounds']}/{b['rounds']} |")
    L += ["", "Runs per core (used = ok, on the pinned core, round at the reference cap and thermal status 0):", ""]
    for t, v in out["tags"].items():
        L.append(f"* {t}: {v['device'].get('model')} cpu{v['cpu']} ({v['abi']}), reference cap {v['reference_cap_khz']} kHz, "
                 f"{v['used']}/{v['runs']} runs used, {v['throttled_rounds']} throttled rounds")
    open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--serial", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--cpu", required=True)
    r.add_argument("--abi", choices=["arm64", "armv7"], default="arm64")
    r.add_argument("--out", required=True)
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--warmup", type=int, default=50)
    r.add_argument("--iterations", type=int, default=200)
    r.add_argument("--min-time", type=float, default=0.5, help="daBNN gbench --benchmark_min_time (s)")
    r.add_argument("--throttle-max", type=float, default=600.0)
    r.add_argument("--ref-cap-khz", type=int)
    p = sub.add_parser("report")
    p.add_argument("--in", dest="indir", required=True)
    p.add_argument("--md", required=True)
    a = ap.parse_args()
    return {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
