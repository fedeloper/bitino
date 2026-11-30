#!/usr/bin/env python3
"""Bitino vs TABv2 (fpgasystems/FasterTNN, IEEE TVLSI 2026) on the binary 3x3 convolutions of ReActNet-18.

Used by scripts/h2h_tabv2.sh; method and caveats: docs/comparison-tabv2.md.

  h2h_tabv2.py patch SRC [--small-arrays]
                                set TABv2's layer and test shape tables to ReActNet-18's seven binary conv shapes and
                                make its batch size a compile-time -DBATCH (default 8 = upstream); 20 timed runs.
                                --small-arrays: also shrink the harness's preallocated random input / weight arrays
                                (sized for TABv2's own largest shapes, ~1.4 GB) to what the seven shapes need at batch 8
                                (25.7 + 67 MB), for phones with 2 GB of RAM; kernels and timed code are unchanged
  h2h_tabv2.py report [DIR]     aggregate DIR (default reports/h2h_tabv2) into DIR/summary.json and DIR/summary.md

Raw layout read by `report`: DIR/<date>/<target>/plan.json and DIR/<date>/<target>/raw/ with
  tab_b1_r<k>.csv, tab_b8_r<k>.csv     TABv2's own measurement CSV (`final bnn layer`; seconds per batch)
  bitino_r<k>.json                     bitino_bench --profile JSON, default (deployed) settings
  bitino_nofuse_r<k>.json              bitino_bench --profile JSON with --no-bit-outputs --no-epilogues --no-fuse
Per configuration the best (minimum) of the rounds is kept, for both libraries alike (see the doc for why).
"""
import csv
import glob
import json
import os
import re
import statistics as st
import sys

# (c_in, h, w, c_out, k, k, pad, stride) in TABv2's PARAMCOUNT order, and how often each occurs in ReActNet-18.
SHAPES = [
    ((64, 56, 56, 64, 3, 3, 1, 1), 4, "64→64 @56×56"),
    ((64, 56, 56, 128, 3, 3, 1, 2), 1, "64→128 @56×56, stride 2"),
    ((128, 28, 28, 128, 3, 3, 1, 1), 3, "128→128 @28×28"),
    ((128, 28, 28, 256, 3, 3, 1, 2), 1, "128→256 @28×28, stride 2"),
    ((256, 14, 14, 256, 3, 3, 1, 1), 3, "256→256 @14×14"),
    ((256, 14, 14, 512, 3, 3, 1, 2), 1, "256→512 @14×14, stride 2"),
    ((512, 7, 7, 512, 3, 3, 1, 1), 3, "512→512 @7×7"),
]


def header(kind: str) -> str:
    n = len(SHAPES)
    rows = "\n".join(f"static int shape_{kind}_{i}[1][PARAMCOUNT] = {{{{{', '.join(map(str, s))}}}}};"
                     for i, (s, _, _) in enumerate(SHAPES))
    names = ",".join(f"shape_{kind}_{i}" for i in range(n))
    up = kind.upper()
    return (f"#ifndef PARAMCOUNT\n#define PARAMCOUNT 8 //  c,  ih,  iw,   kn,  kw,  kh,  p,  s\n#endif\n"
            f"// ReActNet-18 (ImageNet 224) binary 3x3 convolutions (Bitino comparison, tools/h2h_tabv2.py)\n{rows}\n"
            f"#define SHAPECOUNT_{up} {n}\nstatic int shapecount_{kind} = SHAPECOUNT_{up};\n"
            f"static int layercounts_{kind}[SHAPECOUNT_{up}] = {{{','.join(['1'] * n)}}};\n"
            f"static int (*shapes_{kind}[SHAPECOUNT_{up}])[PARAMCOUNT] = {{{names}}};\n")


def patch(src: str, small_arrays: bool = False) -> None:
    for kind, f in (("layers", "shapes_layers.h"), ("test", "shapes_test.h")):
        with open(os.path.join(src, "include", "timing", f), "w") as fh:
            fh.write(header(kind))
    p = os.path.join(src, "src", "timing_layers.c")
    s = open(p).read()
    edits = [("static int BATCH_SIZE = 8;",
              "#ifndef BATCH\n#define BATCH 8\n#endif\nstatic int BATCH_SIZE = BATCH;  /* Bitino comparison: -DBATCH */"),
             ("static int MEASUREMENT_RUNS = 10;", "static int MEASUREMENT_RUNS = 20;")]
    if small_arrays:   # largest input: batch 8 x 64 x 56 x 56 (allocated 8 x 256 x 56 x 56); largest kernel 512 x 512 x 9
        edits += [("static long long MAX_INPUT_SIZE = 128ll*4096*14*14;", "static long long MAX_INPUT_SIZE = 8ll*256*56*56;"),
                  ("static long long MAX_KERNEL_SIZE = 16384ll*16384ll;", "static long long MAX_KERNEL_SIZE = 4096ll*4096ll;")]
    for old, new in edits:
        if old not in s:
            sys.exit(f"patch: '{old}' not found in {p} (wrong TABv2 commit?)")
        s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print(f"patched {src}: 7 ReActNet-18 shapes, -DBATCH, 20 timed runs" + (", small arrays" if small_arrays else ""))


def shape_of(node: str) -> int:
    """ReActNet-18 node name layer<L>.<B>.conv<C> -> index into SHAPES (conv1 of block 0 is the strided one)."""
    m = re.match(r"layer(\d)\.(\d)\.conv(\d)", node)
    if not m:
        raise ValueError(f"unexpected BConv2D node name {node}")
    L, b, c = map(int, m.groups())
    if L == 1:
        return 0
    return {2: (1, 2), 3: (3, 4), 4: (5, 6)}[L][0 if (b == 0 and c == 1) else 1]


def rejected(raw: str) -> set:
    """(run name, round) pairs whose launcher report shows a sample off the requested CPU: left out, as in the other
    head-to-head comparisons (a run counts only if every placement sample is on the requested core)."""
    bad = set()
    for f in glob.glob(os.path.join(raw, "placement_r*.txt")):
        k = int(re.search(r"_r(\d+)\.txt$", f).group(1))
        for line in open(f):
            name, j = line.split(" ", 1)[0], json.loads(line[line.index("{"):])
            if not (j["exit"] == 0 and j["allowed_mismatch_samples"] == 0 and set(j["cpu_hist"]) == {j["cpus_requested"]}):
                bad.add((name, k))
    return bad


def round_of(f: str) -> int:
    return int(re.search(r"_r(\d+)\.(json|csv)$", f).group(1))


def bitino(raw: str, tag: str):
    best, runs, whole = [float("inf")] * len(SHAPES), 0, float("inf")
    bad = rejected(raw)
    for f in sorted(glob.glob(os.path.join(raw, f"{tag}_r*.json"))):
        if (tag, round_of(f)) in bad:
            continue
        d = json.load(open(f))
        per = {i: [] for i in range(len(SHAPES))}
        for n in d["profile"]["nodes"]:
            if n["op"] == "BConv2D":
                per[shape_of(n["node"])].append(n["ms"])
        if [len(per[i]) for i in per] != [c for _, c, _ in SHAPES]:
            sys.exit(f"{f}: BConv2D count per shape {[len(per[i]) for i in per]} != ReActNet-18")
        for i in per:
            best[i] = min(best[i], st.median(per[i]))
        whole = min(whole, d["latency"]["median_ms"])
        runs += 1
    return (best, whole, runs) if runs else (None, None, 0)


def tabv2(raw: str, batch: int):
    best, runs = [float("inf")] * len(SHAPES), 0
    bad = rejected(raw)
    for f in sorted(glob.glob(os.path.join(raw, f"tab_b{batch}_r*.csv"))):
        if (f"tab_b{batch}", round_of(f)) in bad:
            continue
        rows = [[c.strip() for c in r] for r in csv.reader(open(f))][1:]
        for r in rows:
            best[int(r[3])] = min(best[int(r[3])], float(r[4]) * 1e3 / batch)   # s per batch -> ms per image
        runs += 1
    return (best, runs) if runs else (None, 0)


def placement_and_state(raw: str):
    """Phone runs: launcher placement (every sample on the requested CPU?) and core ceiling / thermal per round."""
    pl = sorted(glob.glob(os.path.join(raw, "placement_r*.txt")))
    if not pl:
        return None
    runs = ok = 0
    for f in pl:
        for line in open(f):
            j = json.loads(line[line.index("{"):])
            runs += 1
            ok += (j["exit"] == 0 and j["allowed_mismatch_samples"] == 0
                   and set(j["cpu_hist"]) == {j["cpus_requested"]})
    caps, thermal = set(), set()
    for f in sorted(glob.glob(os.path.join(raw, "state_r*.txt"))):
        for line in open(f):
            m = re.search(r"max_khz=(\d+)", line)
            caps.add(int(m.group(1)) if m else None)
            m = re.search(r"Thermal Status: (\d+)", line)
            thermal.add(int(m.group(1)) if m else None)
    return {"runs": runs, "runs_all_samples_on_requested_cpu": ok,
            "core_ceiling_mhz": sorted(c // 1000 for c in caps if c), "thermal_status": sorted(t for t in thermal if t is not None)}


def report(root: str) -> None:
    targets = []
    for plan in sorted(glob.glob(os.path.join(root, "*", "*", "plan.json"))):
        d = os.path.dirname(plan)
        raw = os.path.join(d, "raw")
        meta = json.load(open(plan))
        t1, n1 = tabv2(raw, 1)
        t8, n8 = tabv2(raw, 8)
        dep, whole, nd = bitino(raw, "bitino")
        unf, _, nu = bitino(raw, "bitino_nofuse")
        if not (t1 and unf):
            print(f"skip {d}: incomplete")
            continue
        weights = [c for _, c, _ in SHAPES]
        tot = lambda v: sum(w * x for w, x in zip(weights, v)) if v else None
        rows = []
        for i, (s, cnt, name) in enumerate(SHAPES):
            rows.append({"shape": name, "params_c_h_w_k_kh_kw_p_s": list(s), "count": cnt,
                         "tabv2_b1_ms": round(t1[i], 4), "tabv2_b8_ms_per_image": round(t8[i], 4) if t8 else None,
                         "bitino_unfused_ms": round(unf[i], 4), "bitino_deployed_ms": round(dep[i], 4) if dep else None,
                         "ratio_tabv2_over_bitino_unfused": round(t1[i] / unf[i], 3)})
        targets.append({
            "dir": os.path.relpath(d, root), "label": meta["label"], "isa": meta["isa"],
            "rounds": {"tabv2_b1": n1, "tabv2_b8": n8, "bitino": nd, "bitino_nofuse": nu},
            "layers": rows,
            "all_16_binary_convs_ms": {"tabv2_b1": round(tot(t1), 3), "tabv2_b8_per_image": round(tot(t8), 3) if t8 else None,
                                       "bitino_unfused": round(tot(unf), 3), "bitino_deployed": round(tot(dep), 3) if dep else None},
            "ratio_all_16": round(tot(t1) / tot(unf), 3),
            "ratio_all_16_deployed": round(tot(t1) / tot(dep), 3) if dep else None,
            "bitino_whole_network_ms": round(whole, 3) if whole else None,
            "tabv2_correctness_test": meta.get("tabv2_correctness_test"),
            "placement_and_state": placement_and_state(raw),
        })
    out = {"schema": "bitino.h2h_tabv2.v1", "doc": "docs/comparison-tabv2.md", "targets": targets}
    json.dump(out, open(os.path.join(root, "summary.json"), "w"), indent=1, ensure_ascii=False)
    md = ["# Bitino vs TABv2: ReActNet-18 binary 3×3 convolutions, 1 thread, batch 1", "",
          "Generated by `tools/h2h_tabv2.py report`; method: docs/comparison-tabv2.md. Times in ms (best of the rounds).",
          "Ratio = TABv2 batch 1 ÷ Bitino unfused (> 1: Bitino faster).", ""]
    for t in targets:
        md += [f"## {t['label']} ({t['isa']})", "",
               "| binary conv (count) | TABv2 batch 1 | TABv2 batch 8, per image | Bitino unfused | Bitino deployed | ratio |",
               "|---|---:|---:|---:|---:|---:|"]
        for r in t["layers"]:
            md.append(f"| {r['shape']} (×{r['count']}) | {r['tabv2_b1_ms']:.3f} | {r['tabv2_b8_ms_per_image'] or float('nan'):.3f} | "
                      f"{r['bitino_unfused_ms']:.3f} | {r['bitino_deployed_ms'] or float('nan'):.3f} | {r['ratio_tabv2_over_bitino_unfused']:.1f}× |")
        a = t["all_16_binary_convs_ms"]
        md += [f"| **all 16** | **{a['tabv2_b1']:.2f}** | {a['tabv2_b8_per_image']:.2f} | **{a['bitino_unfused']:.2f}** | "
               f"{a['bitino_deployed']:.2f} | **{t['ratio_all_16']:.1f}×** |", "",
               f"Bitino, whole network (float stem, head and glue included): {t['bitino_whole_network_ms']:.2f} ms. "
               f"Rounds: {', '.join(f'{k} {v}' for k, v in t['rounds'].items())}. TABv2 correctness test: {t['tabv2_correctness_test']}."]
        ps = t["placement_and_state"]
        if ps:
            md += ["", f"Placement: {ps['runs_all_samples_on_requested_cpu']} of {ps['runs']} runs with every sample on the requested "
                       f"core (the others are left out). Core ceiling during the rounds: {', '.join(map(str, ps['core_ceiling_mhz']))} MHz; thermal status "
                       f"{', '.join(map(str, ps['thermal_status']))}."]
        md.append("")
    open(os.path.join(root, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "patch":
        patch(sys.argv[2], "--small-arrays" in sys.argv[3:])
    elif len(sys.argv) >= 2 and sys.argv[1] == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else "reports/h2h_tabv2")
    else:
        sys.exit(__doc__)
