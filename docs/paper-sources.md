# Sources of the numbers in the Bitino paper

This page maps every table and figure of the article "Bitino: Fast, Verified Binary Neural Networks for On-Device
Visual Analysis on Phone CPUs" to the files in this repository that hold its data, and records the measured values
of the cost analysis (Section 6), whose raw profiler output was not kept.

All latencies were measured on a phone (or, where stated, on an x86-64 host) at 1 thread and batch 1 unless the table
says otherwise; emulated timings are never used.

## Tables and figures

| Paper item | Data | Produced by |
|---|---|---|
| Table 1 (BNN software) | project documentation of each runtime | — |
| Table 2 (binary 3x3 throughput by K, fit) | this page, "Binary convolution throughput" | `bitino_bench --profile` on the OnePlus Open X3 and the moto e13 A75 |
| Table 3 (zoo by task, agreement with fp64) | `results/models/*.json`, `results/devices.json`, `registry/` | `tools/validate_model.py` |
| Table 4 (phones) | `results/devices.json` | `tools/collect_device_info.py` |
| Table 5 (ImageNet top-1, full validation set) | the development log (not published) | `tools/accuracy_full_val.py` |
| Section 5.2, accuracy on the other test sets (CIFAR-10/100, MNIST, GTSRB, GLUE dev) | the development log (not published) | `tools/accuracy_testsets.py` |
| Table 6 (LCE, TensorFlow Lite) | `reports/h2h/*/summary.json`, `docs/comparison-lce-tflite.md` | `scripts/h2h_lce_tflite.sh` |
| Table 7 (daBNN, whole networks) | `reports/h2h_dabnn/*`, `docs/comparison-dabnn.md` | `scripts/h2h_dabnn.sh` |
| Table 8 (TABv2) | `reports/h2h_tabv2/*`, `docs/comparison-tabv2.md` | `scripts/h2h_tabv2.sh` |
| Figure 2 (accuracy vs latency) | `results/speed_oneplus-open.json`, `registry/published_accuracy.json` | `tools/paper_pareto.py` |
| Table 9 (full-integer vs float) | `results/speed_oneplus-open.json`, `results/speed_moto-e13.json`, the development log (not published) | `tools/benchmark.py` |
| Table 10 (threads) | `results/speed_*.json` (thread configurations), `docs/threads.md` | `scripts/device_threads_bench.sh` |
| Table 11 (estimated energy) | the development log (not published) | `tools/energy_estimate.py` |
| Appendix: measured energy | the development log (not published) | `tools/energy_oneplus.py` |
| Appendix: per-layer daBNN | the development log (not published) | `tools/layer_bench.py` |
| Appendix: screen threshold study | the development log (not published) | `tools/screen_threshold_study.py` |

`tools/energy_estimate.py` reads the vendor power profile from the phone (`/odm/etc/power_profile/power_profile.xml`,
pull it with `adb pull`); the file itself is not redistributed. The currents it uses are listed in
the development log (not published).

## Cost analysis (Section 6), measured values

OnePlus Open: Cortex-X3 at the vendor's screen-off cap of 2.23 GHz. moto e13: Cortex-A75 at 1.61 GHz. Float stage
`all`.

### Binary convolution throughput

Binary 3x3 convolution, G binary MAC/s by patch length K = 9 C_in:

| K | X3 | A75 |
|---:|---:|---:|
| <= 256 | < 205 | < 45 |
| 576 (C_in 64) | 252 | 48 |
| 1152 (C_in 128) | 306 | 63 |
| >= 2304 (C_in >= 256) | 330-343 | 71-75 |

Least-squares fit `t = MACs / P + outputs * e` over the binary layers of profiled synthetic networks (350 layers on
the X3, 97 on the A75): P = 367 G/s and e = 1.08 ns on the X3; P = 75.5 G/s and e = 3.26 ns on the A75.

### Binary against non-binary MACs

| | X3 | A75 |
|---|---:|---:|
| fp32 7x7 stem | 29.6 GMAC/s | 5.2 GMAC/s |
| int8 7x7 stem (I8MM on the X3, SDOT on the A75) | 103 GMAC/s | 8.3 GMAC/s |
| binary MAC cheaper than fp32 by | 11.5x | 14x |
| binary MAC cheaper than int8 by | 3.3x | 8.8x |

### Where the time goes (share of the float-stage latency, X3 / A75)

| network | binary convolutions | float convolutions | everything else |
|---|---:|---:|---:|
| QuickNet | 82 % / 77 % | 16 % / 19 % | 2 % / 4 % |
| ReActNet-18, Bi-Real Net, RBONN | 53-55 % / 47-48 % | 42-45 % / 44 % | 2-3 % / 8 % |
| BNext-Tiny | 74 % / 68 % | 4 % / 5 % | 22 % / 27 % |

The 7x7 stem of ReActNet-18 alone takes 4.0 of 11.1 ms on the X3 and 22.9 of 61 ms on the A75. In the full-integer
RBONN ReActNet-18 file the stem takes 1.1 ms on the X3 (I8MM) and 14.2 of 45.7 ms on the A75 (SDOT).

### Vector issue slots used by the binary inner loop

A probe runs the binary GEMM inner loop (EOR + CNT + ADD per 128 binary MACs) on L1-resident data, pinned, median
of 5 rounds:

| core | cycles per loop iteration | vector ops per cycle | share of the core's vector issue width |
|---|---:|---:|---:|
| Cortex-X3 | 18.7 | 3.86 of 4 | 96.5 % |
| Cortex-A715 | 36.8 | 1.95 of 2 | 97.5 % |
| Cortex-A510 | 161.5 | 0.45 | — |

Adding 36 independent FMLA, SDOT or SMMLA instructions per iteration slows the loop by 49-69 % on the X3 and the
A715; adding 36 scalar additions costs nothing.

### Binary weights with int8 activations

Cost relative to the binary GEMM of the same shape: 1.49x on the X3 (SMMLA; 1.62x as the shipped layer with
im2col), 6.18x on the A75 (SDOT; 6.13x as the shipped layer), 7.73x on the 32-bit A53 (VMULL; 8.37x as the shipped
layer).
