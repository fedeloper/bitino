# Bitino alone on the OnePlus Open's Cortex-A715 and Cortex-A510 (2026-11-19)

The phone is a OnePlus Open (CPH2551, SM8550, Android 16). Bitino ran with 1 thread, batch 1, pinned with
`--affinity` to cpu4 (Cortex-A715, part 0xd4d) or to cpu0 (Cortex-A510, part 0xd46). The models are
`artifacts/<id>/model.bitino` at stage `all`, and `artifacts/<id>/model_int8_full.bitino` at stage `int8_full`
(every model in this list has one).

* Binary: `build/android-arm64/bitino_bench`, Bitino 0.1.0, built at commit a7c17ddd (NDK r27c, Release), SHA-256
  `fe33774aa387480aa8f35900e2643919d1afe52c6f2bc40ee3a8916cb177aa05`.
* Runner: `tools/benchmark.py --plan custom` (`<model>/configs.json`), with the device suite's policy: warmup 10,
  50 timed iterations, 3 repeats run round-robin over the 4 configurations, and the throttle gate before every run.
  Every adb call ran under `/tmp/bitino-device-e3698ea7.lock`.
* Clocks: screen off, so the vendor power policy capped the A715 cluster (policy3) at 1.79 GHz of 2.80 GHz. The
  A510 cluster (policy0) ran at its full 2.02 GHz. Thermal status was 0 before and after every run.
* Aggregates: `tools/cores_summary.py reports/cores/2026-11-19` writes `summary.json`. Raw `bitino_bench` JSON is in
  `<model>/t1_<core>_<stage>__r<k>.json`, and `run.log` is the console log.

Median of the 3 per-repeat medians, ms (1 thread, batch 1):

| model | A715 all | A715 int8_full | A510 all | A510 int8_full |
|---|---:|---:|---:|---:|
| ab-bnn-imagenet-reactnet18 | 24.95 | 17.21 | 55.30 | 39.99 |
| larq-zoo-quicknet-small | 10.78 | 10.57 | 23.14 | 24.49 |
| larq-zoo-quicknet | 17.38 | 17.82 | 36.61 | 39.23 |
| larq-zoo-quicknet-large | 31.42 | 30.29 | 65.33 | 66.64 |
| rbonn-reactnet-resnet18-imagenet | 24.97 | 17.47 | 55.26 | 40.36 |
| bnext-tiny | 51.18 | 51.07 | 116.03 | 111.23 |
| omz-resnet50-binary-0001 | 74.44 | 43.83 | 171.19 | 95.95 |
| dabnn-bireal18 | 24.28 | 18.97 | 54.12 | 43.79 |

**Checks.** All 96 runs were valid:

* Pinning: `affinity_errors` was 0 in every run, so the pin never failed; no run was repeated for a pin failure, and
  no thread was left unpinned after any run.
* Throttling: no run was throttled. The pinned policy's `scaling_max_freq` stayed at 1785600 kHz (A715) and 2016000
  kHz (A510) before and after every run.
* Spread: the largest spread between repeat medians was 1.028 (max/min).

**Notes.**

* `rbonn-reactnet18` is not an artifact id. The RBONN ReActNet-18 artifact is `rbonn-reactnet-resnet18-imagenet`,
  and that is what ran here.
* The QuickNet `all` values agree with the `bitino_all` column of the head-to-head run on the same cores
  (`reports/h2h/2026-11-19`): 10.78 vs 10.80 ms on the A715.
* `int8_full` is faster than `all` on the ResNet-style networks:
  * on the A715: 1.4× on the ReActNet-18s, 1.7× on ResNet50-binary, 1.3× on daBNN Bi-Real-18;
  * on the A510: 1.4×, 1.8× and 1.2×.
* On the QuickNets `int8_full` is within 4 % of `all` on the A715 and 2–7 % slower on the A510; on BNext-Tiny it is level (A715) or 4 % faster (A510).
