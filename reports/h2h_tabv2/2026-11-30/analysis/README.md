# Analysis runs behind docs/comparison-tabv2.md ("Where the gap comes from")

* `stage_split_*.txt`: TABv2 BNN layer (batch 1) with timers around its two stages, input preparation (`b2r`:
  binarize + img2row) and bitwise GEMM + PReLU (`mm_bnn`). Patch: `tabv2_stage_timers.patch.txt` (adds the timers and one
  stderr line per call, nothing else). Columns: `TP N C H KN stride prep_ms gemm_ms`, one line per call (warm-up,
  timed runs). x86: i9-14900K core 4 (host shared with other jobs); OnePlus: cpu7 (Cortex-X3) under `h2h_run`.
  Median input-preparation share of the layer: x86 7-13 %, X3 2-13 %; the GEMM is the rest.
* `simd_throughput.txt`: independent 128-bit (`.16b`) and 64-bit (`.8b`) EOR / CNT / ADD per cycle on each phone core
  (`simd_throughput_probe.c`), clock calibrated with a dependent integer add chain.
