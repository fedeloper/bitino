# Bitino vs TABv2: binary convolution layers of ReActNet-18, 1 thread

This page compares Bitino's binary convolution with TABv2:

* **Paper:** G. Fu, O. Fischer, S. Zhu, G. Alonso, "TABv2: A Faster Ternary and Binary Neural Network Inference Library
  on the Edge", IEEE Transactions on VLSI Systems 34(4):1097–1109, 2026, DOI 10.1109/TVLSI.2025.3650684.
* **Code:** `fpgasystems/FasterTNN`, MIT licence.

TABv2 is a layer library: CPU (x86 AVX2, ARM Neon) and NVIDIA GPU kernels for ternary and binary convolutions, run as
binarize + img2row followed by a bitwise GEMM. Its main CPU contribution is a ternary Harley–Seal popcount for AVX2,
which has no vector popcount instruction. The paper measures ARM on a Cortex-A72 only and reports speed-ups over its
predecessor TAB, not over other runtimes. TABv2 has no model format, so the comparison is per layer: the seven
binary 3×3 convolution shapes of ReActNet-18, which together make up its 16 binary convolutions.

Reproduce it with `scripts/h2h_tabv2.sh` (steps `src`, `build`, `check`, `host`, `device`, `report`). It uses:

* `tools/h2h_tabv2.py patch`: changes three things in TABv2's timing harness:
  * its shape tables, set to the seven ReActNet-18 shapes;
  * its batch size, made a compile-time `-DBATCH`;
  * the number of timed runs, from 10 to 20.
* `tools/h2h_tabv2.py report`: aggregates the raw runs into the development log (not published).
* `tools/h2h_run.c`: the launcher of the other comparisons. On the phone, every run of both libraries goes through it.

The raw data are in the development log (not published), one directory per core (`-small`: TABv2 built with
smaller preallocated arrays, see [What runs](#what-runs)):

* `plan.json`: commits, binary and model SHA-256, flags, correctness check.
* `raw/`:
  * TABv2's own measurement CSVs and the `bitino_bench --profile` JSON of every round;
  * on the phone, also `placement_r<k>.txt` (the launcher report of every run) and `state_r<k>.txt` (the core's
    frequency ceiling and the thermal status at the start and end of each round).

## Results

**Summary** (2026-11-30, 1 thread, per image):

* **Phones:** on four phone core types, Bitino's binary convolutions are faster than TABv2's on every ReActNet-18
  shape:
  * OnePlus Open, Cortex-X3: 2.8–4.0× per shape, **3.4×** over the 16 layers;
  * OnePlus Open, Cortex-A715: 2.0–2.7×, **2.3×**;
  * OnePlus Open, Cortex-A510: 2.9–4.9×, **3.7×**;
  * moto e13, Cortex-A75: 2.0–3.1×, **2.4×**.
* **x86** (Intel i9-14900K, AVX2): 1.6–4.9× per shape, **3.3×** over the 16 layers.
* **Whole network:** the whole network includes the float stem, the classifier and every float layer between the
  binary convolutions.
  * On the X3, A715, A510 and x86, Bitino runs all of ReActNet-18 faster than TABv2 runs its 16 binary convolutions
    alone.
  * On the A75 the two take about the same time (61.0 against 60.3 ms).

| core | TABv2: 16 binary convs (ms) | Bitino: 16 binary convs, unfused (ms) | Bitino: as deployed (ms) | ratio, unfused / deployed | Bitino: whole network (ms) |
|---|---:|---:|---:|---:|---:|
| OnePlus Open, Cortex-X3 (cpu7, 2.23 GHz) | 18.04 | 5.36 | 5.87 | **3.4×** / 3.1× | 10.77 |
| OnePlus Open, Cortex-A715 (cpu4, 1.79 GHz) | 29.93 | 12.96 | 13.73 | **2.3×** / 2.2× | 24.98 |
| OnePlus Open, Cortex-A510 (cpu0, 2.02 GHz) | 99.55 | 26.74 | 28.68 | **3.7×** / 3.5× | 54.60 |
| moto e13, Cortex-A75 (cpu7, 1.61 GHz) † | 60.25 | 24.60 | 28.67 | **2.4×** / 2.1× | 60.97 |
| Intel i9-14900K P-core (core 4, 3.2 GHz cap) | 21.38 | 6.56 | 6.90 | **3.3×** / 3.1× | 10.42 |

* **Ratio:** TABv2 ÷ Bitino; > 1 means Bitino is faster.
* **Clocks:** the ceilings during the runs. The OnePlus X3 and A715 run under the vendor's screen-off caps (of 3.19 and
  2.80 GHz), the same for both libraries.
* **† Smaller preallocated arrays:** the moto e13 has 1.9 GB of RAM, so TABv2 runs there with a smaller harness
  allocation (see [What runs](#what-runs)). The same build on the OnePlus X3 times within 2 % of the standard build
  (control below).

**Per shape** (ratio = TABv2 batch 1 ÷ Bitino unfused; ms for every core in the development log (not published), which
also has the batch-8 and "as deployed" columns):

| ReActNet-18 binary conv (count) | X3: TABv2 (ms) | X3: Bitino (ms) | X3 | A715 | A510 | A75 | x86 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64→64 @56×56 (×4) | 1.660 | 0.413 | **4.0×** | **2.7×** | **4.6×** | **3.0×** | **4.8×** |
| 64→128 @56×56, stride 2 (×1) | 0.844 | 0.211 | **4.0×** | **2.7×** | **4.9×** | **3.1×** | **4.9×** |
| 128→128 @28×28 (×3) | 1.177 | 0.364 | **3.2×** | **2.2×** | **3.5×** | **2.4×** | **3.2×** |
| 128→256 @28×28, stride 2 (×1) | 0.590 | 0.184 | **3.2×** | **2.2×** | **3.5×** | **2.1×** | **3.1×** |
| 256→256 @14×14 (×3) | 1.029 | 0.341 | **3.0×** | **2.1×** | **3.2×** | **2.1×** | **2.2×** |
| 256→512 @14×14, stride 2 (×1) | 0.513 | 0.175 | **2.9×** | **2.1×** | **3.1×** | **2.0×** | **2.2×** |
| 512→512 @7×7 (×3) | 0.945 | 0.340 | **2.8×** | **2.0×** | **2.9×** | **2.0×** | **1.6×** |

**Control for the smaller arrays** (OnePlus X3, 5 more rounds, `oneplus-open-cpu7-small/`): TABv2 with the smaller
allocation takes 17.88 ms over the 16 layers against 18.04 ms with the standard one (−0.4 to −1.7 % per shape at
batch 1, −0.7 to +1.3 % at batch 8). Bitino in the same rounds: 5.36 ms, as before. If anything, the smaller
allocation favours TABv2, by about 1 %.

**Where the gap comes from**
* **Input preparation and the GEMM.** The gap is largest on the 56×56 layers, where input preparation weighs most.
  TABv2 reads float NCHW input and builds the bit rows a few values at a time (4 per AVX2 vector, 2 per Neon vector),
  converting each value to double precision before comparing it with the threshold, on both ISAs. Its GEMM computes
  one output at a time without register tiling, on both ISAs.
* **TABv2 comes closest on the A715 (2.3×) and the A75 (2.4×).** Both cores have two 128-bit vector pipes, against
  the X3's four. Bitino's binary GEMM is vector-bound (it fills the X3's vector issue slots), so it loses more on these
  cores than TABv2's less vector-bound code: Bitino is 2.4× slower on the A715 than on the X3, TABv2 only 1.7×. This
  is our reading of the numbers, not a separate measurement.
* **Batch 8**, the setting of TABv2's own benchmarks, is slower per image than batch 1 over the 16 layers on every
  core (+1 to +5 %). Per shape it ranges from −6 % (the A75's 64→64 layer) to +15 %.

## What runs

**TABv2**
* `fpgasystems/FasterTNN` at commit `95de88bc` (2026-02-02).
* The "final" version and BNN mode of its own timing harness (`src/timing_layers.c`).
* It runs its own kernels and data preparation; the only changes are those of `h2h_tabv2.py patch`.
* Builds:
  * **x86:** the flags of its Makefile for Linux x86-64, `gcc -O3 -DAVX2 -march=core-avx2 -mavx2 -mpopcnt`.
  * **Android arm64:** NDK r27 clang with its Makefile's aarch64 flags (`-O3 -DARM_NEON -flax-vector-conversions`)
    plus Bitino's `-march=armv8.2-a+dotprod`. `-Wno-implicit-int` is needed because clang 18 rejects the C89-style
    `static inline min(...)` in its source; nothing else is changed.
  * **Smaller arrays, moto e13 only** (`patch --small-arrays`): TABv2's harness preallocates about 1.4 GB of random
    input and weights, sized for the largest shapes of its own tables, more than the moto e13 has free (about 0.8 GB of 1.9 GB). This
    build shrinks the two arrays to what the seven shapes need at batch 8 (25.7 MB of input, 67 MB of weights);
    kernels and timed code are unchanged. The control above runs it on the X3.
* Its timed layer (`bnn_conv_p2`):
  * float NCHW input, binarized against one threshold per image and laid out as bit rows (img2row) in one pass;
  * bitwise GEMM with PReLU;
  * float output.
  * Mean of 20 timed runs after 5 warm-up runs, on random data.
* **Correctness:** TABv2's own test mode (`final bnn test`) passed on all seven shapes, at batch 1 and batch 8, on the
  x86 host and on each of the four phone cores. It compares the kernel with TABv2's reference direct convolution and
  aborts on a mismatch.

**Bitino**
* `bitino_bench` on the real ReActNet-18 file (AB-BNN, the published weights).
* 1 thread, `--profile` per-node times, 100 timed runs after 20 warm-up runs.
* The runtime is the same as the public release.
* Per shape, the median over the network's convolutions of that shape is reported.
* Two settings:
  * **Unfused** (`--no-bit-outputs --no-epilogues --no-fuse`): each binary convolution takes float NHWC input and
    does the binarization, bit-packing, im2col and GEMM itself. This is the closest match to TABv2's layer. The
    batch normalization and activation after it run as separate nodes and are not counted.
  * **As deployed** (the default): the previous node already writes packed bits, and the per-channel epilogue
    (scale, shift, activation) is fused into the convolution and counted.
  * As deployed is 0.05 ms (x86) to 0.29 ms (A510) slower per layer. Over the 16 layers the ratio to TABv2 is then
    3.1× (X3), 2.2× (A715), 3.5× (A510) and 3.1× (x86).

**Rounds, pinning and clocks**
* **Phones** (OnePlus Open, Android 16: Cortex-X3 = cpu7, Cortex-A715 = cpu4, Cortex-A510 = cpu0; moto e13: Cortex-A75
  = cpu7):
  * 5 rounds per core. Each round runs, back to back: TABv2 batch 1, TABv2 batch 8, Bitino as deployed, Bitino unfused.
  * Every run goes through `h2h_run`, which pins the process to the core before `exec` and samples every 25 ms where
    each thread runs. A run counts only if every sample is on the requested core:
    * OnePlus Open: 59 of 60 runs passed. The one that did not is left out (X3, round 1, Bitino as deployed; 5 of 66
      samples on other cores).
    * moto e13: 20 of 20 runs passed.
    * Control rounds: 17 of 20 passed.
  * Every round ran at the core's ceiling (X3 2.23 GHz, A715 1.79 GHz, A510 2.02 GHz, A75 1.61 GHz) with thermal
    status 0, at its start and its end.
* **x86 host:**
  * Both libraries were pinned to core 4: TABv2 with `taskset -c 4`, Bitino with `--affinity 4`.
  * Powersave governor with a 3.2 GHz cap, unchanged during the runs; 3 alternating rounds.
* **Best round:** each configuration's best round is kept, for both libraries alike. Taking the median round instead
  gives the same ratios over the 16 layers on the OnePlus and x86 (3.4×, 2.3×, 3.7×, 3.3×), and 2.4× on the A75.

## Caveats

* **Spread between rounds.** The per-layer times vary between rounds by at most:
  * X3: 7 % for TABv2 and 16 % for Bitino (the X3 under the vendor's screen-off policy);
  * A715 and A510: 6 % for either library;
  * A75: 5 % for TABv2 and 8 % for Bitino;
  * x86: 1 % for TABv2 and unfused Bitino, 2.4 % for Bitino as deployed.
* **Shared x86 host.** The host was running two unrelated jobs (about 9 of 32 logical CPUs busy), which is why its
  runs alternate and keep the best round.
* **Different inputs.** TABv2 times random data and Bitino the real network. Binary convolution time does not depend
  on the values.
* **Different timers.** TABv2 reports the mean of its runs (gettimeofday around the layer, including the output
  allocation) and Bitino the per-node profile.
* **Ternary networks are not compared.** TABv2 also runs ternary-activation layers (TNN, TBN, BTN), which Bitino does
  not support; no network in Bitino's zoo uses them.

## What was not done

* **32-bit ARM.** TABv2 does not build for 32-bit ARM. Its GEMM kernels compile for ARMv7 Neon, but its Neon input
  preparation (`binarize2row_arm_neon.c`, `ternarize2row_arm_neon.c`) uses double-precision vectors (`float64x2_t`,
  `vcvt_f64_f32`, `vcltq_f64`), which exist only on AArch64. So the 32-bit Redmi 9A (armeabi-v7a) is not compared;
  running it there would need a port of that code.
* **End-to-end networks in TABv2.** It has no model format or converter; its paper times layers and synthetic
  networks.
