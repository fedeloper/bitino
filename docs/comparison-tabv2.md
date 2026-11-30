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

The raw data are in the development log (not published), one directory per core:

* `plan.json`: commits, binary and model SHA-256, flags, correctness check.
* `raw/`:
  * TABv2's own measurement CSVs and the `bitino_bench --profile` JSON of every round;
  * on the phone, also `placement_r<k>.txt` (the launcher report of every run) and `state_r<k>.txt` (the core's
    frequency ceiling and the thermal status at the start and end of each round).

## Results

**Summary** (2026-11-30, 1 thread, per image):

* **Phones:** on the three core types of the OnePlus Open, Bitino's binary convolutions are faster than TABv2's on
  every ReActNet-18 shape:
  * Cortex-X3: 2.8–4.0× per shape, **3.4×** over the 16 layers;
  * Cortex-A715: 2.0–2.7×, **2.3×**;
  * Cortex-A510: 2.9–4.9×, **3.7×**.
* **x86** (Intel i9-14900K, AVX2): 1.6–4.9× per shape, **3.3×** over the 16 layers.
* **Whole network:** on every core, Bitino runs all of ReActNet-18 faster than TABv2 runs its 16 binary convolutions
  alone. The whole network includes the float stem, the classifier and every float layer between the binary
  convolutions.

| core | TABv2: 16 binary convs (ms) | Bitino: 16 binary convs, unfused (ms) | Bitino: as deployed (ms) | ratio, unfused / deployed | Bitino: whole network (ms) |
|---|---:|---:|---:|---:|---:|
| OnePlus Open, Cortex-X3 (cpu7, 2.23 GHz) | 18.04 | 5.36 | 5.87 | **3.4×** / 3.1× | 10.77 |
| OnePlus Open, Cortex-A715 (cpu4, 1.79 GHz) | 29.93 | 12.96 | 13.73 | **2.3×** / 2.2× | 24.98 |
| OnePlus Open, Cortex-A510 (cpu0, 2.02 GHz) | 99.55 | 26.74 | 28.68 | **3.7×** / 3.5× | 54.60 |
| Intel i9-14900K P-core (core 4, 3.2 GHz cap) | 21.38 | 6.56 | 6.90 | **3.3×** / 3.1× | 10.42 |

The ratio is TABv2 ÷ Bitino; > 1 means Bitino is faster. The clocks are the ceilings during the runs. The OnePlus X3
and A715 run under the vendor's screen-off caps (of 3.19 and 2.80 GHz), the same for both libraries.

**Per shape** (ms per image; ratio = TABv2 batch 1 ÷ Bitino unfused):

| ReActNet-18 binary conv (count) | X3: TABv2 | X3: Bitino | X3 ratio | A715: TABv2 | A715: Bitino | A715 ratio | A510: TABv2 | A510: Bitino | A510 ratio | x86: TABv2 | x86: Bitino | x86 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64→64 @56×56 (×4) | 1.660 | 0.413 | **4.0×** | 2.728 | 1.001 | **2.7×** | 9.651 | 2.081 | **4.6×** | 2.500 | 0.519 | **4.8×** |
| 64→128 @56×56, stride 2 (×1) | 0.844 | 0.211 | **4.0×** | 1.403 | 0.515 | **2.7×** | 5.194 | 1.062 | **4.9×** | 1.245 | 0.253 | **4.9×** |
| 128→128 @28×28 (×3) | 1.177 | 0.364 | **3.2×** | 1.930 | 0.883 | **2.2×** | 6.373 | 1.829 | **3.5×** | 1.409 | 0.443 | **3.2×** |
| 128→256 @28×28, stride 2 (×1) | 0.590 | 0.184 | **3.2×** | 0.974 | 0.445 | **2.2×** | 3.286 | 0.928 | **3.5×** | 0.696 | 0.222 | **3.1×** |
| 256→256 @14×14 (×3) | 1.029 | 0.341 | **3.0×** | 1.726 | 0.834 | **2.1×** | 5.486 | 1.704 | **3.2×** | 0.911 | 0.418 | **2.2×** |
| 256→512 @14×14, stride 2 (×1) | 0.513 | 0.175 | **2.9×** | 0.865 | 0.421 | **2.1×** | 2.675 | 0.873 | **3.1×** | 0.467 | 0.211 | **2.2×** |
| 512→512 @7×7 (×3) | 0.945 | 0.340 | **2.8×** | 1.602 | 0.809 | **2.0×** | 4.739 | 1.653 | **2.9×** | 0.669 | 0.406 | **1.6×** |

Batch-8 and "as deployed" columns per core: the development log (not published).

**Where the gap comes from**
* **Input preparation and the GEMM.** The gap is largest on the 56×56 layers, where input preparation weighs most.
  TABv2 reads float NCHW input and builds the bit rows value by value; on x86 its 3×3 path converts each value to
  double precision before comparing. Its GEMM computes one output at a time without register tiling, on both ISAs.
* **The Cortex-A715** is where TABv2 comes closest (2.0–2.7×). This core has two 128-bit vector pipes against the
  X3's four. Bitino's binary GEMM is vector-bound (it fills the X3's vector issue slots), so it loses more on the A715
  than TABv2's less vector-bound code: Bitino is 2.4× slower on the A715 than on the X3, TABv2 only 1.7×. This is our
  reading of the numbers, not a separate measurement.
* **Batch 8**, the setting of TABv2's own benchmarks, is not faster per image on any core: −1 % to +11 % against
  batch 1.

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
* Its timed layer (`bnn_conv_p2`):
  * float NCHW input, binarized against one threshold per image and laid out as bit rows (img2row) in one pass;
  * bitwise GEMM with PReLU;
  * float output.
  * Mean of 20 timed runs after 5 warm-up runs, on random data.
* **Correctness:** TABv2's own test mode (`final bnn test`) passed on all seven shapes, at batch 1 and batch 8, on the
  x86 host and on each of the three phone cores. It compares the kernel with TABv2's reference direct convolution and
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
* **Phone** (OnePlus Open, Android 16; Cortex-X3 = cpu7, Cortex-A715 = cpu4, Cortex-A510 = cpu0):
  * 5 rounds per core. Each round runs, back to back: TABv2 batch 1, TABv2 batch 8, Bitino as deployed, Bitino unfused.
  * Every run goes through `h2h_run`, which pins the process to the core before `exec` and samples every 25 ms where
    each thread runs. A run counts only if every sample is on the requested core: 59 of 60 runs passed. The one that
    did not is left out (X3, round 1, Bitino as deployed; 5 of 66 samples on other cores).
  * Every round ran at the core's ceiling (X3 2.23 GHz, A715 1.79 GHz, A510 2.02 GHz) with thermal status 0, at its
    start and its end.
* **x86 host:**
  * Both libraries were pinned to core 4: TABv2 with `taskset -c 4`, Bitino with `--affinity 4`.
  * Powersave governor with a 3.2 GHz cap, unchanged during the runs; 3 alternating rounds.
* **Best round:** each configuration's best round is kept, for both libraries alike. Taking the median round instead
  gives the same ratios over the 16 layers (3.4×, 2.3×, 3.7×, 3.3×).

## Caveats

* **Spread between rounds.** The per-layer times vary between rounds by at most:
  * X3: 7 % for TABv2 and 16 % for Bitino (the X3 under the vendor's screen-off policy);
  * A715 and A510: 6 % for either library;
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

* **Other phones.** Only the OnePlus Open was run; the moto e13 (Cortex-A75) and the 32-bit Redmi 9A were not
  connected. TABv2's Neon intrinsics also exist on 32-bit ARM, but no 32-bit build was tried.
* **End-to-end networks in TABv2.** It has no model format or converter; its paper times layers and synthetic
  networks.
