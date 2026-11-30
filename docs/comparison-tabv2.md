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
* `tools/h2h_run.c`: the launcher of the other comparisons, used for the phone runs.

The raw data are in the development log (not published):

* `plan.json`: machine, commits, binary and model SHA-256, clock, pinning, load, correctness check.
* `raw/`: TABv2's own measurement CSVs, and the `bitino_bench --profile` JSON of every round.

## Results

**Status:** the x86 run (2026-11-30) is done. The phone run (OnePlus Open Cortex-X3, A715, A510) is still to be done.
The script has a `device` step for it, and the ARM binaries are built.

**Intel Core i9-14900K, one P-core (core 4), 1 thread, AVX2.** Times are ms per image. Ratio = TABv2 batch 1 ÷ Bitino
unfused (> 1 means Bitino is faster).

| ReActNet-18 binary conv (count in the network) | TABv2, batch 1 | TABv2, batch 8, per image | Bitino, unfused | Bitino, as deployed | ratio |
|---|---:|---:|---:|---:|---:|
| 64→64 @56×56 (×4) | 2.500 | 2.566 | 0.519 | 0.569 | **4.8×** |
| 64→128 @56×56, stride 2 (×1) | 1.245 | 1.288 | 0.253 | 0.261 | **4.9×** |
| 128→128 @28×28 (×3) | 1.409 | 1.440 | 0.443 | 0.467 | **3.2×** |
| 128→256 @28×28, stride 2 (×1) | 0.696 | 0.722 | 0.222 | 0.225 | **3.1×** |
| 256→256 @14×14 (×3) | 0.911 | 0.940 | 0.418 | 0.430 | **2.2×** |
| 256→512 @14×14, stride 2 (×1) | 0.467 | 0.492 | 0.211 | 0.211 | **2.2×** |
| 512→512 @7×7 (×3) | 0.669 | 0.696 | 0.406 | 0.413 | **1.6×** |
| **all 16 binary convolutions** | **21.38** | 21.99 | **6.56** | 6.90 | **3.3×** |

* **Overall:** Bitino's binary convolution is 1.6–4.9× faster than TABv2's on every ReActNet-18 shape, and 3.3× faster
  over the 16 layers.
* **Whole network:** Bitino runs all of ReActNet-18 (float stem, classifier and every float layer between the binary
  convolutions) in 10.42 ms, about half of TABv2's time for the binary convolutions alone.
* **Where the gap comes from:** it is largest on the 56×56 layers, where input preparation dominates.
  * TABv2 reads float NCHW input and compares each value in double precision while building the bit rows.
  * Its GEMM computes one output at a time, without register tiling.
  * The gap shrinks to 1.6× at 7×7, where the GEMM dominates.
* **Batch size:** batch 8, the setting of TABv2's own benchmarks, is not faster per image (2–5 % slower).

## What runs

**TABv2**
* `fpgasystems/FasterTNN` at commit `95de88bc` (2026-02-02).
* The "final" version and BNN mode of its own timing harness (`src/timing_layers.c`).
* It runs its own kernels and data preparation; the only changes are those of `h2h_tabv2.py patch`.
* Built with the flags of its Makefile for Linux x86-64: `gcc -O3 -DAVX2 -march=core-avx2 -mavx2 -mpopcnt`.
* Its timed layer (`bnn_conv_p2`):
  * float NCHW input, binarized against one threshold per image and laid out as bit rows (img2row) in one pass;
  * bitwise GEMM with PReLU;
  * float output.
  * Mean of 20 timed runs after 5 warm-up runs, on random data.
* **Correctness:** TABv2's own test mode (`final bnn test`) passed on all seven shapes, at batch 1 and batch 8. It
  compares the kernel with TABv2's reference direct convolution and aborts on a mismatch.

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
  * The two differ by at most 0.05 ms per layer, so the ratio holds under either definition.

**Pinning and timing**
* Both libraries are pinned to core 4: TABv2 with `taskset -c 4`, Bitino with `--affinity 4`.
* The core runs under the host's frequency setting: powersave governor, 3.2 GHz cap, unchanged during the runs.

## Caveats

* **x86, not a phone.** AVX2 is TABv2's main CPU target and the one its popcount work optimizes, so this is its home
  turf; Bitino's main target is ARM. The ARM comparison (TABv2's Neon kernels vs Bitino on the same phone cores) is
  the `device` step and has not been run yet.
* **Shared machine.** The host was running two unrelated jobs, with about 9 of 32 logical CPUs busy.
  * Both libraries were run alternately, 3 rounds each, and each configuration's best round is kept.
  * Across the 3 rounds, each per-layer time varies by at most 1 % for TABv2 and for unfused Bitino, and by at most
    2.4 % for Bitino as deployed (`raw/`).
* **Different inputs.** TABv2 times random data and Bitino the real network. Binary convolution time does not depend
  on the values.
* **Different timers.** TABv2 reports the mean of its runs (gettimeofday around the layer, including the output
  allocation) and Bitino the per-node profile.
* **Ternary networks are not compared.** TABv2 also runs ternary-activation layers (TNN, TBN, BTN), which Bitino does
  not support; no network in Bitino's zoo uses them.

## What was not done

* **The phone run.** `scripts/h2h_tabv2.sh device` runs it on the OnePlus Open's three core types with the same
  protocol as the daBNN comparison ([comparison-dabnn.md](comparison-dabnn.md)), but it has not been run.
* **End-to-end networks in TABv2.** It has no model format or converter; its paper times layers and synthetic
  networks.
