# Per-layer binary convolution: daBNN vs Bitino (1 thread, pinned)

python3 tools/layer_bench.py run --serial e3698ea7 --tag oneplus-x3 --cpu 7 --abi arm64 --out reports/layers/<date>
  python3 tools/layer_bench.py report --in reports/layers/<date> --md reports/layers/<date>/summary.md

The layers are the ones daBNN's own benchmark registers (benchmark/benchmark.cpp: BM_bnn_bconv_3x3_{64,128,256,
256_s2,512}): a 3x3 binary convolution on an input that is already padded, C_in = C_out, output fp32.
  daBNN : its google-benchmark binary (dabnn_benchmark, the build of scripts/h2h_dabnn.sh), one benchmark per run
          (--benchmark_filter), mean time per iteration (gbench real_time). Input pre-packed bits, raw popcount output.
  Bitino: runtime/tools/bitino_microbench (--op bconv --pad valid, same shape), 1 thread, mean of --iterations after
          --warmup. Input fp32 (so the time includes packing it to bits), output fp32 after the per-channel affine
          epilogue: Bitino does strictly more work per layer than daBNN's kernel.

| core | layer (in -> out) | daBNN ms | Bitino ms | ratio | daBNN G bMAC/s | Bitino G bMAC/s | Bitino kernel | rounds |
|---|---|---:|---:|---:|---:|---:|---|---:|
| moto-a75 | 3x3_64 (58x58x64 -> 56x56x64) | 2.048 | 1.877 | 1.09 | 56.5 | 61.6 | bconv2d.neon_opt | 5/5 |
| moto-a75 | 3x3_128 (30x30x128 -> 28x28x128) | 1.647 | 1.564 | 1.05 | 70.2 | 73.9 | bconv2d.neon_opt | 5/5 |
| moto-a75 | 3x3_256 (16x16x256 -> 14x14x256) | 1.687 | 1.470 | 1.15 | 68.5 | 78.6 | bconv2d.neon_opt | 5/5 |
| moto-a75 | 3x3_256_s2 (16x16x256 -> 7x7x256) | 0.453 | 0.390 | 1.16 | 63.8 | 74.1 | bconv2d.neon_opt | 5/5 |
| moto-a75 | 3x3_512 (9x9x512 -> 7x7x512) | 1.898 | 1.446 | 1.31 | 60.9 | 79.9 | bconv2d.neon_opt | 5/5 |
| oneplus-a510 | 3x3_64 (58x58x64 -> 56x56x64) | 2.958 | 1.974 | 1.50 | 39.1 | 58.5 | bconv2d.neon_opt | 5/5 |
| oneplus-a510 | 3x3_128 (30x30x128 -> 28x28x128) | 2.877 | 1.779 | 1.62 | 40.2 | 65.0 | bconv2d.neon_opt | 5/5 |
| oneplus-a510 | 3x3_256 (16x16x256 -> 14x14x256) | 2.611 | 1.676 | 1.56 | 44.3 | 69.0 | bconv2d.neon_opt | 5/5 |
| oneplus-a510 | 3x3_256_s2 (16x16x256 -> 7x7x256) | 0.735 | 0.444 | 1.66 | 39.3 | 65.1 | bconv2d.neon_opt | 5/5 |
| oneplus-a510 | 3x3_512 (9x9x512 -> 7x7x512) | 2.931 | 1.611 | 1.82 | 39.4 | 71.8 | bconv2d.neon_opt | 5/5 |
| oneplus-a715 | 3x3_64 (58x58x64 -> 56x56x64) | 1.183 | 0.971 | 1.22 | 97.7 | 119.1 | bconv2d.neon_opt | 5/5 |
| oneplus-a715 | 3x3_128 (30x30x128 -> 28x28x128) | 0.920 | 0.865 | 1.06 | 125.7 | 133.7 | bconv2d.neon_opt | 5/5 |
| oneplus-a715 | 3x3_256 (16x16x256 -> 14x14x256) | 0.924 | 0.817 | 1.13 | 125.0 | 141.6 | bconv2d.neon_opt | 5/5 |
| oneplus-a715 | 3x3_256_s2 (16x16x256 -> 7x7x256) | 0.245 | 0.213 | 1.15 | 117.8 | 135.8 | bconv2d.neon_opt | 5/5 |
| oneplus-a715 | 3x3_512 (9x9x512 -> 7x7x512) | 0.982 | 0.796 | 1.23 | 117.8 | 145.2 | bconv2d.neon_opt | 5/5 |
| oneplus-x3 | 3x3_64 (58x58x64 -> 56x56x64) | 0.567 | 0.398 | 1.42 | 204.0 | 290.5 | bconv2d.neon_opt | 5/5 |
| oneplus-x3 | 3x3_128 (30x30x128 -> 28x28x128) | 0.419 | 0.355 | 1.18 | 276.1 | 325.6 | bconv2d.neon_opt | 5/5 |
| oneplus-x3 | 3x3_256 (16x16x256 -> 14x14x256) | 0.417 | 0.334 | 1.25 | 277.1 | 345.9 | bconv2d.neon_opt | 5/5 |
| oneplus-x3 | 3x3_256_s2 (16x16x256 -> 7x7x256) | 0.118 | 0.088 | 1.34 | 245.5 | 329.9 | bconv2d.neon_opt | 5/5 |
| oneplus-x3 | 3x3_512 (9x9x512 -> 7x7x512) | 0.472 | 0.325 | 1.45 | 244.8 | 355.4 | bconv2d.neon_opt | 5/5 |
| redmi-a53 | 3x3_64 (58x58x64 -> 56x56x64) | 125.556 | 4.147 | 30.28 | 0.9 | 27.9 | bconv2d.neon_opt | 5/5 |
| redmi-a53 | 3x3_128 (30x30x128 -> 28x28x128) | 111.772 | 3.533 | 31.64 | 1.0 | 32.7 | bconv2d.neon_opt | 5/5 |
| redmi-a53 | 3x3_256 (16x16x256 -> 14x14x256) | 106.311 | 2.903 | 36.63 | 1.1 | 39.8 | bconv2d.neon_opt | 5/5 |
| redmi-a53 | 3x3_256_s2 (16x16x256 -> 7x7x256) | 26.574 | 0.796 | 33.38 | 1.1 | 36.3 | bconv2d.neon_opt | 5/5 |
| redmi-a53 | 3x3_512 (9x9x512 -> 7x7x512) | 102.611 | 2.992 | 34.29 | 1.1 | 38.6 | bconv2d.neon_opt | 5/5 |

Runs per core (used = ok, on the pinned core, round at the reference cap and thermal status 0):

* moto-a75: moto e13 cpu7 (arm64), reference cap 1612000 kHz, 50/50 runs used, 0 throttled rounds
* oneplus-a510: CPH2551 cpu0 (arm64), reference cap 2016000 kHz, 50/50 runs used, 0 throttled rounds
* oneplus-a715: CPH2551 cpu4 (arm64), reference cap 1785600 kHz, 50/50 runs used, 0 throttled rounds
* oneplus-x3: CPH2551 cpu7 (arm64), reference cap 2227200 kHz, 50/50 runs used, 0 throttled rounds
* redmi-a53: M2006C3LG cpu0 (armv7), reference cap 2001000 kHz, 50/50 runs used, 0 throttled rounds
