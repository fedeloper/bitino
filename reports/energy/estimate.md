# Estimated CPU energy per inference (OnePlus Open, 1 thread)

Power profile current of the pinned core at the recorded clock x measured latency; energy at an assumed 3.87 V nominal battery voltage. Core current only (no DRAM, other cores or screen). Geometric mean over the models every runtime ran on that core.

| core | clock (GHz) | core current (mA) | runtime | models | geomean energy (mJ) |
|---|---:|---:|---|---:|---:|
| Cortex-X3 | 2.227 | 258 | Bitino | 11 | 12.8 |
| Cortex-X3 | 2.227 | 258 | LCE 0.16 | 11 | 17.3 |
| Cortex-X3 | 2.227 | 258 | TFLite fp32 | 11 | 97.2 |
| Cortex-X3 | 2.227 | 258 | TFLite int8 | 11 | 25.7 |
| Cortex-A715 | 1.786 | 102 | Bitino | 11 | 11.9 |
| Cortex-A715 | 1.786 | 102 | LCE 0.16 | 11 | 13.5 |
| Cortex-A715 | 1.786 | 102 | TFLite fp32 | 11 | 80.7 |
| Cortex-A715 | 1.786 | 102 | TFLite int8 | 11 | 20.8 |
| Cortex-A510 | 2.016 | 51 | Bitino | 11 | 12.9 |
| Cortex-A510 | 2.016 | 51 | LCE 0.16 | 11 | 16.0 |
| Cortex-A510 | 2.016 | 51 | TFLite fp32 | 11 | 93.8 |
| Cortex-A510 | 2.016 | 51 | TFLite int8 | 11 | 24.5 |

Per model (Bitino, mJ per inference):

| model | Cortex-X3 | Cortex-A715 | Cortex-A510 |
|---|---:|---:|---:|
| larq-zoo-binary-alexnet | 5.4 | 5.1 | 5.7 |
| larq-zoo-binary-densenet28 | 21.1 | 19.5 | 21.4 |
| larq-zoo-binary-densenet37 | 24.3 | 22.4 | 24.5 |
| larq-zoo-binary-densenet37-dilated | 44.2 | 40.5 | 44.3 |
| larq-zoo-binary-densenet45 | 32.8 | 30.1 | 32.5 |
| larq-zoo-binary-resnet-e18 | 10.4 | 9.7 | 10.8 |
| larq-zoo-birealnet | 10.3 | 9.6 | 10.6 |
| larq-zoo-quicknet | 7.3 | 6.9 | 7.2 |
| larq-zoo-quicknet-large | 13.2 | 12.4 | 12.9 |
| larq-zoo-quicknet-small | 4.6 | 4.3 | 4.6 |
| larq-zoo-xnornet | 7.8 | 7.4 | 8.2 |
