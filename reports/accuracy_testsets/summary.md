# Full test-set accuracy of the non-ImageNet classifiers (host runtime, stage `all`)

Generated 2026-12-09T14:51:25 by `tools/accuracy_testsets.py` (git f4787d93), runner `build/host/bitino_bench` (sha256 1a7604cf4f8e), default float file `artifacts/<m>/model.bitino` at stage `all`, each model's own evaluation preprocessing.
Top-1 in %, 95 % Wilson interval; delta = measured - published (pt). GLUE: full dev sets (MNLI: dev-matched); MRPC/QQP accuracy (F1 in the notes).

| network | dataset | n | test top-1 | 95 % CI | published | delta | notes |
|---|---|---:|---:|---|---:|---:|---|
| ab-bnn-cifar10-reactnet18 | CIFAR-10 | 10000 | 91.84 | [91.29, 92.36] | 91.94 | -0.10 | first 128: 128/128 = source fp64; exact stage (2026-11-04) 91.85 |
| ab-bnn-cifar10-reactneta | CIFAR-10 | 10000 | 89.41 | [88.79, 90.00] | 89.44 | -0.03 | first 128: 128/128 = source fp64; exact stage (2026-11-04) 89.41 |
| adabin-resnet20-cifar10 | CIFAR-10 | 10000 | 87.99 | [87.34, 88.61] | 88.10 | -0.11 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 87.99 |
| aliasgharshinwari-finn-cnv-w1a1-cifar10 | CIFAR-10 | 10000 | 84.24 | [83.51, 84.94] | 84.24 | +0.00 | 26 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-11-03) 84.24 |
| biper-resnet18-cifar10 | CIFAR-10 | 10000 | 93.38 | [92.88, 93.85] | 93.75 | -0.37 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 93.37 |
| biper-resnet20-cifar10 | CIFAR-10 | 10000 | 86.98 | [86.31, 87.63] | 86.98 | +0.00 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 86.98 |
| biper-vgg-small-cifar10 | CIFAR-10 | 10000 | 92.44 | [91.91, 92.94] | 92.46 | -0.02 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 92.45 |
| bnas-a-cifar10 | CIFAR-10 | 10000 | 92.39 | [91.85, 92.89] | 92.70 | -0.31 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 92.43 |
| bnn-pynq-cnv-w1a1-cifar10 | CIFAR-10 | 10000 | 79.09 | [78.28, 79.88] | 79.54 | -0.45 | 11 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-11-03) 79.09 |
| brevitas-bnn-pynq-cnv-1w1a | CIFAR-10 | 10000 | 84.19 | [83.46, 84.89] | 84.22 | -0.03 | 18 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-11-03) 84.19 |
| fda-bnn-resnet20-cifar10-mindspore | CIFAR-10 | 10000 | 86.61 | [85.93, 87.26] | 86.61 | +0.00 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 86.61 |
| finn-examples-bnn-pynq-cnv-w1a1 | CIFAR-10 | 10000 | 84.19 | [83.46, 84.89] | 84.22 | -0.03 | 18 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-11-03) 84.19 |
| rbnn-resnet18-cifar10 | CIFAR-10 | 10000 | 92.23 | [91.69, 92.74] | 92.20 | +0.03 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 92.23 |
| rbnn-resnet20-bireal-cifar10 | CIFAR-10 | 10000 | 87.81 | [87.15, 88.44] | 87.80 | +0.01 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 87.81 |
| rbnn-resnet20-cifar10 | CIFAR-10 | 10000 | 86.50 | [85.82, 87.16] | 86.50 | +0.00 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 86.50 |
| rbnn-vgg-small-cifar10 | CIFAR-10 | 10000 | 91.26 | [90.69, 91.80] | 91.30 | -0.04 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 91.26 |
| recu-resnet18-cifar10 | CIFAR-10 | 10000 | 93.22 | [92.71, 93.70] | 93.20 | +0.02 | first 128: 128/128 = source fp64; exact stage (2026-11-04) 93.24 |
| recu-resnet20-cifar10 | CIFAR-10 | 10000 | 87.29 | [86.62, 87.93] | 88.00 | -0.71 | first 128: 128/128 = source fp64; exact stage (2026-11-04) 87.29 |
| recu-vgg-small-cifar10 | CIFAR-10 | 10000 | 92.25 | [91.71, 92.76] | 92.25 | +0.00 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 92.25 |
| shuaiz-bireal20-cifar10 | CIFAR-10 | 10000 | 83.19 | [82.44, 83.91] | 83.17 | +0.02 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 83.19 |
| siman-resnet18-cifar10 | CIFAR-10 | 10000 | 92.49 | [91.96, 92.99] | 92.50 | -0.01 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 92.50 |
| siman-resnet20-cifar10 | CIFAR-10 | 10000 | 87.38 | [86.71, 88.02] | 87.40 | -0.02 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 87.35 |
| siman-vgg-small-cifar10 | CIFAR-10 | 10000 | 92.47 | [91.94, 92.97] | 92.50 | -0.03 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 92.47 |
| ab-bnn-cifar100-reactnet18 | CIFAR-100 | 10000 | 69.24 | [68.33, 70.14] | 69.35 | -0.11 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 69.27 |
| ab-bnn-cifar100-reactneta | CIFAR-100 | 10000 | 62.84 | [61.89, 63.78] | 63.23 | -0.39 | first 128: 128/128 = source fp64; exact stage (2026-11-04) 62.83 |
| gsb-deit-s-cifar100-stage2 | CIFAR-100 | 10000 | 70.79 | [69.89, 71.67] | 71.10 | -0.31 | first 128: 123/128 = source fp64; exact stage (2026-11-03) 70.95 |
| bnn-pynq-lfc-w1a1-mnist | MNIST | 10000 | 98.35 | [98.08, 98.58] | 98.35 | +0.00 | first 128: 128/128 = source fp64; exact stage (2026-10-31) 98.35 |
| brevitas-bnn-pynq-lfc-1w1a | MNIST | 10000 | 98.81 | [98.58, 99.00] | 98.88 | -0.07 | 2 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-10-30) 98.81 |
| brevitas-bnn-pynq-sfc-1w1a | MNIST | 10000 | 97.77 | [97.46, 98.04] | 97.81 | -0.04 | 4 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-10-30) 97.77 |
| brevitas-bnn-pynq-tfc-1w1a | MNIST | 10000 | 92.96 | [92.44, 93.45] | 93.17 | -0.21 | 32 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-10-30) 92.96 |
| finn-examples-bnn-pynq-tfc-w1a1 | MNIST | 10000 | 92.96 | [92.44, 93.45] | 92.98 | -0.02 | 32 tied top-1; first 128: 128/128 = source fp64; exact stage (2026-10-31) 92.96 |
| bnn-pynq-cnv-w1a1-gtsrb | GTSRB | 12630 | 95.32 | [94.94, 95.68] | 96.63 | -1.31 | **|delta| > 1 pt**; 8 tied top-1; 141 junk-class predictions; first 128: 128/128 = source fp64; exact stage (2026-10-31) 95.32 |
| finn-examples-cnv-w1a1-gtsrb | GTSRB | 12630 | 95.18 | [94.79, 95.54] | 96.93 | -1.75 | **|delta| > 1 pt**; 17 tied top-1; 81 junk-class predictions; first 128: 128/128 = source fp64; exact stage (2026-10-31) 95.18 |
| bibert-bert-base-mnli | MNLI-m dev | 9815 | 65.25 | [64.30, 66.18] | 66.10 | -0.85 | first 128: 128/128 = source fp64; full dev: 8049/9815 = source fp32 (which scores 65.58); exact stage (2026-11-03) 65.25 |
| bibert-bert-base-mrpc | MRPC dev | 408 | 71.32 | [66.75, 75.50] | 72.50 | -1.18 | **|delta| > 1 pt**; F1 79.86; first 128: 128/128 = source fp64; full dev: 377/408 = source fp32 (which scores 72.06); exact stage (2026-11-03) 71.32 |
| bibert-bert-base-qqp | QQP dev | 40430 | 85.22 | [84.87, 85.56] | 84.80 | +0.42 | F1 80.04; first 128: 128/128 = source fp64; exact stage (2026-11-03) 85.22 |
| bibert-bert-base-sst2 | SST-2 dev | 872 | 87.96 | [85.63, 89.95] | 88.70 | -0.74 | first 128: 128/128 = source fp64; exact stage (2026-11-03) 87.96 |

Agreement notes: `first 128` = top-1 equal to the source framework's float64 reference on the 128-sample conversion-check set; `exact stage (date)` = top-1 of the exact stage `neon` on the same full set in the most recent reports/accuracy run (stage `all` uses fused/optimised float kernels and can flip a few binary activations, e.g. GSB DeiT-S 123/128 and -0.16 pt). `tied top-1` = samples whose largest logit is shared (integer-output FINN/BNN-PYNQ heads); ties go to the lowest class index.

## |delta| > 1 pt

- **bnn-pynq-cnv-w1a1-gtsrb** (-1.31 pt): Different test set and framing. BNN-PYNQ's 3.37 % error is on its own split (bnn/src/training/gtsrb.py): the last 10 % of the shuffled 30-image sign tracks of GTSRB Final_Training plus 10 % of a junk-class folder, each image resized aspect-preserving to 40 px and centre-cropped to 32 px; not the official 12,630-image test set, which is used here as Udacity's whole-image 32x32 resize (test.p). 141 test images (1.1 pt) go to the junk output. The runtime is not the cause: first 128 = source fp64 128/128, and equal to the exact stage.
- **finn-examples-cnv-w1a1-gtsrb** (-1.75 pt): Published number not reproducible as stated. 96.93 % is the trainer's claim in the QONNX model zoo README ('provided by the trainer, not verified through QONNX'), with no test pipeline; finn-examples' own notebook evaluates this same Udacity test.p but records no accuracy. 81 images (0.6 pt) go to the junk output. The runtime is not the cause: first 128 = source fp64 128/128, and equal to the exact stage.
- **bibert-bert-base-mrpc** (-1.18 pt): Sampling noise on 408 pairs (1.18 pt = 5 pairs; the 95 % CI [66.8, 75.5] contains 72.5). The source framework's own fp32 PyTorch run scores 72.06 on the same dev set; BiBERT's sign activations flip between fp32 and fp64, so the fp32 run and the runtime disagree on 31 pairs; the runtime matches the source's fp64 run on all 128 checked pairs.

## Evaluation sets

Each set: SHA-256 = manifest; first 128 records byte-identical to the 128-sample conversion-check set; labels = raw local dataset; per-pixel preprocessings recomputed from the raw pixels.

| set | preprocessing | n | sha256 ok | first 128 = check set | labels = raw | tensor from raw |
|---|---|---:|---|---|---|---|
| cifar10-test-first-10000 (`.cache/data/eval10000_cifar10_norm`) | cifar10_imagenet_norm | 10000 | True | True | True | identical |
| cifar100-test-10000 (`.cache/data/eval10000_cifar100_norm`) | cifar100_imagenet_norm | 10000 | True | True | True | identical |
| cifar10-test-first-10000 (`.cache/data/eval10000_cifar10_brevitas`) | cifar10_totensor | 10000 | True | True | True | identical |
| mnli-dev-matched-9815 (`.cache/data/glue/mnli/dev9815`) | bibert | 9815 | True | True | True | not recomputed (tokenisation; hash + first-128 checks only) |
| mrpc-dev-408 (`.cache/data/glue/mrpc/dev408`) | bibert | 408 | True | True | True | not recomputed (tokenisation; hash + first-128 checks only) |
| qqp-dev-40430 (`.cache/data/glue/qqp/dev40430`) | bibert | 40430 | True | True | True | not recomputed (tokenisation; hash + first-128 checks only) |
| sst2-dev-872 (`.cache/data/sst2/dev872`) | bibert | 872 | True | True | True | not recomputed (tokenisation; hash + first-128 checks only) |
| cifar10-test-first-10000 (`.cache/data/eval10000_cifar10_darts`) | cifar10_darts_norm | 10000 | True | True | True | identical |
| cifar10-test-first-10000 (`.cache/data/eval10000_cifar10_finn`) | cifar10_bnnpynq | 10000 | True | True | True | identical |
| gtsrb-test-udacity32-first-12630 (`.cache/data/eval12630_gtsrb`) | gtsrb_bnnpynq | 12630 | True | True | True | identical |
| mnist-test-first-10000 (`.cache/data/eval10000_mnist_finn`) | mnist_bnnpynq | 10000 | True | True | True | identical |
| mnist-test-first-10000 (`.cache/data/eval10000_mnist_brevitas`) | mnist_totensor | 10000 | True | True | True | identical |
| cifar10-test-first-10000 (`.cache/data/eval10000_cifar10_finn`) | cifar10_pixels | 10000 | True | True | True | identical |
| mnist-test-first-10000 (`.cache/data/eval10000_mnist_finn`) | mnist_pixels | 10000 | True | True | True | identical |
| gtsrb-test-udacity32-first-12630 (`.cache/data/eval12630_gtsrb`) | gtsrb_totensor | 12630 | True | True | True | identical |
| cifar100-test-first-10000-deit224 (`.cache/data/eval10000_cifar100_deit`) | cifar100_deit | 10000 | True | True | True | not recomputed (resize/crop pipeline; hash + first-128 checks only) |
| cifar10-test-first-10000 (`.cache/data/eval10000_cifar10_norm`) | cifar10_bireal_norm | 10000 | True | True | True | identical |

## Published values

- ab-bnn-cifar10-reactnet18: 91.94 (CIFAR-10 top-1 91.94%, 11.18M params (HF card table). The arXiv abstract's 92.30% CIFAR-10 headline is not this released model.; registry/published_accuracy.json)
- ab-bnn-cifar10-reactneta: 89.44 (CIFAR-10 89.44% (HF card); registry/published_accuracy.json)
- adabin-resnet20-cifar10: 88.10 (88.1% (README CIFAR table); checkpoint best_prec1 88.02; registry/published_accuracy.json)
- aliasgharshinwari-finn-cnv-w1a1-cifar10: 84.24 (README: 84.24% validation (float/QAT model), 74.80% measured on PYNQ-Z1 hardware over full test set (gap unexplained by author). Author claims.; registry/published_accuracy.json)
- biper-resnet18-cifar10: 93.75 (93.75% (README, checkpoint, log Best_Prec1); registry/published_accuracy.json)
- biper-resnet20-cifar10: 86.98 (86.98% (README, checkpoint); registry/published_accuracy.json)
- biper-vgg-small-cifar10: 92.46 (README 92.46% (4.66M params); ckpt best_prec1 92.46 (epoch 288) (author claim); registry/published_accuracy.json)
- bnas-a-cifar10: 92.70 (92.70% reported, ~92.39 reproduced (README table); registry/published_accuracy.json)
- bnn-pynq-cnv-w1a1-cifar10: 79.54 (training README: CNV W1A1 test error 20.46% (re-checked); registry/published_accuracy.json)
- brevitas-bnn-pynq-cnv-1w1a: 84.22 (README 84.22% top-1; eval log final Prec@1 84.220 (re-checked); registry/published_accuracy.json)
- fda-bnn-resnet20-cifar10-mindspore: 86.61 (Top-1 86.61%, top-5 99.51% (gitee README eval output). Paper body (Sec. 4 tables) reports 86.20% for ResNet-20; the abstract has no number.; registry/published_accuracy.json)
- finn-examples-bnn-pynq-cnv-w1a1: 84.22 (not stated in the release; registry/published_accuracy.json)
- rbnn-resnet18-cifar10: 92.20 (92.2% (README); checkpoint 92.24; registry/published_accuracy.json)
- rbnn-resnet20-bireal-cifar10: 87.80 (README 87.8% (CIFAR-10, 1000 epochs); ckpt best_prec1 87.82, epoch 981 (author claim); registry/published_accuracy.json)
- rbnn-resnet20-cifar10: 86.50 (86.5% (README); checkpoint 86.51; registry/published_accuracy.json)
- rbnn-vgg-small-cifar10: 91.30 (README 91.3%; ckpt best_prec1 91.27 (epoch 933 of 1000) (author claim); registry/published_accuracy.json)
- recu-resnet18-cifar10: 93.20 (README resnet18_1w1a finetune 93.2% (vanilla 92.8%); ckpt best_prec1 93.24, epoch 533 (author claim); registry/published_accuracy.json)
- recu-resnet20-cifar10: 88.00 (88.0% (README); checkpoint 87.95; registry/published_accuracy.json)
- recu-vgg-small-cifar10: 92.25 (README vgg_small_1w1a: vanilla 92.2 / finetune 93.3; ckpt best_prec1 92.25 (epoch 923), so this file is the VANILLA run although it is the README "finetune" row link (aut; registry/published_accuracy.json)
- shuaiz-bireal20-cifar10: 83.17 (README: BNN 71.70%, XNOR 80.77%, BiReal 83.17% CIFAR-10 (author claim); checkpoint best_top1_acc 83.17 (verified).; registry/published_accuracy.json)
- siman-resnet18-cifar10: 92.50 (README 92.5%; ckpt best_prec1 92.49 (400 epochs) (author claim); registry/published_accuracy.json)
- siman-resnet20-cifar10: 87.40 (README 87.4%; ckpt best_prec1 87.36 (author claim); registry/published_accuracy.json)
- siman-vgg-small-cifar10: 92.50 (README 92.5%; ckpt best_prec1 92.48 (epoch 395/400) (author claim); registry/published_accuracy.json)
- ab-bnn-cifar100-reactnet18: 69.35 (CIFAR-100 69.35% (HF card; matches arXiv abstract); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- ab-bnn-cifar100-reactneta: 63.23 (CIFAR-100 63.23% (HF card); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- gsb-deit-s-cifar100-stage2: 71.10 (CIFAR-100 top-1 71.10% (arXiv 2305.07931 Table 1); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- bnn-pynq-lfc-w1a1-mnist: 98.35 (BNN-PYNQ training README: LFC W1A1 test error 1.65%; registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- brevitas-bnn-pynq-lfc-1w1a: 98.88 (Brevitas bnn_pynq README 98.88% (r0 eval log; r1 eval log 98.81); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- brevitas-bnn-pynq-sfc-1w1a: 97.81 (Brevitas bnn_pynq README 97.81% (r0 and r1 eval logs); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- brevitas-bnn-pynq-tfc-1w1a: 93.17 (Brevitas bnn_pynq README 93.17% (r0 eval log; r1 eval log 92.98); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- finn-examples-bnn-pynq-tfc-w1a1: 92.98 (no claim in the finn-examples release; same weights as Brevitas tfc_1w1a r1 (eval log 92.98%); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- bnn-pynq-cnv-w1a1-gtsrb: 96.63 (BNN-PYNQ training README: test error 3.37%; registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- finn-examples-cnv-w1a1-gtsrb: 96.93 (QONNX model zoo README: CNV_1W1A GTSRB top-1 96.93% (trainer's claim); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- bibert-bert-base-mnli: 66.10 (BiBERT (ICLR 2022) Table 2, no data augmentation: MNLI-m 66.1; registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- bibert-bert-base-mrpc: 72.50 (BiBERT Table 2, no data augmentation: MRPC 72.5 (BiT README BiBERT row); registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- bibert-bert-base-qqp: 84.80 (BiBERT Table 2, no data augmentation: QQP 84.8; registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
- bibert-bert-base-sst2: 88.70 (BiBERT Table 2 / README ablation, no data augmentation: SST-2 88.7; registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py))
