#!/usr/bin/env python3
"""Full test-set (GLUE: full dev-set) top-1 of the zoo's non-ImageNet classifiers on the x86-64 host runtime,
compared with each network's published accuracy.

Scope: every model of registry/recipes.json whose evaluation set is CIFAR-10, CIFAR-100, MNIST, GTSRB or a GLUE task
(BiBERT). The ImageNet classifiers are covered by tools/accuracy_full_val.py; the face/speech embedding,
deepfake and image-to-image models have no comparable top-1 here.

Configuration: artifacts/<m>/model.bitino (the default float file) at stage `all`, build/host/bitino_bench.

Inputs: the full-set tensors of .cache/data (the same builders as the 128-sample conversion checks:
tools/eval_sets/*.py, tools/build_glue_eval.py), each in the model's own evaluation preprocessing
(registry/recipes.json eval.preprocess). Before a set is used it is checked:
  * file SHA-256 == its manifest entry;
  * its first 128 records are byte-identical to the 128-sample set the conversion was verified on
    (registry/recipes.json eval.dir);
  * labels == the labels read from the raw local dataset (CIFAR-10 test_batch, CIFAR-100 test, MNIST t10k, GTSRB
    test.p; GLUE: labels.i32 hash), and the raw file hashes == the manifest's source hashes;
  * where the preprocessing is a pure per-pixel map (everything but cifar100_deit and the BiBERT tokenisation),
    the whole tensor is recomputed from the raw local pixels and must be byte-identical.

Each model runs in chunks of --chunk samples (one bitino_bench process per chunk, --threads threads, at most
--workers processes); per-chunk logits are cached in .cache/accuracy_testsets/results/<model>/ (keyed by model file,
bench binary, stage, eval-set hash and chunk size), so `run` resumes. --chunk-mb bounds the input bytes per chunk. Run the whole thing under one memory cap:

  scripts/capped.sh 16G nice -n 10 python3 tools/accuracy_testsets.py run --workers 8 --threads 2

Outputs: reports/accuracy_testsets/summary.json and summary.md (`summarize`, also called at the end of `run`).
Statistics: top-1 with a 95 % Wilson interval (tools/accuracy_eval.py wilson); delta = measured - published.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS = os.path.join(ROOT, "tools")
HOME = os.path.expanduser("~")
RAW_ROOT = os.environ.get("BITINO_RAW_DATA", HOME)   # where the raw CIFAR-10 / MNIST downloads live
DATA = os.path.join(ROOT, ".cache", "data")
WORK = os.path.join(ROOT, ".cache", "accuracy_testsets")
OUT = os.path.join(ROOT, "reports", "accuracy_testsets")
BENCH = os.path.join(ROOT, "build", "host", "bitino_bench")
STAGE = "all"

sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, "eval_sets"))
from accuracy_eval import wilson  # noqa: E402
from _brevitas_common import read_idx, safe_unpickle  # noqa: E402

# 128-sample conversion-check set (recipes.json eval.dir) -> full set, dataset tag
FULL = {
    "eval128_cifar10_norm": ("eval10000_cifar10_norm", "CIFAR-10"),
    "eval128_cifar10_brevitas": ("eval10000_cifar10_brevitas", "CIFAR-10"),
    "eval128_cifar10_darts": ("eval10000_cifar10_darts", "CIFAR-10"),
    "eval128_cifar10_finn": ("eval10000_cifar10_finn", "CIFAR-10"),
    "eval128_cifar100_norm": ("eval10000_cifar100_norm", "CIFAR-100"),
    "eval128_cifar100_deit": ("eval10000_cifar100_deit", "CIFAR-100"),
    "eval128_mnist_brevitas": ("eval10000_mnist_brevitas", "MNIST"),
    "eval128_mnist_finn": ("eval10000_mnist_finn", "MNIST"),
    "eval128_gtsrb": ("eval12630_gtsrb", "GTSRB"),
    "glue/mnli/eval128": ("glue/mnli/dev9815", "MNLI-m dev"),
    "glue/mrpc/eval128": ("glue/mrpc/dev408", "MRPC dev"),
    "glue/qqp/eval128": ("glue/qqp/dev40430", "QQP dev"),
    "sst2/eval128": ("sst2/dev872", "SST-2 dev"),
}

# Raw local datasets (read only; hashes must equal the manifests' source_files)
RAW = {
    "cifar10": os.path.join(RAW_ROOT, "bnnnew", "cifar-10-batches-py", "test_batch"),
    "cifar100": os.path.join(DATA, "cifar100", "cifar-100-python", "test"),
    "mnist_images": os.path.join(RAW_ROOT, "data", "MNIST", "raw", "t10k-images-idx3-ubyte.gz"),
    "mnist_labels": os.path.join(RAW_ROOT, "data", "MNIST", "raw", "t10k-labels-idx1-ubyte.gz"),
    "gtsrb_zip": os.path.join(DATA, "gtsrb_udacity_raw", "traffic-signs-data.zip"),
}

# Published accuracy (%) for the models that registry/published_accuracy.json does not list (it covers the 23 CIFAR-10
# networks). Values are the curated author claims of registry/models.json reported_metrics and
# results/models/<m>.json accuracy.headline.author_claim.
PUBLISHED_EXTRA = {
    "ab-bnn-cifar100-reactnet18": (69.35, "CIFAR-100 69.35% (HF card; matches arXiv abstract)"),
    "ab-bnn-cifar100-reactneta": (63.23, "CIFAR-100 63.23% (HF card)"),
    "gsb-deit-s-cifar100-stage2": (71.10, "CIFAR-100 top-1 71.10% (arXiv 2305.07931 Table 1)"),
    "bnn-pynq-lfc-w1a1-mnist": (98.35, "BNN-PYNQ training README: LFC W1A1 test error 1.65%"),
    "brevitas-bnn-pynq-lfc-1w1a": (98.88, "Brevitas bnn_pynq README 98.88% (r0 eval log; r1 eval log 98.81)"),
    "brevitas-bnn-pynq-sfc-1w1a": (97.81, "Brevitas bnn_pynq README 97.81% (r0 and r1 eval logs)"),
    "brevitas-bnn-pynq-tfc-1w1a": (93.17, "Brevitas bnn_pynq README 93.17% (r0 eval log; r1 eval log 92.98)"),
    "finn-examples-bnn-pynq-tfc-w1a1": (92.98, "no claim in the finn-examples release; same weights as Brevitas "
                                               "tfc_1w1a r1 (eval log 92.98%)"),
    "bnn-pynq-cnv-w1a1-gtsrb": (96.63, "BNN-PYNQ training README: test error 3.37%"),
    "finn-examples-cnv-w1a1-gtsrb": (96.93, "QONNX model zoo README: CNV_1W1A GTSRB top-1 96.93% (trainer's claim)"),
    "bibert-bert-base-mnli": (66.1, "BiBERT (ICLR 2022) Table 2, no data augmentation: MNLI-m 66.1"),
    "bibert-bert-base-mrpc": (72.5, "BiBERT Table 2, no data augmentation: MRPC 72.5 (BiT README BiBERT row)"),
    "bibert-bert-base-qqp": (84.8, "BiBERT Table 2, no data augmentation: QQP 84.8"),
    "bibert-bert-base-sst2": (88.7, "BiBERT Table 2 / README ablation, no data augmentation: SST-2 88.7"),
}

# Diagnoses of the |delta| > 1 pt rows (checked against the source code / release notes in .cache/repos).
DIAGNOSIS = {
    "bnn-pynq-cnv-w1a1-gtsrb": (
        "Different test set and framing. BNN-PYNQ's 3.37 % error is on its own split (bnn/src/training/gtsrb.py): "
        "the last 10 % of the shuffled 30-image sign tracks of GTSRB Final_Training plus 10 % of a junk-class folder, "
        "each image resized aspect-preserving to 40 px and centre-cropped to 32 px; not the official 12,630-image test "
        "set, which is used here as Udacity's whole-image 32x32 resize (test.p). 141 test images (1.1 pt) go to the "
        "junk output. The runtime is not the cause: first 128 = source fp64 128/128, and equal to the exact stage."),
    "finn-examples-cnv-w1a1-gtsrb": (
        "Published number not reproducible as stated. 96.93 % is the trainer's claim in the QONNX model zoo README "
        "('provided by the trainer, not verified through QONNX'), with no test pipeline; finn-examples' own notebook "
        "evaluates this same Udacity test.p but records no accuracy. 81 images (0.6 pt) go to the junk output. The "
        "runtime is not the cause: first 128 = source fp64 128/128, and equal to the exact stage."),
    "bibert-bert-base-mrpc": (
        "Sampling noise on 408 pairs (1.18 pt = 5 pairs; the 95 % CI [66.8, 75.5] contains 72.5). The source framework's "
        "own fp32 PyTorch run scores 72.06 on the same dev set; BiBERT's sign activations flip between fp32 and fp64, so "
        "the fp32 run and the runtime disagree on 31 pairs; the runtime matches the source's fp64 run on all 128 checked pairs."),
}

# Per-pixel preprocessings recomputed from the raw pixels (float32 IEEE ops as the builders and torchvision).
_IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
_NORM = {"cifar10_imagenet_norm": _IMNET, "cifar100_imagenet_norm": _IMNET,
         "cifar10_bireal_norm": ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
         "cifar10_darts_norm": ([0.49139968, 0.48215827, 0.44653124], [0.24703233, 0.24348505, 0.26158768])}


def recompute(pre: str, u8: np.ndarray) -> np.ndarray | None:
    """u8: NHWC uint8 raw pixels. Returns the float32 NHWC tensor of `pre`, or None if not a per-pixel map."""
    if pre in _NORM:
        m, s = (np.asarray(v, np.float32) for v in _NORM[pre])
        return ((u8.astype(np.float32) / np.float32(255.0) - m) / s).astype(np.float32)
    if pre in ("cifar10_totensor", "mnist_totensor", "gtsrb_totensor"):
        return (u8.astype(np.float32) / np.float32(255.0)).astype(np.float32)
    if pre in ("cifar10_pixels", "mnist_pixels"):
        return u8.astype(np.float32)
    if pre == "cifar10_bnnpynq":
        return (np.float32(2.0 / 255.0) * u8.astype(np.float32) - np.float32(1.0)).astype(np.float32)
    if pre == "mnist_bnnpynq":
        return np.where(u8 >= 128, 1.0, -1.0).astype(np.float32)
    if pre == "gtsrb_bnnpynq":
        return (2.0 * (u8.astype(np.float64) / 255.0) - 1.0).astype(np.float32)
    return None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rel(p: str) -> str:
    p = os.path.abspath(p)
    if p.startswith(ROOT + os.sep):
        return os.path.relpath(p, ROOT)
    return p.replace(HOME, "~", 1) if p.startswith(HOME) else p


# --------------------------------------------------------------------------------------------------- models
def num_classes(e: dict) -> int:
    va = e.get("validate_args", [])
    return int(va[va.index("--num-classes") + 1])


def models(only: list[str] | None = None) -> list[dict]:
    rec = json.load(open(os.path.join(ROOT, "registry", "recipes.json")))["recipes"]
    pub = json.load(open(os.path.join(ROOT, "registry", "published_accuracy.json")))["models"]
    out = []
    for m, r in sorted(rec.items()):
        e = r["eval"]
        if e["dir"] not in FULL or (only and m not in only):
            continue
        full, ds = FULL[e["dir"]]
        if m in pub:
            p, src = pub[m]["top1"], (pub[m].get("source_text") or pub[m].get("note") or "registry/published_accuracy.json")
            psrc = "registry/published_accuracy.json"
        else:
            p, src = PUBLISHED_EXTRA[m]
            psrc = "registry/models.json reported_metrics / results/models author_claim (curated in tools/accuracy_testsets.py)"
        out.append({"model": m, "dataset": ds, "eval128_dir": e["dir"], "full_dir": full, "preprocess": e["preprocess"],
                    "classes": num_classes(e), "file": os.path.join("artifacts", m, "model.bitino"),
                    "published_top1": float(p), "published_text": src, "published_source": psrc})
    return out


# ------------------------------------------------------------------------------------------------- eval sets
def set_info(full_dir: str, pre: str) -> dict:
    d = os.path.join(DATA, full_dir)
    man = json.load(open(os.path.join(d, "manifest.json")))
    ent = man["preprocessing"][pre]
    n = ent["shape"][0]
    if isinstance(man.get("samples"), list):
        labels = np.array([s["label"] for s in man["samples"]], np.int64)
    else:  # GLUE full dev sets: labels.i32
        labels = np.fromfile(os.path.join(d, "labels.i32"), np.int32).astype(np.int64)
    assert len(labels) == n, (full_dir, len(labels), n)
    path = os.path.join(d, ent["file"])
    size = os.path.getsize(path)
    assert size % n == 0, (path, size, n)
    return {"dir": d, "manifest": man, "entry": ent, "n": n, "labels": labels, "path": path, "rec_bytes": size // n}


def raw_dataset(kind: str, man: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """(NHWC uint8 images, labels, {file: sha256}) from the raw local files; hashes checked against the manifest."""
    if kind == "cifar10":
        raw = open(RAW["cifar10"], "rb").read()
        assert sha256_bytes(raw) == man["source_files"]["test_batch"]["sha256"], "CIFAR-10 test_batch hash"
        d = safe_unpickle(raw)
        x = np.asarray(d[b"data"], np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return x, np.asarray(d[b"labels"], np.int64), {rel(RAW["cifar10"]): sha256_bytes(raw)}
    if kind == "cifar100":
        raw = open(RAW["cifar100"], "rb").read()
        assert sha256_bytes(raw) == man["source_files"]["test"]["sha256"], "CIFAR-100 test hash"
        d = safe_unpickle(raw)
        x = np.asarray(d[b"data"], np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        return x, np.asarray(d[b"fine_labels"], np.int64), {rel(RAW["cifar100"]): sha256_bytes(raw)}
    if kind == "mnist":
        hs = {}
        for k, name in (("mnist_images", "t10k-images-idx3-ubyte.gz"), ("mnist_labels", "t10k-labels-idx1-ubyte.gz")):
            hs[rel(RAW[k])] = sha256_file(RAW[k])
            assert hs[rel(RAW[k])] == man["source_files"][name]["sha256"], f"MNIST {name} hash"
        x = read_idx(gzip.decompress(open(RAW["mnist_images"], "rb").read()))[..., None]
        y = read_idx(gzip.decompress(open(RAW["mnist_labels"], "rb").read())).astype(np.int64)
        return x, y, hs
    if kind == "gtsrb":
        zh = sha256_file(RAW["gtsrb_zip"])
        assert zh == man["source_files"]["traffic-signs-data.zip"]["sha256"], "GTSRB zip hash"
        raw = zipfile.ZipFile(RAW["gtsrb_zip"]).read("test.p")
        assert sha256_bytes(raw) == man["source_files"]["test.p"]["sha256"], "GTSRB test.p hash"
        d = {(k.decode() if isinstance(k, bytes) else k): v for k, v in safe_unpickle(raw).items()}
        return (np.asarray(d["features"], np.uint8), np.asarray(d["labels"]).astype(np.int64),
                {rel(RAW["gtsrb_zip"]): zh})
    raise KeyError(kind)


def raw_kind(full_dir: str) -> str | None:
    for k in ("cifar100", "cifar10", "mnist", "gtsrb"):
        if k in full_dir:
            return k
    return None


def verify_set(full_dir: str, pre: str, eval128_dir: str) -> dict:
    s = set_info(full_dir, pre)
    man, ent = s["manifest"], s["entry"]
    res = {"eval_set": man["name"], "dir": rel(s["dir"]), "file": rel(s["path"]), "n": s["n"],
           "definition": ent.get("definition"), "limitations_recorded": man.get("limitations")}
    h = sha256_file(s["path"])
    res["sha256"] = h
    res["sha256_matches_manifest"] = h == ent["sha256"]
    # first 128 records == the conversion-check set
    m128 = json.load(open(os.path.join(DATA, eval128_dir, "manifest.json")))
    e128 = m128["preprocessing"][pre]
    a = np.fromfile(os.path.join(DATA, eval128_dir, e128["file"]), np.uint8)
    b = np.fromfile(s["path"], np.uint8, count=a.size)
    res["first128_identical_to"] = rel(os.path.join(DATA, eval128_dir, e128["file"]))
    res["first128_identical"] = bool(a.size == 128 * s["rec_bytes"] and np.array_equal(a, b))
    l128 = np.array([x["label"] for x in m128["samples"]], np.int64) if isinstance(m128.get("samples"), list) else \
        np.fromfile(os.path.join(DATA, eval128_dir, "labels.i32"), np.int32)
    res["first128_labels_identical"] = bool(np.array_equal(l128, s["labels"][:128]))
    kind = raw_kind(full_dir)
    if kind:
        x, y, hs = raw_dataset(kind, man)
        res["raw_source"] = hs
        res["labels_match_raw"] = bool(len(y) == s["n"] and np.array_equal(y, s["labels"]))
        t = recompute(pre, x)
        if t is not None:
            got = np.fromfile(s["path"], np.float32).reshape(t.shape)
            res["tensor_recomputed_from_raw"] = "identical" if np.array_equal(got, t) else \
                f"DIFFERS (max abs {float(np.max(np.abs(got - t))):.3g})"
        else:
            res["tensor_recomputed_from_raw"] = "not recomputed (resize/crop pipeline; hash + first-128 checks only)"
    else:  # GLUE: labels.i32 / inputs hashes recorded in the manifest
        files = man.get("files", {})
        res["labels_sha256_matches_manifest"] = sha256_file(os.path.join(s["dir"], "labels.i32")) == files.get("labels.i32")
        res["raw_source"] = man.get("source")
        res["labels_match_raw"] = res["labels_sha256_matches_manifest"]
        res["tensor_recomputed_from_raw"] = "not recomputed (tokenisation; hash + first-128 checks only)"
    ok = res["sha256_matches_manifest"] and res["first128_identical"] and res["first128_labels_identical"] and \
        res["labels_match_raw"] and not str(res["tensor_recomputed_from_raw"]).startswith("DIFFERS")
    res["ok"] = bool(ok)
    return res


# ----------------------------------------------------------------------------------------------------- run
def chunk_dir(m: str) -> str:
    return os.path.join(WORK, "results", m)


def run_chunk(job: dict) -> str:
    tmp = os.path.join(WORK, "tmp")
    os.makedirs(tmp, exist_ok=True)
    base = os.path.join(tmp, f"{job['model']}_c{job['c']:03d}")
    with open(job["path"], "rb") as f:
        f.seek(job["lo"] * job["rec_bytes"])
        buf = f.read((job["hi"] - job["lo"]) * job["rec_bytes"])
    with open(base + ".in", "wb") as f:
        f.write(buf)
    in_sha = sha256_bytes(buf)
    del buf
    try:
        env = dict(os.environ, OMP_NUM_THREADS=str(job["threads"]))
        r = subprocess.run([BENCH, "--model", job["file"], "--inputs", base + ".in", "--outputs", base + ".out",
                            "--stage", STAGE, "--threads", str(job["threads"]), "--warmup", "0", "--iterations", "1"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{job['model']} chunk {job['c']}: bench exit {r.returncode}: {r.stderr[-800:]}")
        out = np.fromfile(base + ".out", np.float32)
        n = job["hi"] - job["lo"]
        out = out.reshape(n, -1)
        np.savez(job["dst"] + ".tmp.npz", logits=out, lo=job["lo"], hi=job["hi"], input_sha256=in_sha,
                 key=json.dumps(job["key"]))
        os.replace(job["dst"] + ".tmp.npz", job["dst"])
    finally:
        for ext in (".in", ".out"):
            try:
                os.remove(base + ext)
            except FileNotFoundError:
                pass
    return f"{job['model']} c{job['c']:03d} [{job['lo']},{job['hi']})"


def cmd_run(a) -> int:
    os.makedirs(WORK, exist_ok=True)
    ms = models(a.models)
    bench_sha = sha256_file(BENCH)
    checks = {}
    jobs = []
    for m in ms:
        k = (m["full_dir"], m["preprocess"])
        if k not in checks:
            checks[k] = verify_set(m["full_dir"], m["preprocess"], m["eval128_dir"])
            print(f"set {k}: ok={checks[k]['ok']} recompute={checks[k]['tensor_recomputed_from_raw']}", flush=True)
        if not checks[k]["ok"]:
            print(f"ERROR: eval set check failed for {k}: {json.dumps(checks[k], indent=1)}", file=sys.stderr)
            return 3
        s = set_info(*k)
        chunk = min(a.chunk, max(64, a.chunk_mb * (1 << 20) // s["rec_bytes"]))  # bounds RAM per chunk (224x224 sets)
        key = {"model_sha256": sha256_file(os.path.join(ROOT, m["file"])), "bench_sha256": bench_sha, "stage": STAGE,
               "set_sha256": checks[k]["sha256"], "chunk": chunk}
        os.makedirs(chunk_dir(m["model"]), exist_ok=True)
        json.dump(key, open(os.path.join(chunk_dir(m["model"]), "key.json.new"), "w"), indent=1)
        kp = os.path.join(chunk_dir(m["model"]), "key.json")
        if os.path.exists(kp) and json.load(open(kp)) != key:  # stale cache (model/bench/set changed)
            for f in os.listdir(chunk_dir(m["model"])):
                if f.endswith(".npz"):
                    os.remove(os.path.join(chunk_dir(m["model"]), f))
        os.replace(kp + ".new", kp)
        for c, lo in enumerate(range(0, s["n"], chunk)):
            dst = os.path.join(chunk_dir(m["model"]), f"c{c:03d}.npz")
            if not os.path.exists(dst):
                jobs.append({"model": m["model"], "file": m["file"], "path": s["path"], "rec_bytes": s["rec_bytes"],
                             "lo": lo, "hi": min(s["n"], lo + chunk), "c": c, "dst": dst, "threads": a.threads,
                             "key": key})
    json.dump({f"{k[0]}|{k[1]}": v for k, v in checks.items()}, open(os.path.join(WORK, "set_checks.json"), "w"), indent=1)
    # heavy chunks first (largest records), so the long tail is short
    jobs.sort(key=lambda j: -j["rec_bytes"] * (j["hi"] - j["lo"]) * (100 if "bibert" in j["model"] else 1))
    print(f"{len(jobs)} chunks to run, workers {a.workers} x threads {a.threads}", flush=True)
    t0 = datetime.datetime.now()
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_chunk, j) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            print(f"[{i + 1}/{len(jobs)}] {f.result()}  ({(datetime.datetime.now() - t0).total_seconds():.0f} s)", flush=True)
    return cmd_summarize(a)


# ----------------------------------------------------------------------------------------------- summarize
def f1_binary(pred: np.ndarray, lab: np.ndarray) -> float:
    tp = int(np.sum((pred == 1) & (lab == 1)))
    fp = int(np.sum((pred == 1) & (lab == 0)))
    fn = int(np.sum((pred == 0) & (lab == 1)))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def earlier_exact(m: str) -> dict | None:
    """Top-1 of the exact stage (neon) on the same full set from an earlier reports/accuracy run, for context."""
    d = os.path.join(ROOT, "reports", "accuracy")
    best = None
    for f in os.listdir(d):
        if f.startswith(m + "_exact_vs_") and f.endswith(".json"):
            r = json.load(open(os.path.join(d, f)))
            ca = r["configs"]["a"]
            if ca["spec"] in (f"artifacts/{m}/model.bitino:neon", "model.bitino:neon") and r["n"] >= 400:
                t = os.path.getmtime(os.path.join(d, f))
                if best is None or t > best[0]:  # the most recent run
                    best = (t, {"report": rel(os.path.join(d, f)), "eval_set": r["eval_set"], "n": r["n"],
                                "top1": round(100 * ca["top1"], 2), "runner": ca.get("runner"),
                                "date": datetime.date.fromtimestamp(t).isoformat()})
    return best[1] if best else None


def cmd_summarize(a) -> int:
    checks = json.load(open(os.path.join(WORK, "set_checks.json")))
    rows, skipped = [], []
    for m in models(a.models):
        k = f"{m['full_dir']}|{m['preprocess']}"
        cd = chunk_dir(m["model"])
        if k not in checks or not os.path.exists(os.path.join(cd, "key.json")):
            skipped.append({"model": m["model"], "reason": "not run"})
            continue
        s = set_info(m["full_dir"], m["preprocess"])
        key = json.load(open(os.path.join(cd, "key.json")))
        nch = -(-s["n"] // key["chunk"])
        parts = [os.path.join(cd, f"c{c:03d}.npz") for c in range(nch)]
        if not all(os.path.exists(p) for p in parts):
            skipped.append({"model": m["model"], "reason": f"incomplete ({sum(map(os.path.exists, parts))}/{nch} chunks)"})
            continue
        logits = np.concatenate([np.load(p)["logits"] for p in parts])
        assert logits.shape[0] == s["n"]
        out_dim = logits.shape[1]
        lg = logits[:, :m["classes"]]
        pred = lg.argmax(1)
        top = lg.max(1, keepdims=True)
        ties = int(np.sum(np.sum(lg == top, axis=1) > 1))
        lab = s["labels"]
        k1 = int(np.sum(pred == lab))
        n = s["n"]
        top1 = 100 * k1 / n
        ci = [100 * v for v in wilson(k1, n)]
        row = {"model": m["model"], "dataset": m["dataset"], "eval_set": checks[k]["eval_set"], "n": n,
               "preprocess": m["preprocess"], "classes": m["classes"], "output_dim": out_dim,
               "file": m["file"], "file_sha256": key["model_sha256"], "stage": STAGE,
               "correct": k1, "top1": round(top1, 2), "top1_ci95": [round(ci[0], 2), round(ci[1], 2)],
               "published_top1": m["published_top1"], "published_text": m["published_text"],
               "published_source": m["published_source"],
               "delta_pt": round(top1 - m["published_top1"], 2),
               "published_in_ci95": bool(ci[0] <= m["published_top1"] <= ci[1]),
               "tied_top1_samples": ties}
        if m["dataset"] in ("MRPC dev", "QQP dev"):
            row["f1"] = round(100 * f1_binary(pred, lab), 2)
            row["metric_note"] = ("BiBERT's utils_glue reports acc and F1 for MRPC/QQP; the published value is compared "
                                  "with accuracy")
        if m["dataset"] == "GTSRB":
            row["junk_class_predictions"] = int(np.sum(pred == 43))
        # agreement with the source framework on the 128-sample check set (reference logits recorded at conversion:
        # float64 run of the source model, the reference the exact stage is validated against; fp32 run for context.
        # Binary activations make fp32 vs fp64 sign flips visible, e.g. BiBERT MNLI fp32 vs fp64 agree on 94/128.)
        for tag, fn, dt in (("f64", "reference_logits_f64.f64", np.float64), ("f32", "reference_logits.f32", np.float32)):
            ref = os.path.join(ROOT, "artifacts", m["model"], fn)
            if os.path.exists(ref):
                r = np.fromfile(ref, dt)
                if r.size % 128 == 0 and r.size // 128 >= m["classes"]:
                    rp = r.reshape(128, -1)[:, :m["classes"]].argmax(1)
                    row[f"first128_top1_agreement_with_source_{tag}"] = int(np.sum(rp == pred[:128]))
        reff = os.path.join(ROOT, "artifacts", m["model"], "reference_logits_full_dev.f32")
        if os.path.exists(reff):
            r = np.fromfile(reff, np.float32)
            if r.size == n * m["classes"]:
                rp = r.reshape(n, -1).argmax(1)
                row["full_top1_agreement_with_source_f32"] = {
                    "file": rel(reff), "agree": int(np.sum(rp == pred)), "n": n,
                    "source_top1": round(100 * float(np.mean(rp == lab)), 2),
                    "note": "source framework (PyTorch fp32, batched) on the full dev set, from tools/convert_bibert.py"}
        if m["model"] in DIAGNOSIS:
            row["diagnosis"] = DIAGNOSIS[m["model"]]
        ee = earlier_exact(m["model"])
        if ee:
            row["earlier_exact_stage_run"] = ee
        rows.append(row)
    os.makedirs(OUT, exist_ok=True)
    order = ["CIFAR-10", "CIFAR-100", "MNIST", "GTSRB", "MNLI-m dev", "MRPC dev", "QQP dev", "SST-2 dev"]
    rows.sort(key=lambda r: (order.index(r["dataset"]), r["model"]))
    summary = {
        "schema": "bitino.accuracy_testsets.v1",
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "tool": "tools/accuracy_testsets.py",
        "runner": {"bench": rel(BENCH), "bench_sha256": sha256_file(BENCH), "stage": STAGE,
                   "host": f"{platform.machine()} {platform.processor() or ''}".strip(),
                   "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                              text=True).stdout.strip()},
        "about": ("Full test-set top-1 (GLUE: full dev set) of the zoo's non-ImageNet classifiers: default float file "
                  "artifacts/<m>/model.bitino at stage `all` on the x86-64 host runtime, each model's own evaluation "
                  "preprocessing (registry/recipes.json eval.preprocess). 95 % Wilson intervals; delta = measured - "
                  "published. Top-1 = argmax over the first `classes` outputs, ties to the lowest index."),
        "eval_set_checks": checks,
        "models": rows,
        "skipped": skipped,
    }
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    write_md(summary)
    print(f"wrote {rel(os.path.join(OUT, 'summary.json'))} and summary.md ({len(rows)} models, {len(skipped)} skipped)")
    return 0


def write_md(s: dict) -> None:
    L = ["# Full test-set accuracy of the non-ImageNet classifiers (host runtime, stage `all`)", "",
         f"Generated {s['generated']} by `{s['tool']}` (git {s['runner']['git_head'][:8]}), runner "
         f"`{s['runner']['bench']}` (sha256 {s['runner']['bench_sha256'][:12]}), "
         "default float file `artifacts/<m>/model.bitino` at stage `all`, each model's own evaluation preprocessing.",
         "Top-1 in %, 95 % Wilson interval; delta = measured - published (pt). GLUE: full dev sets "
         "(MNLI: dev-matched); MRPC/QQP accuracy (F1 in the notes).", "",
         "| network | dataset | n | test top-1 | 95 % CI | published | delta | notes |",
         "|---|---|---:|---:|---|---:|---:|---|"]
    for r in s["models"]:
        notes = []
        if abs(r["delta_pt"]) > 1:
            notes.append("**|delta| > 1 pt**")
        if "f1" in r:
            notes.append(f"F1 {r['f1']:.2f}")
        if r.get("tied_top1_samples"):
            notes.append(f"{r['tied_top1_samples']} tied top-1")
        if r.get("junk_class_predictions"):
            notes.append(f"{r['junk_class_predictions']} junk-class predictions")
        if "first128_top1_agreement_with_source_f64" in r:
            notes.append(f"first 128: {r['first128_top1_agreement_with_source_f64']}/128 = source fp64")
        if "full_top1_agreement_with_source_f32" in r:
            fa = r["full_top1_agreement_with_source_f32"]
            notes.append(f"full dev: {fa['agree']}/{fa['n']} = source fp32 (which scores {fa['source_top1']:.2f})")
        ee = r.get("earlier_exact_stage_run")
        if ee:
            notes.append(f"exact stage ({ee['date']}) {ee['top1']:.2f}")
        L.append(f"| {r['model']} | {r['dataset']} | {r['n']} | {r['top1']:.2f} | "
                 f"[{r['top1_ci95'][0]:.2f}, {r['top1_ci95'][1]:.2f}] | {r['published_top1']:.2f} | "
                 f"{r['delta_pt']:+.2f} | {'; '.join(notes)} |")
    if s["skipped"]:
        L += ["", "Skipped:", ""] + [f"- {x['model']}: {x['reason']}" for x in s["skipped"]]
    L += ["", "Agreement notes: `first 128` = top-1 equal to the source framework's float64 reference on the 128-sample "
          "conversion-check set; `exact stage (date)` = top-1 of the exact stage `neon` on the same full set in the most "
          "recent reports/accuracy run (stage `all` uses fused/optimised float kernels and can flip a few binary "
          "activations, e.g. GSB DeiT-S 123/128 and -0.16 pt). `tied top-1` = samples whose largest logit is shared "
          "(integer-output FINN/BNN-PYNQ heads); ties go to the lowest class index."]
    big = [r for r in s["models"] if abs(r["delta_pt"]) > 1]
    if big:
        L += ["", "## |delta| > 1 pt", ""] + [f"- **{r['model']}** ({r['delta_pt']:+.2f} pt): {r.get('diagnosis', 'not diagnosed')}"
                                              for r in big]
    L += ["", "## Evaluation sets", "",
          "Each set: SHA-256 = manifest; first 128 records byte-identical to the 128-sample conversion-check set; "
          "labels = raw local dataset; per-pixel preprocessings recomputed from the raw pixels.", "",
          "| set | preprocessing | n | sha256 ok | first 128 = check set | labels = raw | tensor from raw |",
          "|---|---|---:|---|---|---|---|"]
    for k, c in s["eval_set_checks"].items():
        _, pre = k.split("|")
        L.append(f"| {c['eval_set']} (`{c['dir']}`) | {pre} | {c['n']} | {c['sha256_matches_manifest']} | "
                 f"{c['first128_identical'] and c['first128_labels_identical']} | {c['labels_match_raw']} | "
                 f"{c['tensor_recomputed_from_raw']} |")
    L += ["", "## Published values", ""]
    for r in s["models"]:
        L.append(f"- {r['model']}: {r['published_top1']:.2f} ({r['published_text']}; {r['published_source']})")
    L.append("")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summarize", "check"):
        p = sub.add_parser(name)
        p.add_argument("--models", nargs="*")
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--chunk", type=int, default=1000, help="samples per bench process (upper bound)")
        p.add_argument("--chunk-mb", type=int, default=256, help="input bytes per chunk (upper bound, MiB)")
    a = ap.parse_args()
    if a.cmd == "check":
        seen = set()
        for m in models(a.models):
            k = (m["full_dir"], m["preprocess"])
            if k not in seen:
                seen.add(k)
                print(k, json.dumps(verify_set(m["full_dir"], m["preprocess"], m["eval128_dir"])), flush=True)
        return 0
    return cmd_run(a) if a.cmd == "run" else cmd_summarize(a)


if __name__ == "__main__":
    sys.exit(main())
