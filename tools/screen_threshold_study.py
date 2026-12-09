#!/usr/bin/env python3
"""Threshold and frame-count tuning for the screen deepfake app (android/deepfake) on COCOFake.

  python3 -I tools/screen_threshold_study.py sample  --n 1000          # pick images, fetch the real COCO ones
  python3 -I tools/screen_threshold_study.py run     --model ftl-deepfake-bnext-t-cocofake
  python3 -I tools/screen_threshold_study.py analyze --model ftl-deepfake-bnext-t-cocofake [--max-fpr 0.05]

Data (never committed): COCOFake val2014 (Stable Diffusion 1.4 images generated from COCO captions; the official
release https://ailb-web.ing.unimore.it/releases/fake_coco.tar.gz, CC-BY-4.0, extracted to
.cache/data/cocofake_dl/val2014/<COCO_val2014_id>/<id>_<caption>.jpg) and the matching real COCO val2014 photos
(http://images.cocodataset.org/val2014/<id>.jpg, downloaded to .cache/data/coco_val2014_sample/). One fake per COCO
image is drawn (seed 0), so every real image has exactly one fake made from one of its captions. The sample is split
in half by COCO id parity: tune (even) / test (odd).

Conditions, each a batch run through the host runtime (build/host/bitino_bench, stage all; the phone's outputs match
the reference bit for bit on these detectors):
  direct                  the authors' test preprocessing on the file (Resize 252 antialiased, CenterCrop 224, u8 / 255);
  c<C>_<prep>_<S>_<j>     what the app sees on the OnePlus Open inner screen (2268 x 2440, density 3.25): the image shown
                          S screen pixels wide (high-quality resize, as a browser) on a white page, captured into the
                          virtual display at scale 1 / C (C = 3 is the app today; GPU bilinear sampling), boxed by the
                          finder (snapped outwards to even capture pixels), cut by the app's margins (OverlayGeometry at
                          that scale) and preprocessed with <prep> = authors (Resize 252 + CenterCrop 224) or fit224
                          (Resize 224 + CenterCrop 224). j = 0..2 shifts the image by j screen pixels in x and y: the
                          frame-to-frame variation of the capture.

Analysis: per detector, the threshold that maximises the true-positive rate at a false-positive rate <= --max-fpr on
the tune half (per frame, all screen conditions pooled), then TPR / FPR on the test half for K = 1..5 consecutive
frames above the threshold (an image is flagged when K of its jittered frames in a row are). Writes
reports/screen_threshold/<model>.json and .md.
"""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import urllib.request

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE_DIR = os.path.join(ROOT, ".cache/data/cocofake_dl/val2014")
REAL_DIR = os.path.join(ROOT, ".cache/data/coco_val2014_sample")
WORK = os.path.join(ROOT, ".cache/screen_threshold")
OUT = os.path.join(ROOT, "reports/screen_threshold")
BENCH = os.path.join(ROOT, "build/host/bitino_bench")

# OnePlus Open inner screen (2268 x 2440, density 3.25). The app captures the screen scaled by 1 / CAPTURE (the
# virtual display); CAPTURE = 3 today. The study also tries 1.5 and 1 (full resolution).
DENSITY = 3.25
CAPTURES = (3.0, 1.5, 1.0)
PREPS = ("authors", "fit224")   # Resize 252 + CenterCrop 224 (the detectors' training preprocessing) / Resize 224 + CenterCrop 224
SIZES = (360, 900, 1800)        # displayed width on screen (px): grid tile, half width, nearly full width
JITTER = 3                      # screen-pixel shifts (0, 1, 2) of the image: frame-to-frame variation of the capture


def app_margins(c: float):
    """OverlayGeometry for capture scale c: side margin, top strip (capture px) and the pill strip (screen px)."""
    strip = (6 * c + 2 * DENSITY + 2 * DENSITY) + 14 * DENSITY + 2 * DENSITY
    return 6 + int(np.ceil(2 * DENSITY / c)) + 2, int(np.ceil(strip / c)) + 2, strip


def sample_set(n: int):
    # complete folders only (5 generated images): the stream may be stopped while the last one is extracted
    folders = sorted(d for d in os.listdir(FAKE_DIR) if os.path.isdir(os.path.join(FAKE_DIR, d)) and len(os.listdir(os.path.join(FAKE_DIR, d))) >= 5)
    rng = random.Random(0)
    pick = sorted(rng.sample(folders, min(n, len(folders))))
    items = []
    for f in pick:
        fakes = sorted(os.listdir(os.path.join(FAKE_DIR, f)))
        items.append({"id": f, "fake": os.path.join(FAKE_DIR, f, rng.choice(fakes)),
                      "real": os.path.join(REAL_DIR, f + ".jpg"), "split": "tune" if int(f[-6:]) % 2 == 0 else "test"})
    return items


def cmd_sample(a):
    os.makedirs(REAL_DIR, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    items = sample_set(a.n)
    for i, it in enumerate(items):
        if not os.path.exists(it["real"]):
            url = f"http://images.cocodataset.org/val2014/{it['id']}.jpg"
            tmp = it["real"] + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, it["real"])
        Image.open(it["fake"]).convert("RGB")     # decodes fully (a file cut by the stopped stream raises)
        it["real_sha256"] = hashlib.sha256(open(it["real"], "rb").read()).hexdigest()
        it["fake_sha256"] = hashlib.sha256(open(it["fake"], "rb").read()).hexdigest()
        if i % 100 == 0:
            print(f"{i}/{len(items)}", flush=True)
    json.dump(items, open(os.path.join(WORK, "sample.json"), "w"), indent=1)
    print(f"{len(items)} pairs ({sum(it['split'] == 'tune' for it in items)} tune)")


def preprocess(img: Image.Image, prep: str = "authors") -> np.ndarray:
    """Resize (shorter side to 252 or 224, PIL bilinear with antialiasing, as torchvision) + CenterCrop 224, u8."""
    size = 252 if prep == "authors" else 224
    w, h = img.size
    ow, oh = (size, int(size * h / w)) if w <= h else (int(size * w / h), size)
    r = np.asarray(img.resize((ow, oh), Image.BILINEAR))
    t, l = int(round((oh - 224) / 2.0)), int(round((ow - 224) / 2.0))
    return r[t:t + 224, l:l + 224]


def capture(shown: np.ndarray, c: float, jx: int, jy: int):
    """The image (already resized to its on-screen size) on a white page at screen offset (30 + jx, 30 + jy), as the
    virtual display at scale 1 / c samples it: capture pixel u reads the screen at (u + 0.5) * c - 0.5 with bilinear
    filtering (the GPU, no mipmaps). Returns the capture and the finder's box (snapped outwards to even pixels)."""
    sh, sw = shown.shape[:2]
    X0, Y0 = 30 + jx, 30 + jy
    PW, PH = 30 + sw + 60, 30 + sh + 60
    cw, ch = int(PW / c), int(PH / c)
    def axis(n, origin, size):
        pos = (np.arange(n) + 0.5) * c - 0.5 - origin            # in image pixels
        i0 = np.floor(pos).astype(int)
        f = (pos - i0).astype(np.float32)
        return i0, f, (pos > -1) & (pos < size)                  # touches the image
    ix, fx, mx = axis(cw, X0, sw)
    iy, fy, my = axis(ch, Y0, sh)
    page = np.full((sh + 2, sw + 2, 3), 255, np.float32)         # image with a 1-pixel white frame (the page around it)
    page[1:-1, 1:-1] = shown
    cap = np.full((ch, cw, 3), 255, np.float32)
    ux, vy = np.flatnonzero(mx), np.flatnonzero(my)
    x0i, y0i = np.clip(ix[ux] + 1, 0, sw + 1), np.clip(iy[vy] + 1, 0, sh + 1)
    x1i, y1i = np.clip(ix[ux] + 2, 0, sw + 1), np.clip(iy[vy] + 2, 0, sh + 1)
    fxs, fys = fx[ux][None, :, None], fy[vy][:, None, None]
    a = page[np.ix_(y0i, x0i)]; b = page[np.ix_(y0i, x1i)]; cc = page[np.ix_(y1i, x0i)]; d = page[np.ix_(y1i, x1i)]
    cap[np.ix_(vy, ux)] = (a * (1 - fxs) + b * fxs) * (1 - fys) + (cc * (1 - fxs) + d * fxs) * fys
    # the finder sees photo pixels where the sample lies inside the image
    inside_x = ux[(ix[ux] >= 0) & (ix[ux] + 1 <= sw - 1)]
    inside_y = vy[(iy[vy] >= 0) & (iy[vy] + 1 <= sh - 1)]
    box = (inside_x[0] // 2 * 2, inside_y[0] // 2 * 2, (inside_x[-1] + 2) // 2 * 2, (inside_y[-1] + 2) // 2 * 2)
    return cap, box


def app_input(shown: np.ndarray, c: float, prep: str, jx: int, jy: int) -> np.ndarray:
    cap, (x0, y0, x1, y1) = capture(shown, c, jx, jy)
    margin, top_strip, strip_px = app_margins(c)
    pill = (y1 - y0) * c > 3 * strip_px
    m = margin if min(x1 - x0, y1 - y0) > 4 * margin else 0
    top = top_strip if (m and pill) else m
    crop = cap[y0 + top:y1 - m, x0 + m:x1 - m].round().clip(0, 255).astype(np.uint8)
    return preprocess(Image.fromarray(crop), prep)


def conditions():
    """(name, spec): 'direct' = the authors' preprocessing on the file; screen conditions (capture, prep, size, jitter)."""
    yield "direct", None
    for c in CAPTURES:
        for prep in PREPS:
            for s in SIZES:
                for j in range(JITTER):
                    yield f"c{c:g}_{prep}_{s}_{j}", (c, prep, s, j)


def run_batch(model, x, n, od, name, threads):
    f = os.path.join(od, name + ".in.f32")
    (x.astype(np.float32) * np.float32(1 / 255)).tofile(f)
    o = os.path.join(od, name + ".out.f32")
    subprocess.run([BENCH, "--model", model, "--inputs", f, "--outputs", o, "--stage", "all", "--threads", str(threads),
                    "--warmup", "0", "--iterations", "1"], check=True, stdout=subprocess.DEVNULL)
    logit = np.fromfile(o, np.float32).reshape(n, 2)[:, 1]
    np.save(os.path.join(od, name + ".npy"), 1 / (1 + np.exp(logit.astype(np.float64))))   # P(fake)
    os.remove(f)
    os.remove(o)
    print(name, "done", flush=True)


def cmd_run(a):
    items = json.load(open(os.path.join(WORK, "sample.json")))
    model = os.path.join(ROOT, "artifacts", a.model, "model.bitino")
    od = os.path.join(WORK, a.model)
    os.makedirs(od, exist_ok=True)
    paths = [it["real"] for it in items] + [it["fake"] for it in items]
    n = len(paths)
    todo = [(nm, sp) for nm, sp in conditions() if not os.path.exists(os.path.join(od, nm + ".npy"))]
    if any(sp is None for _, sp in todo):
        run_batch(model, np.stack([preprocess(Image.open(p).convert("RGB")) for p in paths]), n, od, "direct", a.threads)
    for s in SIZES:
        mine = [(nm, sp) for nm, sp in todo if sp is not None and sp[2] == s]
        if not mine:
            continue
        xs = {nm: np.empty((n, 224, 224, 3), np.uint8) for nm, _ in mine}
        for i, p in enumerate(paths):
            img = Image.open(p).convert("RGB")
            w, h = img.size
            shown = np.asarray(img.resize((s, max(1, round(s * h / w))), Image.LANCZOS)).astype(np.float32)
            for nm, (c, prep, _, j) in mine:
                xs[nm][i] = app_input(shown, c, prep, j, j)
        for nm, _ in mine:
            run_batch(model, xs[nm], n, od, nm, a.threads)
            del xs[nm]


def tune_threshold(pr, pf, max_fpr):
    """Threshold with the highest TPR at FPR <= max_fpr (lowest such threshold among ties); (thr, tpr, fpr)."""
    best = None
    for t in np.unique(np.concatenate([pr, pf])):
        tpr, fpr = float((pf >= t).mean()), float((pr >= t).mean())
        if fpr <= max_fpr and (best is None or tpr > best[1]):
            best = (float(t), tpr, fpr)
    return best or (1.0, 0.0, 0.0)


def auc(r, f):
    allv = np.concatenate([r, f])
    ranks = allv.argsort(kind="stable").argsort() + 1
    return float((ranks[len(r):].sum() - len(f) * (len(f) + 1) / 2) / (len(r) * len(f)))


def flagged(v, t, k):
    """Images ([images, frames]) with k consecutive frames >= t."""
    above = v >= t
    return np.array([any(above[i, s:s + k].all() for s in range(v.shape[1] - k + 1)) for i in range(len(v))])


def cmd_analyze(a):
    items = json.load(open(os.path.join(WORK, "sample.json")))
    n = len(items)
    od = os.path.join(WORK, a.model)
    P = {nm: np.load(os.path.join(od, nm + ".npy")) for nm, _ in conditions()}
    tune = np.array([it["split"] == "tune" for it in items])
    test = ~tune
    R = lambda v, sel: v[:n][sel]
    F = lambda v, sel: v[n:][sel]
    rep = {"model": a.model, "pairs": n, "tune_pairs": int(tune.sum()), "test_pairs": int(test.sum()), "max_fpr": a.max_fpr,
           "phone": {"screen": "OnePlus Open inner 2268x2440", "density": DENSITY}, "sizes": SIZES, "jitter": JITTER, "configs": {}}
    d = P["direct"]
    t_d = tune_threshold(R(d, tune), F(d, tune), a.max_fpr)
    rep["direct"] = {"auc": auc(R(d, test), F(d, test)), "acc_0.5": float(((F(d, test) >= .5).mean() + (R(d, test) < .5).mean()) / 2),
                     "threshold": t_d[0], "test_tpr": float((F(d, test) >= t_d[0]).mean()), "test_fpr": float((R(d, test) >= t_d[0]).mean())}
    for c in CAPTURES:
        for prep in PREPS:
            key = f"capture 1/{c:g}, {prep}"
            frames = {s: [f"c{c:g}_{prep}_{s}_{j}" for j in range(JITTER)] for s in SIZES}
            allf = [nm for s in SIZES for nm in frames[s]]
            thr, ttpr, tfpr = tune_threshold(np.concatenate([R(P[nm], tune) for nm in allf]),
                                             np.concatenate([F(P[nm], tune) for nm in allf]), a.max_fpr)
            row = {"threshold": thr, "tune_tpr": ttpr, "tune_fpr": tfpr, "sizes": {}}
            for s in SIZES:
                r_ = np.stack([R(P[nm], test) for nm in frames[s]], 1)
                f_ = np.stack([F(P[nm], test) for nm in frames[s]], 1)
                sr = {"auc": auc(r_[:, 0], f_[:, 0]), "frame_std": float(np.concatenate([r_, f_]).std(1).mean())}
                for k in range(1, JITTER + 1):
                    sr[f"K{k}"] = {"tpr": float(flagged(f_, thr, k).mean()), "fpr": float(flagged(r_, thr, k).mean())}
                row["sizes"][s] = sr
            for k in range(1, JITTER + 1):
                row[f"K{k}"] = {m: float(np.mean([row["sizes"][s][f"K{k}"][m] for s in SIZES])) for m in ("tpr", "fpr")}
            rep["configs"][key] = row
    best = max(rep["configs"].items(), key=lambda kv: (kv[1]["tune_tpr"], -kv[1]["tune_fpr"]))
    rep["best_config"] = best[0]
    # app operating point for the best configuration: K frames in a row; on the tune half, among thresholds with K-frame
    # FPR <= --max-fpr, the highest K-frame TPR, then
    # the lowest K-frame FPR, then the lowest threshold interval
    c_, prep_ = best[0].split(", ")
    c_ = float(c_.split("/")[1])
    fr = {s: [f"c{c_:g}_{prep_}_{s}_{j}" for j in range(JITTER)] for s in SIZES}

    def kmetrics(thr, k, sel):
        tp, fp = [], []
        for s in SIZES:
            tp.append(flagged(np.stack([F(P[nm], sel) for nm in fr[s]], 1), thr, k).mean())
            fp.append(flagged(np.stack([R(P[nm], sel) for nm in fr[s]], 1), thr, k).mean())
        return float(np.mean(tp)), float(np.mean(fp)), [float(x) for x in fp]
    K_APP = 2
    cands = np.unique(np.concatenate([R(P[nm], tune) for s in SIZES for nm in fr[s]] +
                                     [F(P[nm], tune) for s in SIZES for nm in fr[s]]))
    sc = [(kmetrics(t, K_APP, tune), t) for t in cands]
    ok = [v for v in sc if v[0][1] <= a.max_fpr] or sc
    (ttp, tfp, _), thr_k = max(ok, key=lambda v: (round(v[0][0], 9), -round(v[0][1], 9), -v[1]))
    # every threshold in (previous score, thr_k] gives the same tune-half result: take the middle of that interval
    below = cands[cands < thr_k]
    lo = float(below.max()) if below.size else 0.0
    thr_app = math.floor((lo + thr_k) / 2 * 100) / 100
    if thr_app <= lo:
        thr_app = thr_k
    xtp, xfp, xfp_s = kmetrics(thr_app, K_APP, test)
    rep["app_point"] = {"config": best[0], "k": K_APP, "threshold": thr_k, "equivalent_from": lo, "threshold_app": thr_app,
                        "tune_tpr": ttp, "tune_fpr": tfp, "test_tpr": xtp, "test_fpr": xfp,
                        "test_fpr_by_size": dict(zip(map(str, SIZES), xfp_s))}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, a.model + ".json"), "w"), indent=1)
    L = [f"# Screen threshold study: {a.model}", "",
         f"COCOFake val2014: {n} real/fake pairs, threshold chosen on the tune half ({int(tune.sum())} pairs) for the highest "
         f"TPR at FPR <= {a.max_fpr:.0%} per frame, results on the test half ({int(test.sum())} pairs). Screen: OnePlus Open "
         f"inner display; images shown {', '.join(map(str, SIZES))} px wide, {JITTER} frames each (1-pixel shifts).", "",
         f"Direct (the authors' preprocessing on the file): AUC {rep['direct']['auc']:.3f}, accuracy at 0.5 "
         f"{rep['direct']['acc_0.5']:.1%}; tuned threshold {rep['direct']['threshold']:.3f}: TPR {rep['direct']['test_tpr']:.1%}, "
         f"FPR {rep['direct']['test_fpr']:.1%}.", "",
         "| capture, preprocessing | threshold | tune TPR / FPR | " + " | ".join(f"test K={k} TPR / FPR" for k in range(1, JITTER + 1)) +
         " | " + " | ".join(f"AUC {s}px" for s in SIZES) + " |",
         "|---|---:|---:|" + "---:|" * JITTER + "---:|" * len(SIZES)]
    for key, row in rep["configs"].items():
        L.append(f"| {key}{' **(best)**' if key == rep['best_config'] else ''} | {row['threshold']:.3f} | {row['tune_tpr']:.1%} / {row['tune_fpr']:.1%} | "
                 + " | ".join(f"{row[f'K{k}']['tpr']:.1%} / {row[f'K{k}']['fpr']:.1%}" for k in range(1, JITTER + 1)) + " | "
                 + " | ".join(f"{row['sizes'][s]['auc']:.3f}" for s in SIZES) + " |")
    ap_ = rep["app_point"]
    L += ["", f"App operating point ({ap_['config']}, K={ap_['k']} frames in a row; chosen on the tune half: highest K-frame "
          f"TPR at K-frame FPR <= {a.max_fpr:.0%}, then lowest K-frame FPR): every threshold in ({ap_['equivalent_from']:.4f}, "
          f"{ap_['threshold']:.4f}] gives this tune result; recommended (the middle, rounded down): {ap_['threshold_app']:.2f}; tune TPR / FPR {ap_['tune_tpr']:.1%} / {ap_['tune_fpr']:.1%}; test TPR / FPR "
          f"{ap_['test_tpr']:.1%} / {ap_['test_fpr']:.1%} (FPR by size: "
          + ", ".join(f"{k} px {v:.1%}" for k, v in ap_["test_fpr_by_size"].items()) + ")."]
    open(os.path.join(OUT, a.model + ".md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--n", type=int, default=200)
    r = sub.add_parser("run"); r.add_argument("--model", default="ftl-deepfake-bnext-t-cocofake"); r.add_argument("--threads", type=int, default=8)
    z = sub.add_parser("analyze"); z.add_argument("--model", default="ftl-deepfake-bnext-t-cocofake"); z.add_argument("--max-fpr", type=float, default=0.05)
    a = ap.parse_args()
    {"sample": cmd_sample, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
