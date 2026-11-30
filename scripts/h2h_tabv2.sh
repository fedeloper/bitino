#!/usr/bin/env bash
# Head-to-head: Bitino vs TABv2 (fpgasystems/FasterTNN, "TABv2: A Faster Ternary and Binary Neural Network Inference
# Library on the Edge", IEEE TVLSI 34(4), 2026) on the 16 binary 3x3 convolutions of ReActNet-18, 1 thread, per layer.
# Method, flags and caveats: docs/comparison-tabv2.md.
#
#   scripts/h2h_tabv2.sh [src|build|check|host|device|report|all]   (default: all = src build check host report)
#
# env:
#   TABV2_WORK  work dir (default: .cache/tabv2-h2h): git clone in upstream/, patched copy in src/, binaries in bin/
#   HOST_CPU    host core for `host` (default 4)
#   PHONES      space-separated serial:tag:cpu[:small] for `device` (default: OnePlus Open cpu7, cpu4, cpu0);
#               :small runs TABv2 built with `patch --small-arrays` (phones with 2 GB of RAM, e.g. moto e13)
#   ROUNDS      alternating rounds per configuration (default 3)
#   OUT         results dir (default: reports/h2h_tabv2/<date>)
# TABv2 is used as published (commit pinned below): its kernels, data preparation and timing harness
# (src/timing_layers.c, "final" version) are compiled unmodified apart from tools/h2h_tabv2.py patch (shape tables,
# -DBATCH, 20 timed runs instead of 10), with the flags of its own Makefile. Bitino runs its benchmark on the real
# ReActNet-18 file. Both run alternately, round by round, on the same core.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
STEP="${1:-all}"
WORK="${TABV2_WORK:-$ROOT/.cache/tabv2-h2h}"
OUT="${OUT:-reports/h2h_tabv2/$(date +%Y-%m-%d)}"
ROUNDS="${ROUNDS:-3}"
HOST_CPU="${HOST_CPU:-4}"
PHONES="${PHONES:-e3698ea7:oneplus-open:7 e3698ea7:oneplus-open:4 e3698ea7:oneplus-open:0}"
NDK="${ANDROID_NDK:-$HOME/Android/Sdk/ndk/27.2.12479018}"
ADB="${ADB:-$(command -v adb || echo "$HOME/Android/Sdk/platform-tools/adb")}"
MODEL="${MODEL:-artifacts/ab-bnn-imagenet-reactnet18/model.bitino}"
TABV2_REPO=https://github.com/fpgasystems/FasterTNN
TABV2_COMMIT=95de88bca9461588303051674c23d89cf853f488   # 2026-02-02, MIT
COMMON="src/timing_layers.c src/utils.c src/tnns/data.c src/tnns/tnns_cpu_mm_p2.c"
KERNELS="mm_p2_final_tnn mm_p2_final_tbn mm_p2_final_btn mm_p2_final_bnn binarize2row ternarize2row"

src() {
  if [[ ! -d "$WORK/upstream/.git" ]]; then git clone -q "$TABV2_REPO" "$WORK/upstream"; fi
  git -C "$WORK/upstream" checkout -q "$TABV2_COMMIT"
  [[ "$(git -C "$WORK/upstream" rev-parse HEAD)" == "$TABV2_COMMIT" ]] || { echo "ERROR: wrong TABv2 commit" >&2; exit 1; }
  rm -rf "$WORK/src" "$WORK/src-small"; cp -r "$WORK/upstream/FasterTNN" "$WORK/src"; cp -r "$WORK/upstream/FasterTNN" "$WORK/src-small"
  python3 tools/h2h_tabv2.py patch "$WORK/src"
  python3 tools/h2h_tabv2.py patch "$WORK/src-small" --small-arrays   # for 2 GB phones (PHONES entry ...:small)
}

build() {
  mkdir -p "$WORK/bin"
  local k srcs_x86="" srcs_arm=""
  for k in $KERNELS; do srcs_x86+=" src/tnns/${k}_avx2.c"; srcs_arm+=" src/tnns/${k}_arm_neon.c"; done
  # x86: TABv2's Makefile flags for Linux x86_64 (-Wall -Wextra -pedantic -g dropped: no code-generation effect)
  for b in 1 8; do
    (cd "$WORK/src" && gcc -O3 -DAVX2 -DBATCH=$b -Iinclude -march=core-avx2 -mavx2 -mpopcnt -Wno-unused-function \
       $COMMON $srcs_x86 -lm -o "$WORK/bin/tabv2_x86_b$b")
  done
  # arm64 Android: the Makefile's aarch64 flags plus Bitino's -march; clang 18 rejects the implicit-int return type of
  # TABv2's `static inline min(...)` (C89 style) unless told not to: no other change.
  local CC="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang"
  if [[ -x "$CC" ]]; then
    for b in 1 8; do
      (cd "$WORK/src" && "$CC" -O3 -DARM_NEON -DBATCH=$b -march=armv8.2-a+dotprod -Iinclude -Wno-unused-function \
         -Wno-implicit-int -flax-vector-conversions $COMMON $srcs_arm -lm -o "$WORK/bin/tabv2_arm64_b$b")
      (cd "$WORK/src-small" && "$CC" -O3 -DARM_NEON -DBATCH=$b -march=armv8.2-a+dotprod -Iinclude -Wno-unused-function \
         -Wno-implicit-int -flax-vector-conversions $COMMON $srcs_arm -lm -o "$WORK/bin/tabv2_arm64_small_b$b")
    done
    "$CC" -O2 -Wall -Wextra -o "$WORK/bin/h2h_run_arm64" tools/h2h_run.c
  fi
  sha256sum "$WORK"/bin/* | sed "s|$WORK/||"
}

check() {   # TABv2's own correctness test (its reference convolution vs its kernel) on the 7 shapes
  (cd "$WORK/src" && mkdir -p out/measurements && for b in 1 8; do taskset -c "$HOST_CPU" "$WORK/bin/tabv2_x86_b$b" final bnn test; done)
}

plan() {   # plan.json: what ran where
  python3 - "$@" <<'EOF'
import json, sys, hashlib, subprocess, os
out, label, isa, model, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
d = {"label": label, "isa": isa, "model": model, "model_sha256": sha(model),
     "tabv2": {"repo": "https://github.com/fpgasystems/FasterTNN", "commit": os.environ["TABV2_COMMIT"]},
     "bitino_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
d.update(extra)
json.dump(d, open(out, "w"), indent=1)
EOF
}

host() {
  local D="$OUT/host-cpu$HOST_CPU"; mkdir -p "$D/raw"
  local B="${BITINO_BENCH:-build/host/bitino_bench}"
  for r in $(seq 1 "$ROUNDS"); do
    for b in 1 8; do
      (cd "$WORK/src" && rm -rf out/measurements && mkdir -p out/measurements && \
         taskset -c "$HOST_CPU" "$WORK/bin/tabv2_x86_b$b" final bnn layer >/dev/null && cp out/measurements/*.csv "$ROOT/$D/raw/tab_b${b}_r$r.csv")
    done
    "$B" --model "$MODEL" --threads 1 --affinity "$HOST_CPU" --warmup 20 --iterations 100 --profile \
      --json "$D/raw/bitino_r$r.json" > "$WORK/bitino_r$r.log" 2>&1
    "$B" --model "$MODEL" --threads 1 --affinity "$HOST_CPU" --warmup 20 --iterations 100 --profile \
      --no-bit-outputs --no-epilogues --no-fuse --json "$D/raw/bitino_nofuse_r$r.json" > "$WORK/bitino_nofuse_r$r.log" 2>&1
    echo "host round $r done"
  done
  python3 - "$D"/raw/bitino*.json <<'EOF2'
import json, sys   # the published JSON must not carry the machine's hostname
for f in sys.argv[1:]:
    d = json.load(open(f)); d["device"]["hostname"] = "host"; json.dump(d, open(f, "w"), indent=1)
EOF2
  TABV2_COMMIT=$TABV2_COMMIT plan "$D/plan.json" "host $(lscpu | sed -n 's/^Model name: *//p'), core $HOST_CPU" x86-64-avx2 "$MODEL" \
    "{\"bitino_bench_sha256\": \"$(sha256sum "$B" | cut -d' ' -f1)\", \"tabv2_correctness_test\": \"run \`check\` first\"}"
}

device() {   # needs the phones (USB adb); every command on a phone runs under its device lock
  local P="${BITINO_BENCH_ARM64:-build/android-arm64/bitino_bench}" T=/data/local/tmp/bitino_tabv2 spec serial tag cpu
  # One round on the phone: TABv2 batch 1 and 8, Bitino deployed and unfused, every run under the same launcher
  # (tools/h2h_run.c: pins before exec, samples where each thread runs); core clock and thermal status before / after.
  cat > "$WORK/round.sh" <<'EOS'
#!/system/bin/sh
cpu=$1; o=$2; cd /data/local/tmp/bitino_tabv2 || exit 1; rm -rf "$o"; mkdir -p "$o" out/measurements
st() { echo "$1 max_khz=$(cat /sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_max_freq) cur_khz=$(cat /sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_cur_freq) $(dumpsys thermalservice 2>/dev/null | grep -m1 'Thermal Status')" >> "$o/state.txt"; }
run() { name=$1; shift; ./h2h_run_arm64 --cpus "$cpu" -- "$@" >"$o/stdout.txt" 2>"$o/h.txt" || { echo "$name failed" >&2; cat "$o/h.txt" >&2; exit 1; }; echo "$name $(grep H2H_RUN "$o/h.txt")" >> "$o/placement.txt"; }
st start
for b in 1 8; do rm -f out/measurements/*.csv; run tab_b$b ./tabv2_arm64_b$b final bnn layer; cat out/measurements/*.csv > "$o/tab_b$b.csv"; done
run bitino ./bitino_bench --model model.bitino --threads 1 --affinity "$cpu" --warmup 20 --iterations 100 --profile --json "$o/bitino.json"
run bitino_nofuse ./bitino_bench --model model.bitino --threads 1 --affinity "$cpu" --warmup 20 --iterations 100 --profile --no-bit-outputs --no-epilogues --no-fuse --json "$o/bitino_nofuse.json"
st end; rm -f "$o/h.txt" "$o/stdout.txt"
EOS
  for spec in $PHONES; do
    local small=""; IFS=: read -r serial tag cpu small <<< "$spec"
    local D="$OUT/$tag-cpu$cpu"; mkdir -p "$D/raw"
    local L="/tmp/bitino-device-$serial.lock" A="$ADB -s $serial" V="tabv2_arm64" arrays="as upstream"
    if [[ "$small" == small ]]; then V="tabv2_arm64_small"; arrays="small (patch --small-arrays)"; D="$OUT/$tag-cpu$cpu-small"; mkdir -p "$D/raw"; fi
    flock "$L" $A shell mkdir -p $T/out/measurements
    flock "$L" $A push -q "$WORK/bin/h2h_run_arm64" "$WORK/round.sh" "$P" $T/
    flock "$L" $A push -q "$WORK/bin/${V}_b1" $T/tabv2_arm64_b1
    flock "$L" $A push -q "$WORK/bin/${V}_b8" $T/tabv2_arm64_b8
    flock "$L" $A push -q "$MODEL" $T/model.bitino
    flock "$L" $A shell chmod +x $T/tabv2_arm64_b1 $T/tabv2_arm64_b8 $T/h2h_run_arm64 $T/round.sh $T/bitino_bench
    if flock "$L" $A shell "cd $T && ./h2h_run_arm64 --cpus $cpu -- ./tabv2_arm64_b1 final bnn test && ./h2h_run_arm64 --cpus $cpu -- ./tabv2_arm64_b8 final bnn test" \
        > "$WORK/tabv2_test_$tag-cpu$cpu.log" 2>&1; then ok="passed (TABv2 \`final bnn test\` on the phone, batch 1 and 8, all 7 shapes)"; else ok=FAILED; fi
    echo "$tag cpu$cpu: TABv2 correctness test $ok"
    for r in $(seq 1 "$ROUNDS"); do
      flock "$L" $A shell sh $T/round.sh "$cpu" "$T/res/r$r"
      local tmp; tmp=$(mktemp -d); flock "$L" $A pull -q "$T/res/r$r" "$tmp/"
      for f in tab_b1.csv tab_b8.csv bitino.json bitino_nofuse.json placement.txt state.txt; do
        cp "$tmp/r$r/$f" "$D/raw/${f%.*}_r$r.${f##*.}"
      done
      rm -rf "$tmp"; echo "$tag cpu$cpu round $r: $(tr '\n' ' ' < "$D/raw/state_r$r.txt")"
    done
    TABV2_COMMIT=$TABV2_COMMIT plan "$D/plan.json" "$tag ($serial) cpu$cpu" arm64-neon "$MODEL" \
      "{\"bitino_bench_sha256\": \"$(sha256sum "$P" | cut -d' ' -f1)\", \"tabv2_arrays\": \"$arrays\", \"tabv2_binaries_sha256\": {\"b1\": \"$(sha256sum "$WORK/bin/${V}_b1" | cut -d' ' -f1)\", \"b8\": \"$(sha256sum "$WORK/bin/${V}_b8" | cut -d' ' -f1)\"}, \"tabv2_flags\": \"NDK r27 clang -O3 -DARM_NEON -march=armv8.2-a+dotprod -flax-vector-conversions -Wno-implicit-int\", \"tabv2_correctness_test\": \"$ok\"}"
  done
}

report() { python3 tools/h2h_tabv2.py report reports/h2h_tabv2; }

case "$STEP" in
  src) src ;; build) build ;; check) check ;; host) host ;; device) device ;; report) report ;;
  all) src; build; check; host; report ;;
  *) echo "usage: $0 [src|build|check|host|device|report|all]" >&2; exit 2 ;;
esac
