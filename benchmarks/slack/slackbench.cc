// slackbench: how much side work a core absorbs next to the binary GEMM inner loop (benchmarks/slack/gen_slack.py).
//
//   slackbench --cpu N [--iters 128] [--rounds 7] [--budget-ms 40]
//
// Pinned to --cpu; each kernel runs on L1-resident data (n = --iters loop iterations per call, 3072 binary MACs each),
// timed over --budget-ms per round; the reported time is the median of --rounds rounds (kernel order rotated per round).
// Cycles use the core's scaling_cur_freq sampled around the run. Prints one JSON line per kernel.
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "benchmarks/slack/slack_kernels.inc"

static double now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e9 + t.tv_nsec;
}

static long cur_khz(int cpu) {
  std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/scaling_cur_freq");
  long v = 0;
  f >> v;
  return v;
}

static std::string cpu_part(int cpu) {
  std::ifstream f("/proc/cpuinfo");
  std::string line, part;
  int cur = -1;
  while (std::getline(f, line)) {
    if (line.rfind("processor", 0) == 0) cur = std::atoi(line.substr(line.find(':') + 1).c_str());
    if (cur == cpu && line.rfind("CPU part", 0) == 0) part = line.substr(line.find(':') + 2);
  }
  return part;
}

int main(int argc, char** argv) {
  int cpu = 7, rounds = 7;
  int64_t iters = 128;
  double budget_ms = 40;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : "0"); };
    if (a == "--cpu") cpu = std::atoi(nx().c_str());
    else if (a == "--iters") iters = std::atoll(nx().c_str());
    else if (a == "--rounds") rounds = std::atoi(nx().c_str());
    else if (a == "--budget-ms") budget_ms = std::atof(nx().c_str());
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  // an idle big core can be isolated for a moment by the vendor's core control (EINVAL): keep the other cores busy
  // briefly and retry, as the runtime's thread pool does
  int tries = 0;
  while (sched_setaffinity(0, sizeof(set), &set) != 0) {
    if (++tries > 200) { std::perror("sched_setaffinity"); return 1; }
    volatile double x = 0;
    for (int i = 0; i < 2000000; ++i) x += i * 1e-9;
    usleep(10000);
  }
  if (tries) std::fprintf(stderr, "pinned to cpu%d after %d retries\n", cpu, tries);
  const size_t row = static_cast<size_t>(iters) * 32, brow = static_cast<size_t>(iters) * 96;
  std::vector<uint8_t> A(4 * row + 64), B(brow + 64), S(8192);
  for (auto& v : A) v = static_cast<uint8_t>(std::rand());
  for (auto& v : B) v = static_cast<uint8_t>(std::rand());
  for (auto& v : S) v = static_cast<uint8_t>(std::rand());
  const int nk = sizeof(kSlackKernels) / sizeof(kSlackKernels[0]);
  std::vector<std::vector<double>> per_call(nk);
  auto run = [&](int k, int64_t calls) {
    for (int64_t c = 0; c < calls; ++c)
      kSlackKernels[k].fn(A.data(), A.data() + row, A.data() + 2 * row, A.data() + 3 * row, B.data(), S.data(), iters);
  };
  // probe: calls per budget for the base kernel
  run(0, 200);
  double t0 = now_ns();
  run(0, 2000);
  const double call_ns = (now_ns() - t0) / 2000;
  const int64_t calls = std::max<int64_t>(50, static_cast<int64_t>(budget_ms * 1e6 / call_ns));
  long khz_min = 1L << 40, khz_max = 0;
  for (int r = 0; r < rounds; ++r) {
    for (int j = 0; j < nk; ++j) {
      const int k = (j + r) % nk;
      run(k, calls / 10);
      long f0 = cur_khz(cpu);
      double s = now_ns();
      run(k, calls);
      per_call[k].push_back((now_ns() - s) / calls);
      long f1 = cur_khz(cpu);
      khz_min = std::min({khz_min, f0, f1});
      khz_max = std::max({khz_max, f0, f1});
    }
  }
  const double ghz = khz_max / 1e6;
  std::vector<double> med(nk);
  for (int k = 0; k < nk; ++k) {
    auto v = per_call[k];
    std::sort(v.begin(), v.end());
    med[k] = v[v.size() / 2];
  }
  for (int k = 0; k < nk; ++k) {
    const double ns_it = med[k] / iters;
    std::printf("{\"cpu\":%d,\"part\":\"%s\",\"side\":\"%s\",\"count\":%d,\"ns_per_iter\":%.4f,\"cycles_per_iter\":%.3f,"
                "\"binary_gmacs\":%.1f,\"slowdown\":%.4f,\"khz_min\":%ld,\"khz_max\":%ld}\n",
                cpu, cpu_part(cpu).c_str(), kSlackKernels[k].side, kSlackKernels[k].count, ns_it, ns_it * ghz,
                3072.0 / ns_it, med[k] / med[0], khz_min, khz_max);
  }
  return 0;
}
