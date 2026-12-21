/**
 * @file scan_check.cu
 * @brief Exclusive scan and index compaction against Thrust, then timing.
 *
 * Usage: scan_check [--time]
 * Every case builds a 0/1 mask (mt19937, seed 2026), runs ExclusiveScan and
 * CompactIndices, and compares the whole scan, the index list and its
 * length with thrust::exclusive_scan and thrust::copy_if over a counting
 * iterator. With --time, both are timed with CUDA events (5 warm-up runs,
 * 50 timed, median, min and max) on random masks of growing length.
 */

#include "kernels/scan.h"

// CUDA runtime, Thrust, standard library and the remaining project headers.
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "utils/cuda_utils.h"

namespace lab5 {
namespace {

constexpr std::uint32_t seed = 2026;
constexpr int warmup_runs = 5;
constexpr int timed_runs = 50;

struct IsSet {
  const int* d_mask;
  __host__ __device__ bool operator()(int i) const { return d_mask[i] != 0; }
};

std::vector<int> RandomMask(int n, double share) {
  std::mt19937 rng(seed + n);
  std::bernoulli_distribution set(share);
  std::vector<int> mask(n);
  for (int& value : mask) {
    value = set(rng) ? 1 : 0;
  }
  return mask;
}

struct Outcome {
  std::vector<int> scan;
  std::vector<int> indices;
  int count = 0;
};

Outcome Ours(const DeviceInts& d_mask, int n) {
  DeviceInts d_scan(n), d_temp(ScanTempCount(n)), d_indices(n), d_count(1);
  CompactIndices(d_mask.Get(), n, d_scan.Get(), d_temp.Get(), d_indices.Get(),
                 d_count.Get(), nullptr);
  Outcome out;
  out.scan = d_scan.CopyToHost(n, nullptr);
  out.count = d_count.CopyToHost(1, nullptr)[0];
  out.indices = d_indices.CopyToHost(std::max(0, out.count), nullptr);
  return out;
}

Outcome Reference(const std::vector<int>& mask) {
  const int n = static_cast<int>(mask.size());
  thrust::device_vector<int> d_mask(mask.begin(), mask.end());
  thrust::device_vector<int> d_scan(n), d_indices(n);
  thrust::exclusive_scan(d_mask.begin(), d_mask.end(), d_scan.begin());
  const auto end = thrust::copy_if(
      thrust::make_counting_iterator(0), thrust::make_counting_iterator(n),
      d_indices.begin(), IsSet{thrust::raw_pointer_cast(d_mask.data())});
  Outcome out;
  out.count = static_cast<int>(end - d_indices.begin());
  out.scan.assign(d_scan.begin(), d_scan.end());
  out.indices.assign(d_indices.begin(), d_indices.begin() + out.count);
  return out;
}

bool CheckCase(const char* name, const std::vector<int>& mask) {
  const int n = static_cast<int>(mask.size());
  DeviceInts d_mask(n);
  d_mask.CopyFromHost(mask, nullptr);
  const Outcome ours = Ours(d_mask, n);
  const Outcome ref = Reference(mask);
  const bool ok = ours.scan == ref.scan && ours.count == ref.count &&
                  ours.indices == ref.indices;
  std::printf("[%s] %-14s n=%-9d tiles=%-6d count=%-8d (thrust %d)\n",
              ok ? "ok" : "FAIL", name, n, (n + scan_tile - 1) / scan_tile,
              ours.count, ref.count);
  return ok;
}

int CheckAll() {
  struct Case {
    const char* name;
    int n;
    double share;
  };
  const Case cases[] = {{"empty", 0, 0.5},
                        {"one set", 1, 1.0},
                        {"one clear", 1, 0.0},
                        {"no errors", 5000, 0.0},
                        {"all errors", 5000, 1.0},
                        {"random", 10000, 0.3},
                        {"partial tile", 1023, 0.5},
                        {"one tile", 1024, 0.5},
                        {"tile + 1", 1025, 0.5},
                        {"two levels", 1000003, 0.1},
                        {"three levels", 1048583, 0.5},
                        {"three levels", 16777259, 0.02}};
  int failures = 0;
  for (const Case& c : cases) {
    failures += CheckCase(c.name, RandomMask(c.n, c.share)) ? 0 : 1;
  }
  std::printf("%d failures\n", failures);
  return failures;
}

// Median, min and max in ms of `run` over timed_runs launches.
void Time(const char* name, int n, const std::function<void()>& run) {
  for (int i = 0; i < warmup_runs; ++i) {
    run();
  }
  GpuTimer timer;
  std::vector<float> ms;
  for (int i = 0; i < timed_runs; ++i) {
    timer.Start();
    run();
    ms.push_back(timer.StopMs());
  }
  std::sort(ms.begin(), ms.end());
  std::printf("%-22s n=%-9d median_ms=%.4f min_ms=%.4f max_ms=%.4f GB/s=%.1f\n",
              name, n, ms[ms.size() / 2], ms.front(), ms.back(),
              8.0 * n / (ms[ms.size() / 2] * 1e6));
}

void TimeAll() {
  for (const int n : {10000, 100000, 1000000, 10000000}) {
    const std::vector<int> mask = RandomMask(n, 0.4);
    DeviceInts d_mask(n), d_scan(n), d_temp(ScanTempCount(n)), d_out(n),
        d_count(1);
    d_mask.CopyFromHost(mask, nullptr);
    thrust::device_ptr<int> mask_ptr(d_mask.Get()), scan_ptr(d_scan.Get()),
        out_ptr(d_out.Get());
    Time("own scan", n, [&] {
      ExclusiveScan(d_mask.Get(), n, d_scan.Get(), d_temp.Get(), nullptr);
    });
    Time("thrust exclusive_scan", n, [&] {
      thrust::exclusive_scan(thrust::device, mask_ptr, mask_ptr + n, scan_ptr);
    });
    Time("own scan + scatter", n, [&] {
      CompactIndices(d_mask.Get(), n, d_scan.Get(), d_temp.Get(), d_out.Get(),
                     d_count.Get(), nullptr);
    });
    Time("thrust copy_if", n, [&] {
      thrust::copy_if(thrust::device, thrust::make_counting_iterator(0),
                      thrust::make_counting_iterator(n), out_ptr,
                      IsSet{d_mask.Get()});
    });
  }
}

}  // namespace
}  // namespace lab5

int main(int argc, char** argv) {
  try {
    const int failures = lab5::CheckAll();
    if (argc > 1 && std::string(argv[1]) == "--time") {
      lab5::TimeAll();
    }
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}
