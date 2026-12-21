/**
 * @file bench.cu
 * @brief Time of one training step per cuDNN algorithm choice and batch
 * size, split into stages.
 *
 * Usage: bench [--data <cifar.bin>] [--batches B1,B2,...]
 *              [--algos fixed,auto] [--steps N]
 *
 * Data: the first images of --data, or random bytes (mt19937, seed 2026).
 * For every algorithm choice and batch size a fresh network is built (not
 * timed) and 5 warm-up steps run. Then N steps are timed one by one with
 * CUDA events between the stages (gather, forward, loss, backward, update),
 * each step waiting for the previous one. The table gives the median of
 * every stage, median, min and max of the whole step, images per second and
 * the device memory the network allocated.
 */

#include "utils/args.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "kernels/batch.h"
#include "kernels/cnn.h"
#include "modes/eval.h"
#include "modes/train.h"
#include "utils/cuda_utils.h"
#include "utils/data_io.h"

namespace lab5 {
namespace {

constexpr int warmup_steps = 5;
constexpr int stage_count = 5;
constexpr std::uint32_t data_seed = 2026;
constexpr double mib = 1024.0 * 1024.0;
const char* const stage_names[stage_count] = {"gather", "forward", "loss",
                                              "backward", "update"};

// Events at the stage boundaries of one step.
class StageEvents {
 public:
  StageEvents() {
    for (cudaEvent_t& event : events_) {
      CUDA_CHECK(cudaEventCreate(&event));
    }
  }
  ~StageEvents() {
    for (cudaEvent_t event : events_) {
      cudaEventDestroy(event);
    }
  }
  StageEvents(const StageEvents&) = delete;
  StageEvents& operator=(const StageEvents&) = delete;

  void Record(int boundary, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(events_[boundary], stream));
  }
  float Ms(int from, int to) {
    CUDA_CHECK(cudaEventSynchronize(events_[to]));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, events_[from], events_[to]));
    return ms;
  }

 private:
  std::array<cudaEvent_t, stage_count + 1> events_{};
};

Dataset RandomData(int count) {
  std::mt19937 rng(data_seed);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> label(0, class_count - 1);
  Dataset data;
  data.count = count;
  data.images.resize(static_cast<std::size_t>(count) * image_bytes);
  for (std::uint8_t& value : data.images) {
    value = static_cast<std::uint8_t>(byte(rng));
  }
  for (int i = 0; i < count; ++i) {
    data.labels.push_back(label(rng));
  }
  return data;
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

struct StepTimes {
  std::vector<double> stage[stage_count];
  std::vector<double> total;
};

struct StepBuffers {
  explicit StepBuffers(int batch)
      : x(static_cast<std::size_t>(batch) * image_bytes),
        labels(batch),
        lr(1),
        stats(2) {}

  DeviceFloats x;
  DeviceInts labels;
  DeviceFloats lr;  // 0: the update runs, the weights stay
  DeviceFloats stats;
};

void RunStep(Cnn& cnn, const GpuDataset& data, const DeviceInts& d_order,
             const Normalization& norm, int batch, StepBuffers& buf,
             StageEvents& events) {
  const cudaStream_t stream = cnn.Stream();
  events.Record(0, stream);
  GatherBatch(data.images.Get(), data.labels.Get(), d_order.Get(), nullptr,
              batch, norm, buf.x.Get(), buf.labels.Get(), stream);
  events.Record(1, stream);
  cnn.Forward(buf.x.Get(), batch);
  events.Record(2, stream);
  cnn.Loss(buf.labels.Get(), batch, buf.stats.Get(), buf.stats.Get() + 1);
  events.Record(3, stream);
  cnn.Backward(buf.x.Get(), buf.labels.Get(), batch);
  events.Record(4, stream);
  cnn.Update(buf.lr.Get(), SgdConfig{});
  events.Record(stage_count, stream);
}

void BenchOne(const Dataset& host_data, ConvAlgo algo, int batch, int steps) {
  Cnn cnn(batch, algo);
  const cudaStream_t stream = cnn.Stream();
  cnn.SetParams(InitParams(data_seed));
  const GpuDataset data(host_data, stream);
  std::vector<int> order(batch);
  for (int i = 0; i < batch; ++i) {
    order[i] = i % host_data.count;
  }
  DeviceInts d_order(batch);
  d_order.CopyFromHost(order, stream);
  const Normalization norm = ComputeNormalization(host_data);
  StepBuffers buf(batch);
  CUDA_CHECK(cudaMemsetAsync(buf.lr.Get(), 0, sizeof(float), stream));
  StageEvents events;
  StepTimes times;
  for (int s = 0; s < warmup_steps + steps; ++s) {
    RunStep(cnn, data, d_order, norm, batch, buf, events);
    if (s < warmup_steps) {
      events.Ms(0, stage_count);
      continue;
    }
    for (int k = 0; k < stage_count; ++k) {
      times.stage[k].push_back(events.Ms(k, k + 1));
    }
    times.total.push_back(events.Ms(0, stage_count));
  }
  const double median = Median(times.total);
  std::printf("%6s %6d", ConvAlgoName(algo), batch);
  for (const std::vector<double>& stage : times.stage) {
    std::printf(" %9.3f", Median(stage));
  }
  std::printf(" %9.3f %9.3f %9.3f %9.0f %8.1f %8.1f\n", median,
              *std::min_element(times.total.begin(), times.total.end()),
              *std::max_element(times.total.begin(), times.total.end()),
              1000.0 * batch / median, cnn.DeviceBytes() / mib,
              cnn.WorkspaceBytes() / mib);
  std::printf("       conv algorithms: %s\n", cnn.ConvAlgorithms().c_str());
}

int Run(const BenchOptions& options) {
  const int largest =
      *std::max_element(options.batches.begin(), options.batches.end());
  Dataset data = options.data_path.empty() ? RandomData(largest)
                                           : ReadCifar(options.data_path);
  CUDA_CHECK(cudaFree(nullptr));
  std::printf("data=%s samples=%d steps=%d (after %d warm-up), ms\n",
              options.data_path.empty() ? "random" : options.data_path.c_str(),
              data.count, options.steps, warmup_steps);
  std::printf("%6s %6s", "algo", "batch");
  for (const char* name : stage_names) {
    std::printf(" %9s", name);
  }
  std::printf(" %9s %9s %9s %9s %8s %8s\n", "step", "min", "max", "img/s",
              "net_mib", "ws_mib");
  for (const int batch : options.batches) {
    for (const ConvAlgo algo : options.algos) {
      BenchOne(data, algo, batch, options.steps);
    }
  }
  return EXIT_SUCCESS;
}

}  // namespace
}  // namespace lab5

int main(int argc, char** argv) {
  try {
    const std::vector<std::string> args(argv + 1, argv + argc);
    return lab5::Run(lab5::ParseBenchArgs(args));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}
