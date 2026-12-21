#pragma once

#include <algorithm>
#include <array>

#include "cuda_buffer.h"

class Event {
 public:
  Event() { CheckCuda(cudaEventCreate(&event_), "cudaEventCreate"); }
  ~Event() { cudaEventDestroy(event_); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  void Record() const { CheckCuda(cudaEventRecord(event_), "cudaEventRecord"); }

  float ElapsedAfter(const Event& start) const {
    CheckCuda(cudaEventSynchronize(event_), "cudaEventSynchronize");
    float ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&ms, start.event_, event_),
              "cudaEventElapsedTime");
    return ms;
  }

 private:
  cudaEvent_t event_;
};

template <typename Operation>
float Measure(Operation operation) {
  constexpr int warmups = 3;
  constexpr int repeats = 15;
  for (int i = 0; i < warmups; ++i) {
    operation();
  }
  CheckCuda(cudaDeviceSynchronize(), "benchmark warmup");
  const Event start;
  const Event stop;
  std::array<float, repeats> samples{};
  for (float& sample : samples) {
    start.Record();
    operation();
    stop.Record();
    sample = stop.ElapsedAfter(start);
  }
  std::sort(samples.begin(), samples.end());
  return samples[repeats / 2];
}

void RunBankExperiment();
