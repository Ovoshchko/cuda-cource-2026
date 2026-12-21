#pragma once

#include <memory>
#include <type_traits>

#include "cuda_utils.h"

namespace lab5 {

class CudaEvent {
 public:
  CudaEvent() {
    cudaEvent_t event = nullptr;
    CheckCuda(cudaEventCreate(&event), "cudaEventCreate");
    event_.reset(event);
  }

  void Record(cudaStream_t stream) const {
    CheckCuda(cudaEventRecord(event_.get(), stream), "cudaEventRecord");
  }

  void WaitOn(cudaStream_t stream) const {
    CheckCuda(cudaStreamWaitEvent(stream, event_.get(), 0),
              "cudaStreamWaitEvent");
  }

  void Wait() const {
    CheckCuda(cudaEventSynchronize(event_.get()), "cudaEventSynchronize");
  }

  float MillisecondsSince(const CudaEvent &start) const {
    float elapsed = 0.0f;
    CheckCuda(cudaEventElapsedTime(&elapsed, start.event_.get(), event_.get()),
              "cudaEventElapsedTime");
    return elapsed;
  }

 private:
  std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                  decltype(&cudaEventDestroy)>
      event_{nullptr, cudaEventDestroy};
};

}  // namespace lab5
