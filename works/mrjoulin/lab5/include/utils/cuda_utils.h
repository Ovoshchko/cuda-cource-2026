/**
 * @file cuda_utils.h
 * @brief Error checks for CUDA, cuBLAS and cuDNN, a device array and an event
 * timer.
 */

#ifndef LAB5_UTILS_CUDA_UTILS_H
#define LAB5_UTILS_CUDA_UTILS_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <vector>

namespace lab5 {

/** Each check throws RuntimeFailure naming the failed call and its location. */
void CheckCuda(cudaError_t err, const char* call, const char* file, int line);
void CheckCublas(cublasStatus_t status, const char* call, const char* file,
                 int line);
void CheckCudnn(cudnnStatus_t status, const char* call, const char* file,
                int line);

}  // namespace lab5

#define CUDA_CHECK(call) lab5::CheckCuda((call), #call, __FILE__, __LINE__)
#define CUBLAS_CHECK(call) lab5::CheckCublas((call), #call, __FILE__, __LINE__)
#define CUDNN_CHECK(call) lab5::CheckCudnn((call), #call, __FILE__, __LINE__)

namespace lab5 {

/** Owns a device array of count elements of T. Not copyable. */
template <typename T>
class DeviceArray {
 public:
  explicit DeviceArray(std::size_t count) : count_(count) {
    if (count > 0) {
      CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
    }
  }
  ~DeviceArray() { cudaFree(ptr_); }

  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  T* Get() const { return ptr_; }
  std::size_t Count() const { return count_; }

  /**
   * Copies host.size() elements to the start of the array, in order with the
   * other work of the stream. Pageable memory is staged before the call
   * returns, so the host vector may go away right after.
   */
  void CopyFromHost(const std::vector<T>& host, cudaStream_t stream) {
    if (!host.empty()) {
      CUDA_CHECK(cudaMemcpyAsync(ptr_, host.data(), host.size() * sizeof(T),
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  /** Waits for the stream and copies the first count elements back. */
  std::vector<T> CopyToHost(std::size_t count, cudaStream_t stream) const {
    std::vector<T> host(count);
    if (count > 0) {
      CUDA_CHECK(cudaMemcpyAsync(host.data(), ptr_, count * sizeof(T),
                                 cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
  }

 private:
  T* ptr_ = nullptr;
  std::size_t count_ = 0;
};

using DeviceFloats = DeviceArray<float>;
using DeviceInts = DeviceArray<int>;

/** Pair of CUDA events recorded on one stream. */
class GpuTimer {
 public:
  explicit GpuTimer(cudaStream_t stream = nullptr) : stream_(stream) {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }

  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  void Start() { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

  /** Records the stop event, waits for it and returns the interval in ms. */
  float StopMs() {
    CUDA_CHECK(cudaEventRecord(stop_, stream_));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};

}  // namespace lab5

#endif  // LAB5_UTILS_CUDA_UTILS_H
