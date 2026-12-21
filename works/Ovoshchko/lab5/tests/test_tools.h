#pragma once

#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

#include "cuda_event.h"

namespace lab5::test {

template <typename T>
DeviceBuffer<T> Upload(const std::vector<T> &values, CudaStream stream) {
  auto buffer = AllocateDevice<T>(values.size());
  if (!values.empty()) {
    CopyCuda(buffer.get(), values.data(), values.size(), cudaMemcpyHostToDevice,
             stream);
  }
  return buffer;
}

template <typename T>
std::vector<T> Download(const T *buffer, std::size_t count, CudaStream stream) {
  std::vector<T> values(count);
  if (count != 0) {
    CopyCuda(values.data(), buffer, count, cudaMemcpyDeviceToHost, stream);
    CheckCuda(cudaStreamSynchronize(stream), "Download test data");
  }
  return values;
}

template <typename Work>
float Measure(CudaStream stream, int repeats, Work work) {
  work();
  CudaEvent start;
  CudaEvent end;
  start.Record(stream);
  for (int i = 0; i < repeats; ++i) {
    work();
  }
  end.Record(stream);
  end.Wait();
  return end.MillisecondsSince(start) / repeats;
}

template <typename Range>
void PrintValues(std::string_view name, const Range &values) {
  std::cout << name
            << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (auto value : values) {
    std::cout << ' ' << value;
  }
  std::cout << '\n';
}

}  // namespace lab5::test
