/**
 * @file eval.cu
 * @brief Evaluation over a data set and the Scan-based list of errors.
 */

#include "modes/eval.h"

// Standard library and the remaining project headers.
#include <algorithm>
#include <numeric>

#include "kernels/scan.h"

namespace lab5 {
namespace {

constexpr int map_block = 256;

// mask[i] = 1 where the prediction differs from the label.
__global__ void MismatchKernel(const int* __restrict__ pred,
                               const int* __restrict__ labels, int n,
                               int* __restrict__ mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    mask[i] = pred[i] != labels[i] ? 1 : 0;
  }
}

// Dense list of the indices i with d_pred[i] != d_labels[i], in order. The
// copy of the count is the only point where the host waits.
std::vector<int> ErrorList(const int* d_pred, const int* d_labels, int n,
                           cudaStream_t stream) {
  DeviceInts d_mask(n);
  DeviceInts d_scan(n);
  DeviceInts d_temp(ScanTempCount(n));
  DeviceInts d_indices(n);
  DeviceInts d_count(1);
  if (n > 0) {
    MismatchKernel<<<(n + map_block - 1) / map_block, map_block, 0, stream>>>(
        d_pred, d_labels, n, d_mask.Get());
    CUDA_CHECK(cudaGetLastError());
  }
  CompactIndices(d_mask.Get(), n, d_scan.Get(), d_temp.Get(), d_indices.Get(),
                 d_count.Get(), stream);
  const int count = d_count.CopyToHost(1, stream)[0];
  return d_indices.CopyToHost(count, stream);
}

}  // namespace

GpuDataset::GpuDataset(const Dataset& data, cudaStream_t stream)
    : count(data.count),
      images(data.images.size()),
      labels(data.labels.size()) {
  images.CopyFromHost(data.images, stream);
  labels.CopyFromHost(data.labels, stream);
}

EvalResult Evaluate(Cnn& cnn, const GpuDataset& data,
                    const Normalization& norm) {
  const cudaStream_t stream = cnn.Stream();
  const int n = data.count;
  const int chunk = cnn.Capacity();
  const int chunks = (n + chunk - 1) / chunk;
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  DeviceInts d_order(n);
  d_order.CopyFromHost(order, stream);
  DeviceFloats d_x(static_cast<std::size_t>(chunk) * image_bytes);
  DeviceInts d_batch_labels(chunk);
  DeviceInts d_pred(n);
  DeviceFloats d_loss(chunks);
  DeviceFloats d_correct(chunks);
  for (int b = 0; b < chunks; ++b) {
    const int offset = b * chunk;
    const int rows = std::min(chunk, n - offset);
    GatherBatch(data.images.Get(), data.labels.Get(), d_order.Get() + offset,
                nullptr, rows, norm, d_x.Get(), d_batch_labels.Get(), stream);
    cnn.Forward(d_x.Get(), rows);
    cnn.Loss(d_batch_labels.Get(), rows, d_loss.Get() + b, d_correct.Get() + b);
    CUDA_CHECK(cudaMemcpyAsync(d_pred.Get() + offset, cnn.Predictions(),
                               rows * sizeof(int), cudaMemcpyDeviceToDevice,
                               stream));
  }
  EvalResult result;
  const std::vector<float> losses = d_loss.CopyToHost(chunks, stream);
  const std::vector<float> correct = d_correct.CopyToHost(chunks, stream);
  double correct_sum = 0.0;
  for (int b = 0; b < chunks; ++b) {
    result.loss +=
        static_cast<double>(losses[b]) * std::min(chunk, n - b * chunk) / n;
    correct_sum += correct[b];
  }
  result.accuracy = correct_sum / n;
  result.predictions = d_pred.CopyToHost(n, stream);
  result.errors = ErrorList(d_pred.Get(), data.labels.Get(), n, stream);
  return result;
}

}  // namespace lab5
