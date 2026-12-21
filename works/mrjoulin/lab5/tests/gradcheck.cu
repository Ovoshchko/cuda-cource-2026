/**
 * @file gradcheck.cu
 * @brief Dumps of the own operations and of the whole network for
 * comparison with PyTorch in check.py, plus central finite differences.
 *
 * Usage:
 *   gradcheck ops <dump.bin> <seed>          LayerNorm and softmax CE
 *   gradcheck net <dump.bin> <n> <seed> <lr> [fixed|auto]
 *       two SGD steps on one batch
 *   gradcheck gather <dump.bin> <seed>       batch gather and augmentation
 *   gradcheck init <train.bin> <out.ckpt> <seed>
 *       checkpoint with the initial weights the trainer would use, for the
 *       PyTorch reference training
 *
 * Dump: records of a 32-byte zero-padded name, an int64 count and count
 * float32 values.
 */

#include "kernels/cnn.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "kernels/batch.h"
#include "kernels/layer_norm.h"
#include "kernels/reduce.h"
#include "kernels/softmax.h"
#include "modes/train.h"
#include "utils/cuda_utils.h"
#include "utils/data_io.h"
#include "utils/errors.h"

namespace lab5 {
namespace {

constexpr int name_bytes = 32;
constexpr int ln_rows = 4;
constexpr int ln_features = 64;
constexpr int ce_rows = 5;
constexpr float fd_step = 1e-2f;

class Dump {
 public:
  explicit Dump(const std::string& path)
      : file_(std::fopen(path.c_str(), "wb")) {
    if (file_ == nullptr) {
      throw RuntimeFailure("cannot write '" + path + "'");
    }
  }
  ~Dump() { std::fclose(file_); }
  Dump(const Dump&) = delete;
  Dump& operator=(const Dump&) = delete;

  void Write(const char* name, const std::vector<float>& values) {
    char padded[name_bytes] = {};
    std::strncpy(padded, name, name_bytes - 1);
    const auto count = static_cast<std::int64_t>(values.size());
    std::fwrite(padded, 1, name_bytes, file_);
    std::fwrite(&count, sizeof(count), 1, file_);
    std::fwrite(values.data(), sizeof(float), values.size(), file_);
  }

 private:
  std::FILE* file_;
};

std::vector<float> Random(std::size_t count, float mean, float spread,
                          std::mt19937& rng) {
  std::normal_distribution<float> dist(mean, spread);
  std::vector<float> values(count);
  for (float& value : values) {
    value = dist(rng);
  }
  return values;
}

std::vector<float> ToFloats(const std::vector<int>& values) {
  return std::vector<float>(values.begin(), values.end());
}

template <typename T>
std::vector<float> Fetch(const T* d_ptr, std::size_t count) {
  std::vector<T> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), d_ptr, count * sizeof(T),
                        cudaMemcpyDeviceToHost));
  return std::vector<float>(host.begin(), host.end());
}

// ---------------------------------------------------------------------------
// LayerNorm and softmax cross-entropy
// ---------------------------------------------------------------------------

struct LayerNormCase {
  std::vector<float> x, gamma, beta, r;  // loss L = sum r * y
};

// L = sum r * y in double over the float32 GPU output.
double LayerNormLoss(const LayerNormCase& c) {
  const int count = ln_rows * ln_features;
  DeviceFloats d_x(count), d_g(ln_features), d_b(ln_features), d_y(count);
  DeviceFloats d_mean(ln_rows), d_rstd(ln_rows);
  d_x.CopyFromHost(c.x, nullptr);
  d_g.CopyFromHost(c.gamma, nullptr);
  d_b.CopyFromHost(c.beta, nullptr);
  LayerNormForward(d_x.Get(), d_g.Get(), d_b.Get(), ln_rows, ln_features,
                   d_y.Get(), d_mean.Get(), d_rstd.Get(), nullptr);
  const std::vector<float> y = d_y.CopyToHost(count, nullptr);
  double loss = 0.0;
  for (int i = 0; i < count; ++i) {
    loss += static_cast<double>(c.r[i]) * y[i];
  }
  return loss;
}

// Central differences of LayerNormLoss over every element of c.*member.
std::vector<float> LayerNormFd(LayerNormCase& c,
                               std::vector<float> LayerNormCase::*member) {
  std::vector<float>& values = c.*member;
  std::vector<float> fd(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float base = values[i];
    values[i] = base + fd_step;
    const double plus = LayerNormLoss(c);
    values[i] = base - fd_step;
    const double minus = LayerNormLoss(c);
    values[i] = base;
    fd[i] = static_cast<float>((plus - minus) / (2.0 * fd_step));
  }
  return fd;
}

void CheckLayerNorm(Dump& dump, std::mt19937& rng) {
  const int count = ln_rows * ln_features;
  LayerNormCase c{
      Random(count, 0.5f, 2.0f, rng), Random(ln_features, 1.0f, 0.3f, rng),
      Random(ln_features, 0.0f, 0.3f, rng), Random(count, 0.0f, 1.0f, rng)};
  DeviceFloats d_x(count), d_g(ln_features), d_b(ln_features), d_y(count);
  DeviceFloats d_mean(ln_rows), d_rstd(ln_rows), d_dy(count), d_dx(count);
  DeviceFloats d_dg(ln_features), d_db(ln_features);
  d_x.CopyFromHost(c.x, nullptr);
  d_g.CopyFromHost(c.gamma, nullptr);
  d_b.CopyFromHost(c.beta, nullptr);
  d_dy.CopyFromHost(c.r, nullptr);
  LayerNormForward(d_x.Get(), d_g.Get(), d_b.Get(), ln_rows, ln_features,
                   d_y.Get(), d_mean.Get(), d_rstd.Get(), nullptr);
  LayerNormBackward(d_x.Get(), d_g.Get(), d_mean.Get(), d_rstd.Get(),
                    d_dy.Get(), ln_rows, ln_features, d_dx.Get(), d_dg.Get(),
                    d_db.Get(), nullptr);
  dump.Write("ln_x", c.x);
  dump.Write("ln_gamma", c.gamma);
  dump.Write("ln_beta", c.beta);
  dump.Write("ln_dy", c.r);
  dump.Write("ln_y", d_y.CopyToHost(count, nullptr));
  dump.Write("ln_dx", d_dx.CopyToHost(count, nullptr));
  dump.Write("ln_dgamma", d_dg.CopyToHost(ln_features, nullptr));
  dump.Write("ln_dbeta", d_db.CopyToHost(ln_features, nullptr));
  dump.Write("ln_fd_dx", LayerNormFd(c, &LayerNormCase::x));
  dump.Write("ln_fd_dgamma", LayerNormFd(c, &LayerNormCase::gamma));
  dump.Write("ln_fd_dbeta", LayerNormFd(c, &LayerNormCase::beta));
}

// Mean cross-entropy of the batch, computed on the GPU.
float CrossEntropy(const std::vector<float>& logits, const DeviceInts& d_labels,
                   DeviceFloats& d_probs, DeviceFloats& d_dlogits) {
  const int count = ce_rows * class_count;
  DeviceFloats d_logits(count), d_rows(ce_rows), d_correct(ce_rows);
  DeviceFloats d_partial(ReducePartialCount(ce_rows)), d_loss(1);
  DeviceInts d_pred(ce_rows);
  d_logits.CopyFromHost(logits, nullptr);
  SoftmaxCrossEntropy(d_logits.Get(), d_labels.Get(), ce_rows, class_count,
                      d_probs.Get(), d_rows.Get(), d_pred.Get(),
                      d_correct.Get(), nullptr);
  ReduceSum(d_rows.Get(), ce_rows, 1.0f / ce_rows, d_partial.Get(),
            d_loss.Get(), nullptr);
  SoftmaxCrossEntropyBackward(d_probs.Get(), d_labels.Get(), ce_rows,
                              class_count, d_dlogits.Get(), nullptr);
  return d_loss.CopyToHost(1, nullptr)[0];
}

void CheckCrossEntropy(Dump& dump, std::mt19937& rng) {
  const int count = ce_rows * class_count;
  std::vector<float> logits = Random(count, 0.0f, 3.0f, rng);
  for (int j = 0; j < class_count; ++j) {
    logits[j] += 1000.0f;  // row 0: exp overflows without the max shift
  }
  std::uniform_int_distribution<int> label_dist(0, class_count - 1);
  std::vector<int> labels(ce_rows);
  for (int& label : labels) {
    label = label_dist(rng);
  }
  DeviceInts d_labels(ce_rows);
  d_labels.CopyFromHost(labels, nullptr);
  DeviceFloats d_probs(count), d_dlogits(count);
  const float loss = CrossEntropy(logits, d_labels, d_probs, d_dlogits);
  dump.Write("ce_logits", logits);
  dump.Write("ce_labels", ToFloats(labels));
  dump.Write("ce_probs", d_probs.CopyToHost(count, nullptr));
  dump.Write("ce_loss", {loss});
  dump.Write("ce_dlogits", d_dlogits.CopyToHost(count, nullptr));
  std::vector<float> fd(count);
  DeviceFloats d_tmp_p(count), d_tmp_d(count);
  for (int i = 0; i < count; ++i) {
    const float base = logits[i];
    logits[i] = base + fd_step;
    const float plus = CrossEntropy(logits, d_labels, d_tmp_p, d_tmp_d);
    logits[i] = base - fd_step;
    const float minus = CrossEntropy(logits, d_labels, d_tmp_p, d_tmp_d);
    logits[i] = base;
    fd[i] = (plus - minus) / (2.0f * fd_step);
  }
  dump.Write("ce_fd_dlogits", fd);
}

// ---------------------------------------------------------------------------
// Whole network and the batch gather
// ---------------------------------------------------------------------------

struct Batch {
  std::vector<std::uint8_t> images;
  std::vector<int> labels;
  std::vector<int> order;
};

Batch RandomBatch(int n, std::mt19937& rng) {
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> label(0, class_count - 1);
  Batch batch{
      std::vector<std::uint8_t>(static_cast<std::size_t>(n) * image_bytes),
      std::vector<int>(n), std::vector<int>(n)};
  for (std::uint8_t& value : batch.images) {
    value = static_cast<std::uint8_t>(byte(rng));
  }
  for (int i = 0; i < n; ++i) {
    batch.labels[i] = label(rng);
    batch.order[i] = n - 1 - i;  // reversed, so the gather is visible
  }
  return batch;
}

// Activations of the last Forward as "<prefix><name>"; the ReLU outputs give
// check.py our ReLU masks.
void DumpActivations(Dump& dump, const Cnn& cnn, int n,
                     const std::string& prefix) {
  const auto rows = static_cast<std::size_t>(n);
  auto write = [&](const char* name, const std::vector<float>& values) {
    dump.Write((prefix + name).c_str(), values);
  };
  for (int k = 0; k < conv_count; ++k) {
    const std::string name = "conv" + std::to_string(k + 1);
    write(name.c_str(),
          Fetch(cnn.ConvOutput(k), rows * conv_specs[k].ConvOutput()));
  }
  write("flat", Fetch(cnn.Flat(), rows * flat_features));
  write("fc1", Fetch(cnn.Fc1(), rows * fc1_features));
  write("norm", Fetch(cnn.Norm(), rows * fc1_features));
  write("relu1", Fetch(cnn.Relu1(), rows * fc1_features));
  write("fc2", Fetch(cnn.Fc2(), rows * fc2_features));
  write("logits", Fetch(cnn.Logits(), rows * class_count));
  write("probs", Fetch(cnn.Probs(), rows * class_count));
  write("pred", Fetch(cnn.Predictions(), n));
}

Normalization FixedNorm() {
  Normalization norm;
  const float mean[image_channels] = {129.3f, 124.1f, 112.4f};
  const float std[image_channels] = {68.2f, 65.4f, 70.4f};
  for (int c = 0; c < image_channels; ++c) {
    norm.mean[c] = mean[c];
    norm.std[c] = std[c];
  }
  return norm;
}

// Forward and loss, then backward and one SGD step; dumps the loss, the
// activations, the gradients and the parameters after the step.
void NetStep(Dump& dump, Cnn& cnn, const float* d_x, const int* d_labels, int n,
             const float* d_lr, const std::string& prefix) {
  DeviceFloats d_loss(1);
  DeviceFloats d_correct(1);
  cnn.Forward(d_x, n);
  cnn.Loss(d_labels, n, d_loss.Get(), d_correct.Get());
  dump.Write((prefix + "loss").c_str(), d_loss.CopyToHost(1, cnn.Stream()));
  DumpActivations(dump, cnn, n, prefix);
  cnn.Backward(d_x, d_labels, n);
  dump.Write((prefix + "grads").c_str(), cnn.Grads());
  cnn.Update(d_lr, SgdConfig{});
  dump.Write((prefix + "params").c_str(), cnn.Params());
}

void CheckNet(Dump& dump, int n, std::mt19937& rng, float lr, ConvAlgo algo) {
  const Batch batch = RandomBatch(n, rng);
  Cnn cnn(n, algo);
  const cudaStream_t stream = cnn.Stream();
  DeviceArray<std::uint8_t> d_images(batch.images.size());
  DeviceInts d_labels(n), d_order(n), d_batch_labels(n);
  DeviceFloats d_x(static_cast<std::size_t>(n) * image_bytes), d_lr(1);
  d_images.CopyFromHost(batch.images, stream);
  d_labels.CopyFromHost(batch.labels, stream);
  d_order.CopyFromHost(batch.order, stream);
  d_lr.CopyFromHost({lr}, stream);
  const std::vector<float> params = InitParams(rng());
  cnn.SetParams(params);
  GatherBatch(d_images.Get(), d_labels.Get(), d_order.Get(), nullptr, n,
              FixedNorm(), d_x.Get(), d_batch_labels.Get(), stream);
  dump.Write("x", d_x.CopyToHost(d_x.Count(), stream));
  dump.Write("labels", ToFloats(d_batch_labels.CopyToHost(n, stream)));
  dump.Write("params0", params);
  NetStep(dump, cnn, d_x.Get(), d_batch_labels.Get(), n, d_lr.Get(), "step1_");
  NetStep(dump, cnn, d_x.Get(), d_batch_labels.Get(), n, d_lr.Get(), "step2_");
}

// Gather of a shuffled batch with every kind of augmentation code.
void CheckGather(Dump& dump, std::mt19937& rng) {
  constexpr int count = 9;
  const Batch batch = RandomBatch(count, rng);
  std::vector<int> order(batch.order);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int> aug(count);
  for (int i = 0; i < count; ++i) {
    aug[i] = AugmentCode(i % 2 == 1, i - max_shift, max_shift - i);
  }
  DeviceArray<std::uint8_t> d_images(batch.images.size());
  DeviceInts d_labels(count), d_order(count), d_aug(count), d_out_labels(count);
  DeviceFloats d_x(static_cast<std::size_t>(count) * image_bytes);
  d_images.CopyFromHost(batch.images, nullptr);
  d_labels.CopyFromHost(batch.labels, nullptr);
  d_order.CopyFromHost(order, nullptr);
  d_aug.CopyFromHost(aug, nullptr);
  GatherBatch(d_images.Get(), d_labels.Get(), d_order.Get(), d_aug.Get(), count,
              FixedNorm(), d_x.Get(), d_out_labels.Get(), nullptr);
  dump.Write("images",
             std::vector<float>(batch.images.begin(), batch.images.end()));
  dump.Write("labels", ToFloats(batch.labels));
  dump.Write("order", ToFloats(order));
  dump.Write("aug", ToFloats(aug));
  dump.Write("x", d_x.CopyToHost(d_x.Count(), nullptr));
  dump.Write("out_labels", ToFloats(d_out_labels.CopyToHost(count, nullptr)));
}

int Run(const std::vector<std::string>& args) {
  if (args.size() < 3) {
    throw InputError(
        "usage: gradcheck ops|gather <dump> <seed> | net <dump> <n> <seed> "
        "<lr> [fixed|auto] | init <train.bin> <out.ckpt> <seed>");
  }
  if (args[0] == "init" && args.size() == 4) {
    const Checkpoint init{
        ComputeNormalization(ReadCifar(args[1])),
        InitParams(static_cast<std::uint32_t>(std::stoul(args[3])))};
    SaveCheckpoint(args[2], init);
    return EXIT_SUCCESS;
  }
  Dump dump(args[1]);
  if (args[0] == "net" && args.size() >= 5) {
    std::mt19937 rng(static_cast<std::uint32_t>(std::stoul(args[3])));
    const bool fixed = args.size() > 5 && args[5] == "fixed";
    CheckNet(dump, std::stoi(args[2]), rng, std::stof(args[4]),
             fixed ? ConvAlgo::Fixed : ConvAlgo::Auto);
    return EXIT_SUCCESS;
  }
  std::mt19937 rng(static_cast<std::uint32_t>(std::stoul(args[2])));
  if (args[0] == "ops") {
    CheckLayerNorm(dump, rng);
    CheckCrossEntropy(dump, rng);
  } else if (args[0] == "gather") {
    CheckGather(dump, rng);
  } else {
    throw InputError("unknown mode '" + args[0] + "'");
  }
  return EXIT_SUCCESS;
}

}  // namespace
}  // namespace lab5

int main(int argc, char** argv) {
  try {
    return lab5::Run(std::vector<std::string>(argv + 1, argv + argc));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}
