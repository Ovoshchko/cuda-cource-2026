#include <cmath>
#include <iostream>
#include <vector>

#include "io/cifar100.h"
#include "kernels/kernels.h"
#include "test_tools.h"

namespace {

using namespace lab5;
using namespace lab5::test;

constexpr int repeats_constant = 20;

void FillLayerNormInputs(std::vector<float> &input, std::vector<float> &dy,
                         std::vector<float> &gamma, std::vector<float> &beta) {
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = 2.0f + std::sin(i * 0.21f) + std::cos(i * 0.07f);
    dy[i] = std::cos(i * 0.13f);
  }
  for (std::size_t i = 0; i < gamma.size(); ++i) {
    gamma[i] = 1.0f + 0.25f * std::sin(i * 0.29f);
    beta[i] = 0.3f * std::cos(i * 0.51f);
  }
}

void PrintLayerNormOutputs(std::size_t rows, std::size_t features,
                           CudaStream stream, const float *y, const float *mean,
                           const float *inv, const float *dx, const float *dg,
                           const float *db) {
  const auto count = rows * features;
  PrintValues("output", Download(y, count, stream));
  PrintValues("mean", Download(mean, rows, stream));
  PrintValues("inverse_stddev", Download(inv, rows, stream));
  PrintValues("dx", Download(dx, count, stream));
  PrintValues("dgamma", Download(dg, features, stream));
  PrintValues("dbeta", Download(db, features, stream));
}

void LayerNormCase(std::size_t rows, std::size_t features, CudaStream stream) {
  const auto count = rows * features;
  constexpr float epsilon = 1e-5f;
  std::vector<float> input(count), dy(count), gamma(features), beta(features);
  FillLayerNormInputs(input, dy, gamma, beta);
  const auto x = Upload(input, stream);
  const auto dz = Upload(dy, stream);
  const auto scale = Upload(gamma, stream);
  const auto bias = Upload(beta, stream);
  const auto y = AllocateDevice<float>(count);
  const auto mean = AllocateDevice<float>(rows);
  const auto inv = AllocateDevice<float>(rows);
  const auto dx = AllocateDevice<float>(count);
  const auto dg = AllocateDevice<float>(features);
  const auto db = AllocateDevice<float>(features);
  const auto forward_ms = Measure(stream, repeats_constant, [&] {
    LayerNormForward(x.get(), scale.get(), bias.get(), rows, features, epsilon,
                     y.get(), mean.get(), inv.get(), stream);
  });
  const auto bytes = LayerNormWorkspaceBytes(rows, features);
  auto workspace = AllocateDevice<unsigned char>(bytes);
  const auto backward_ms = Measure(stream, repeats_constant, [&] {
    LayerNormBackward(x.get(), scale.get(), dz.get(), mean.get(), inv.get(),
                      rows, features, dx.get(), dg.get(), db.get(), stream,
                      workspace.get(), bytes);
  });
  std::cout << "case layernorm " << rows << ' ' << features << ' ' << epsilon
            << '\n';
  PrintValues("input", input);
  PrintValues("dy", dy);
  PrintValues("gamma", gamma);
  PrintValues("beta", beta);
  PrintLayerNormOutputs(rows, features, stream, y.get(), mean.get(), inv.get(),
                        dx.get(), dg.get(), db.get());
  std::cout << "timing " << forward_ms << ' ' << backward_ms << '\n';
}

void SoftmaxCase(std::size_t rows, CudaStream stream) {
  const auto count = rows * class_count_constant;
  std::vector<float> logits(count);
  std::vector<int> labels(rows);
  for (std::size_t row = 0; row < rows; ++row) {
    labels[row] = (13 + row * 17) % class_count_constant;
    for (int col = 0; col < class_count_constant; ++col) {
      const auto i = row * class_count_constant + col;
      logits[i] = (row % 2 == 0 ? 1000.0f : -1000.0f) + std::cos(i * 0.31f);
    }
  }
  logits[labels[0]] = -1000.0f;
  const auto x = Upload(logits, stream);
  const auto targets = Upload(labels, stream);
  const auto probabilities = AllocateDevice<float>(count);
  const auto mean_loss = AllocateDevice<float>(1);
  const auto dx = AllocateDevice<float>(count);
  const auto forward_ms = Measure(stream, repeats_constant, [&] {
    SoftmaxCrossEntropyForward(x.get(), targets.get(), rows,
                               probabilities.get(), mean_loss.get(), stream);
  });
  const auto backward_ms = Measure(stream, repeats_constant, [&] {
    SoftmaxCrossEntropyBackward(probabilities.get(), targets.get(), rows,
                                dx.get(), stream);
  });
  std::cout << "case softmax " << rows << ' ' << class_count_constant << '\n';
  PrintValues("logits", logits);
  PrintValues("labels", labels);
  PrintValues("probabilities", Download(probabilities.get(), count, stream));
  PrintValues("loss", Download(mean_loss.get(), 1, stream));
  PrintValues("dx", Download(dx.get(), count, stream));
  std::cout << "timing " << forward_ms << ' ' << backward_ms << '\n';
}

}  // namespace

int main() {
  try {
    auto stream = lab5::MakeCudaStream();
    LayerNormCase(2, 7, stream.get());
    LayerNormCase(3, 512, stream.get());
    LayerNormCase(32, 512, stream.get());
    SoftmaxCase(3, stream.get());
    SoftmaxCase(257, stream.get());
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
