#include "io/output.h"

#include <algorithm>
#include <fstream>
#include <locale>
#include <stdexcept>

#include "io/cifar100.h"

namespace lab5 {
namespace {

template <typename T>
void WriteLines(const std::filesystem::path &path,
                const std::vector<T> &values) {
  std::ofstream output(path);
  output.imbue(std::locale::classic());
  for (T value : values) {
    output << value << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write output: " + path.string());
  }
}

}  // namespace

void RejectOutputAlias(const std::filesystem::path &output,
                       const std::filesystem::path &source) {
  if (std::filesystem::exists(output) &&
      std::filesystem::equivalent(output, source)) {
    throw std::runtime_error("Output aliases an input file: " +
                             output.string());
  }
}

void WritePredictions(const std::filesystem::path &path,
                      const std::vector<int> &predictions) {
  if (!std::all_of(predictions.begin(), predictions.end(), [](int label) {
        return label >= 0 && label < class_count_constant;
      })) {
    throw std::runtime_error("Prediction outside the CIFAR-100 class range");
  }
  WriteLines(path, predictions);
}

void WriteErrorIndices(const std::filesystem::path &path,
                       const std::vector<std::size_t> &indices) {
  WriteLines(path, indices);
}

}  // namespace lab5
