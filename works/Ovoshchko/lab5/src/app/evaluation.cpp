#include "app/evaluation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "io/cifar100.h"

namespace lab5 {

double Evaluation::Accuracy() const {
  if (predictions.empty()) {
    return 0.0;
  }
  return static_cast<double>(correct) / predictions.size();
}

void AccumulateEvaluation(const float *logits, const int *labels,
                          std::size_t count, Evaluation &result) {
  for (std::size_t row = 0; row < count; ++row) {
    const float *begin = logits + row * class_count_constant;
    const float *end = begin + class_count_constant;
    if (!std::all_of(begin, end,
                     [](float value) { return std::isfinite(value); })) {
      throw std::runtime_error("Evaluation logits must be finite");
    }
    const auto prediction =
        static_cast<int>(std::max_element(begin, end) - begin);
    const bool wrong = prediction != labels[row];
    result.predictions.push_back(prediction);
    result.error_mask.push_back(wrong);
    result.correct += !wrong;
  }
}

}  // namespace lab5
