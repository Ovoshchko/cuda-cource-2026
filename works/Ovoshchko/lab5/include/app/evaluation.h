#pragma once

#include <cstddef>
#include <vector>

namespace lab5 {

struct Evaluation {
  std::vector<int> predictions;
  std::vector<int> error_mask;
  std::size_t correct = 0;

  double Accuracy() const;
};

// Append one batch of host logits [count, 100] and fine labels in input order.
void AccumulateEvaluation(const float *logits, const int *labels,
                          std::size_t count, Evaluation &result);

}  // namespace lab5
