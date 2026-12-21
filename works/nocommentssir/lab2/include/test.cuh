#ifndef TEST_H
#define TEST_H

#include <string>

struct ComparisonResult {
  bool passed;
  float error;
  int error_count;
  std::string message;
};

ComparisonResult CompareVectors(const float* computed, const double* reference,
                                const double* s, size_t size, int k);

float* GenerateTestData(int m, int n, int seed = 42);

#endif  // TEST_H
