#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include "test.cuh"

double CalculateGamma(int k, double u) {
  const double q = 2.0 * k * u;
  return q / (1.0 - q);
}

ComparisonResult CompareVectors(const float* computed, const double* reference,
                                const double* s, size_t size, int k) {
  ComparisonResult result{true, 0.0, 0, ""};

  const double gamma_fp32 = CalculateGamma(k, 0x1p-24);
  const double gamma_fp64 = CalculateGamma(k, 0x1p-53);

  for (size_t i = 0; i < size; ++i) {
    if (!std::isfinite(computed[i]) || !std::isfinite(reference[i]) ||
        !std::isfinite(s[i]) || s[i] < 0.0) {
      result.passed = false;
      result.error_count++;
      result.error = INFINITY;
      continue;
    }

    double error = std::abs(static_cast<double>(computed[i]) - reference[i]);

    double s_upper = s[i] / (1.0 - gamma_fp64);

    double tolerance = std::nextafter((gamma_fp32 + gamma_fp64) * s_upper,
                                      std::numeric_limits<double>::infinity());

    if (error > result.error) {
      result.error = error;
    }

    if (error > tolerance) {
      result.passed = false;
      result.error_count++;

      if (result.error_count <= 5) {
        std::cout << "Index: " << i << ", computed: " << computed[i]
                  << ", reference: " << reference[i] << ", error: " << error
                  << ", tolerance: " << tolerance << '\n';
      }
    }
  }

  if (result.passed) {
    result.message = "PASSED (error = " + std::to_string(result.error) + ")";
  } else {
    result.message = "FAILED (errors = " + std::to_string(result.error_count) +
                     ", max_error = " + std::to_string(result.error) + ")";
  }

  return result;
}

float* GenerateTestData(int m, int n, int seed) {
  size_t shape = static_cast<size_t>(m) * n;
  float* data = new float[shape];
  srand(seed);
  for (int i = 0; i < shape; ++i) {
    data[i] = static_cast<float>(rand()) / RAND_MAX * 200.0f - 100.0f;
  }
  return data;
}
