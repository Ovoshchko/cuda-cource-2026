#pragma once

#include <cuda_runtime.h>

struct Shape {
  int m;
  int k;
  int n;
};

enum class Mode { naive, tiled };

constexpr bool SupportedTile(int tile) {
  return tile == 8 || tile == 16 || tile == 32;
}

void LaunchMatmul(const float* a, const float* b, float* c, Shape shape,
                  Mode mode, int tile);
cudaFuncAttributes MatmulAttributes(Mode mode, int tile);
