/**
 * @file scan.cu
 * @brief Three-phase exclusive scan (tiles, block sums, offsets) and the
 * scatter that turns a mask into a dense list of indices.
 */

#include "kernels/scan.h"

// Project headers.
#include "kernels/warp.h"
#include "utils/cuda_utils.h"

namespace lab5 {
namespace {

constexpr int warps_per_block = scan_block / warp_size;
constexpr int map_block = 256;

int TileCount(int n) { return (n + scan_tile - 1) / scan_tile; }

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ int WarpInclusiveScan(int value) {
  const int lane = threadIdx.x % warp_size;
  for (int offset = 1; offset < warp_size; offset *= 2) {
    const int other = __shfl_up_sync(full_mask, value, offset);
    if (lane >= offset) {
      value += other;
    }
  }
  return value;
}

// Exclusive prefix of `value` over the threads of the block. Every thread of
// the block must call it.
__device__ int BlockExclusiveScan(int value) {
  __shared__ int warp_sums[warps_per_block];
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  const int inclusive = WarpInclusiveScan(value);
  if (lane == warp_size - 1) {
    warp_sums[warp] = inclusive;
  }
  __syncthreads();
  if (warp == 0) {
    const int sum = lane < warps_per_block ? warp_sums[lane] : 0;
    const int scanned = WarpInclusiveScan(sum);
    if (lane < warps_per_block) {
      warp_sums[lane] = scanned - sum;  // exclusive prefix of the warps
    }
  }
  __syncthreads();
  return warp_sums[warp] + inclusive - value;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Block b scans elements [b * scan_tile, (b + 1) * scan_tile). The tile goes
// through shared memory so that global loads and stores stay coalesced; each
// thread then scans scan_items consecutive elements. The tile total goes to
// block_sums[b] when block_sums is not null. `in` and `out` may be the same
// array (the scan of the block sums runs in place), so no __restrict__ there.
__global__ void __launch_bounds__(scan_block)
    ScanTileKernel(const int* in, int n, int* out,
                   int* __restrict__ block_sums) {
  __shared__ int tile[scan_tile];
  const int start = blockIdx.x * scan_tile;
  for (int k = threadIdx.x; k < scan_tile; k += scan_block) {
    tile[k] = start + k < n ? in[start + k] : 0;
  }
  __syncthreads();
  int local[scan_items];
  int sum = 0;
  for (int k = 0; k < scan_items; ++k) {
    local[k] = sum;
    sum += tile[threadIdx.x * scan_items + k];
  }
  const int prefix = BlockExclusiveScan(sum);
  __syncthreads();
  for (int k = 0; k < scan_items; ++k) {
    tile[threadIdx.x * scan_items + k] = prefix + local[k];
  }
  __syncthreads();
  for (int k = threadIdx.x; k < scan_tile; k += scan_block) {
    if (start + k < n) {
      out[start + k] = tile[k];
    }
  }
  if (block_sums != nullptr && threadIdx.x == scan_block - 1) {
    block_sums[blockIdx.x] = prefix + sum;
  }
}

// Adds the scanned sum of the preceding tiles to every element.
__global__ void AddOffsetsKernel(int* __restrict__ out, int n,
                                 const int* __restrict__ offsets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] += offsets[i / scan_tile];
  }
}

// Element i with mask 1 goes to position scan[i]; the last thread also
// writes the length of the list.
__global__ void ScatterKernel(const int* __restrict__ mask,
                              const int* __restrict__ scan, int n,
                              int* __restrict__ indices,
                              int* __restrict__ count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  if (mask[i] != 0) {
    indices[scan[i]] = i;
  }
  if (i == n - 1) {
    *count = scan[i] + mask[i];
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

int ScanTempCount(int n) {
  const int tiles = TileCount(n);
  return tiles > 1 ? tiles + ScanTempCount(tiles) : 0;
}

void ExclusiveScan(const int* d_in, int n, int* d_out, int* d_temp,
                   cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int tiles = TileCount(n);
  if (tiles == 1) {
    ScanTileKernel<<<1, scan_block, 0, stream>>>(d_in, n, d_out, nullptr);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  int* d_sums = d_temp;
  ScanTileKernel<<<tiles, scan_block, 0, stream>>>(d_in, n, d_out, d_sums);
  CUDA_CHECK(cudaGetLastError());
  ExclusiveScan(d_sums, tiles, d_sums, d_temp + tiles, stream);
  AddOffsetsKernel<<<(n + map_block - 1) / map_block, map_block, 0, stream>>>(
      d_out, n, d_sums);
  CUDA_CHECK(cudaGetLastError());
}

void CompactIndices(const int* d_mask, int n, int* d_scan, int* d_temp,
                    int* d_indices, int* d_count, cudaStream_t stream) {
  if (n <= 0) {
    CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int), stream));
    return;
  }
  ExclusiveScan(d_mask, n, d_scan, d_temp, stream);
  ScatterKernel<<<(n + map_block - 1) / map_block, map_block, 0, stream>>>(
      d_mask, d_scan, n, d_indices, d_count);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab5
