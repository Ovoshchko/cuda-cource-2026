/**
 * @file scan.h
 * @brief Exclusive scan of int arrays of any length and stream compaction of
 * the indices where a 0/1 mask is set. Everything runs on the GPU: block
 * scans, a recursive scan of the block sums and the offset propagation.
 */

#ifndef LAB5_KERNELS_SCAN_H
#define LAB5_KERNELS_SCAN_H

#include <cuda_runtime.h>

namespace lab5 {

constexpr int scan_block = 256;
constexpr int scan_items = 4;
/** Elements scanned by one block. */
constexpr int scan_tile = scan_block * scan_items;

/** Ints of scratch memory ExclusiveScan and CompactIndices need for n. */
int ScanTempCount(int n);

/**
 * d_out[i] = d_in[0] + ... + d_in[i - 1], d_out[0] = 0. d_out may equal
 * d_in. d_temp holds ScanTempCount(n) ints.
 */
void ExclusiveScan(const int* d_in, int n, int* d_out, int* d_temp,
                   cudaStream_t stream);

/**
 * Writes the indices i with d_mask[i] == 1 to d_indices in increasing order
 * and their number to *d_count (0 for n == 0). d_scan holds n ints, d_temp
 * ScanTempCount(n) ints, d_indices up to n ints.
 */
void CompactIndices(const int* d_mask, int n, int* d_scan, int* d_temp,
                    int* d_indices, int* d_count, cudaStream_t stream);

}  // namespace lab5

#endif  // LAB5_KERNELS_SCAN_H
