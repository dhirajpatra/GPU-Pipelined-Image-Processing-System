// cuda_kernels.cuh
// Device kernel launch wrappers for the three GPU compute stages:
//   Stage 2: RGB -> grayscale + Gaussian blur (fused, one kernel)
//   Stage 3: Laplacian edge magnitude
//   Stage 4: Threshold + colored edge overlay onto the original RGB image
//
// All kernels operate on a single CUDA stream so they can be issued for many
// images concurrently (one stream per in-flight image slot) and overlap with
// each other on the GPU's hardware queues / concurrent kernel execution.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace kernels {

// Uploads the fixed 3x3 Gaussian (sigma=1) and Laplacian kernels into
// __constant__ memory. Call once at startup, before any stream launches.
void uploadConvolutionKernels();

// device buffers are all pre-allocated by the caller (see Pipeline) so this
// file has no allocation logic of its own -- keeps stage code kernel-only.

// in_rgb:  width*height*3 uint8, RGB, device memory
// out_gray_blur: width*height float, device memory (Gaussian-filtered luminance)
void launchGaussianStage(const uint8_t *in_rgb, float *out_gray_blur,
                          int width, int height, cudaStream_t stream);

// in_gray_blur: width*height float
// out_edge_mag: width*height float (Laplacian response magnitude)
void launchEdgeDetectStage(const float *in_gray_blur, float *out_edge_mag,
                            int width, int height, cudaStream_t stream);

// in_edge_mag: width*height float
// in_original_rgb: width*height*3 uint8 (for overlay background)
// out_overlay_rgb: width*height*3 uint8 (original image + colored edges)
// out_binary_mask: width*height uint8 (0/255, for CPU-side connected components)
void launchThresholdVisualizeStage(const float *in_edge_mag,
                                    const uint8_t *in_original_rgb,
                                    uint8_t *out_overlay_rgb,
                                    uint8_t *out_binary_mask, int width,
                                    int height, float threshold,
                                    cudaStream_t stream);

} // namespace kernels
