// cuda_kernels.cu
#include "cuda_kernels.cuh"

#include <cstdio>

namespace {

constexpr int TILE = 16;      // block dimension (16x16 threads per block)
constexpr int RADIUS = 1;     // 3x3 kernels -> radius 1
constexpr int SHARED_DIM = TILE + 2 * RADIUS;

// 3x3 Gaussian, sigma = 1 (matches the worked example in the assignment spec)
__constant__ float d_gaussianKernel[9];
// 3x3 Laplacian (4-neighbor form: center=4, N/S/E/W=-1, diagonals=0)
__constant__ float d_laplacianKernel[9];

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "[cuda] %s failed at %s:%d: %s\n", #call,        \
                    __FILE__, __LINE__, cudaGetErrorString(err));            \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// Stage 2: fused RGB->grayscale + 3x3 Gaussian blur, shared-memory tiled.
// Each block loads a (TILE+2)x(TILE+2) halo of grayscale values, then every
// thread convolves its own output pixel from shared memory -> avoids
// redundant global memory reads at tile borders.
// ---------------------------------------------------------------------------
__global__ void gaussianFilterKernel(const uint8_t *__restrict__ inRgb,
                                      float *__restrict__ outBlur, int width,
                                      int height) {
    __shared__ float tile[SHARED_DIM][SHARED_DIM];

    int outX = blockIdx.x * TILE + threadIdx.x;
    int outY = blockIdx.y * TILE + threadIdx.y;

    // Each thread may load up to 4 shared-memory cells (self + halo) so the
    // (TILE+2)^2 shared tile is fully populated by a TILE^2 thread block.
    for (int dy = threadIdx.y; dy < SHARED_DIM; dy += TILE) {
        for (int dx = threadIdx.x; dx < SHARED_DIM; dx += TILE) {
            int srcX = clampi(blockIdx.x * TILE + dx - RADIUS, 0, width - 1);
            int srcY = clampi(blockIdx.y * TILE + dy - RADIUS, 0, height - 1);
            const uint8_t *p = &inRgb[(static_cast<size_t>(srcY) * width + srcX) * 3];
            // Standard luminance weighting.
            float gray = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
            tile[dy][dx] = gray;
        }
    }
    __syncthreads();

    if (outX >= width || outY >= height) return;

    float sum = 0.0f;
    int tx = threadIdx.x + RADIUS;
    int ty = threadIdx.y + RADIUS;
#pragma unroll
    for (int ky = -1; ky <= 1; ++ky) {
#pragma unroll
        for (int kx = -1; kx <= 1; ++kx) {
            float w = d_gaussianKernel[(ky + 1) * 3 + (kx + 1)];
            sum += w * tile[ty + ky][tx + kx];
        }
    }
    outBlur[static_cast<size_t>(outY) * width + outX] = sum;
}

// ---------------------------------------------------------------------------
// Stage 3: 3x3 Laplacian edge magnitude, same tiling strategy as Stage 2.
// ---------------------------------------------------------------------------
__global__ void laplacianEdgeKernel(const float *__restrict__ inBlur,
                                     float *__restrict__ outEdge, int width,
                                     int height) {
    __shared__ float tile[SHARED_DIM][SHARED_DIM];

    int outX = blockIdx.x * TILE + threadIdx.x;
    int outY = blockIdx.y * TILE + threadIdx.y;

    for (int dy = threadIdx.y; dy < SHARED_DIM; dy += TILE) {
        for (int dx = threadIdx.x; dx < SHARED_DIM; dx += TILE) {
            int srcX = clampi(blockIdx.x * TILE + dx - RADIUS, 0, width - 1);
            int srcY = clampi(blockIdx.y * TILE + dy - RADIUS, 0, height - 1);
            tile[dy][dx] = inBlur[static_cast<size_t>(srcY) * width + srcX];
        }
    }
    __syncthreads();

    if (outX >= width || outY >= height) return;

    float sum = 0.0f;
    int tx = threadIdx.x + RADIUS;
    int ty = threadIdx.y + RADIUS;
#pragma unroll
    for (int ky = -1; ky <= 1; ++ky) {
#pragma unroll
        for (int kx = -1; kx <= 1; ++kx) {
            float w = d_laplacianKernel[(ky + 1) * 3 + (kx + 1)];
            sum += w * tile[ty + ky][tx + kx];
        }
    }
    outEdge[static_cast<size_t>(outY) * width + outX] = fabsf(sum);
}

// ---------------------------------------------------------------------------
// Stage 4: threshold the edge map to binary, colorize edges (bright green),
// overlay onto the original RGB image, and also emit the raw binary mask
// (used by the CPU-side connected-component / centroid pass).
// ---------------------------------------------------------------------------
__global__ void thresholdVisualizeKernel(const float *__restrict__ inEdge,
                                          const uint8_t *__restrict__ inRgb,
                                          uint8_t *__restrict__ outOverlay,
                                          uint8_t *__restrict__ outMask,
                                          int width, int height,
                                          float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    size_t idx = static_cast<size_t>(y) * width + x;
    bool isEdge = inEdge[idx] > threshold;
    outMask[idx] = isEdge ? 255 : 0;

    size_t rgbIdx = idx * 3;
    if (isEdge) {
        outOverlay[rgbIdx + 0] = 0;
        outOverlay[rgbIdx + 1] = 255;
        outOverlay[rgbIdx + 2] = 0;
    } else {
        outOverlay[rgbIdx + 0] = inRgb[rgbIdx + 0];
        outOverlay[rgbIdx + 1] = inRgb[rgbIdx + 1];
        outOverlay[rgbIdx + 2] = inRgb[rgbIdx + 2];
    }
}

} // namespace

namespace kernels {

void uploadConvolutionKernels() {
    // 3x3 Gaussian, sigma = 1, normalized (matches assignment example exactly).
    const float gaussian[9] = {0.0625f, 0.125f, 0.0625f, 0.125f, 0.25f,
                                0.125f,  0.0625f, 0.125f, 0.0625f};
    // Standard 3x3 discrete Laplacian.
    const float laplacian[9] = {0.f, -1.f, 0.f, -1.f, 4.f, -1.f, 0.f, -1.f, 0.f};
    CUDA_CHECK(cudaMemcpyToSymbol(d_gaussianKernel, gaussian, sizeof(gaussian)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_laplacianKernel, laplacian, sizeof(laplacian)));
}

void launchGaussianStage(const uint8_t *in_rgb, float *out_gray_blur,
                          int width, int height, cudaStream_t stream) {
    dim3 block(TILE, TILE);
    dim3 grid((width + TILE - 1) / TILE, (height + TILE - 1) / TILE);
    gaussianFilterKernel<<<grid, block, 0, stream>>>(in_rgb, out_gray_blur,
                                                       width, height);
}

void launchEdgeDetectStage(const float *in_gray_blur, float *out_edge_mag,
                            int width, int height, cudaStream_t stream) {
    dim3 block(TILE, TILE);
    dim3 grid((width + TILE - 1) / TILE, (height + TILE - 1) / TILE);
    laplacianEdgeKernel<<<grid, block, 0, stream>>>(in_gray_blur, out_edge_mag,
                                                      width, height);
}

void launchThresholdVisualizeStage(const float *in_edge_mag,
                                    const uint8_t *in_original_rgb,
                                    uint8_t *out_overlay_rgb,
                                    uint8_t *out_binary_mask, int width,
                                    int height, float threshold,
                                    cudaStream_t stream) {
    dim3 block(TILE, TILE);
    dim3 grid((width + TILE - 1) / TILE, (height + TILE - 1) / TILE);
    thresholdVisualizeKernel<<<grid, block, 0, stream>>>(
        in_edge_mag, in_original_rgb, out_overlay_rgb, out_binary_mask, width,
        height, threshold);
}

} // namespace kernels
