// pipeline.h
// Orchestrates the 4-stage GPU pipeline (Load -> Gaussian -> Edge -> Threshold
// /Visualize) across a stream of BMP images using a fixed pool of CUDA
// streams so that stage N of image i overlaps stage N-1 of image i+1 on the
// GPU, and host-side disk I/O for image i+1 overlaps GPU compute for image i.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "bmp_image.h"
#include "connected_components.h"

struct StageTimingsMs {
    float load = 0.f;       // host decode + H2D copy
    float gaussian = 0.f;
    float edgeDetect = 0.f;
    float thresholdViz = 0.f; // includes D2H copy back
    float total = 0.f;
};

struct ImageResult {
    std::string inputPath;
    std::string outputPath;
    int width = 0;
    int height = 0;
    int objectCount = 0;
    std::vector<Centroid> centroids;
    StageTimingsMs timings;
};

class Pipeline {
public:
    // numSlots = number of images allowed in flight concurrently, i.e. the
    // pipeline "depth" (also the number of CUDA streams / buffer sets).
    Pipeline(int numSlots, float edgeThreshold);
    ~Pipeline();

    Pipeline(const Pipeline &) = delete;
    Pipeline &operator=(const Pipeline &) = delete;

    // Processes every BMP in inputDir, writes overlay BMPs to outputDir, and
    // returns per-image results (timings + detected object centroids).
    std::vector<ImageResult> run(const std::string &inputDir,
                                  const std::string &outputDir);

private:
    struct Slot {
        cudaStream_t stream;
        cudaEvent_t evLoadDone, evGaussianDone, evEdgeDone, evVizDone;
        cudaEvent_t evStart;

        // Pinned host buffers (page-locked -> enables true async memcpy).
        uint8_t *h_rgbIn = nullptr;
        uint8_t *h_overlayOut = nullptr;
        uint8_t *h_maskOut = nullptr;

        // Device buffers, sized for the current slot's max resolution.
        uint8_t *d_rgbIn = nullptr;
        float *d_grayBlur = nullptr;
        float *d_edgeMag = nullptr;
        uint8_t *d_overlayOut = nullptr;
        uint8_t *d_maskOut = nullptr;

        size_t capacityPixels = 0; // allocated capacity, may exceed current image
        bool busy = false;
        int imageIndex = -1; // index into the job list currently occupying this slot

        // Metadata for the job currently occupying this slot.
        std::string currentInputPath;
        int currentWidth = 0;
        int currentHeight = 0;
        double loadDecodeMs = 0.0; // CPU-side BMP decode time (chrono-measured)
    };

    void ensureSlotCapacity(Slot &slot, int width, int height);
    void freeSlot(Slot &slot);
    ImageResult finalizeSlot(Slot &slot, const std::string &inputPath,
                              const std::string &outputDir);

    int numSlots_;
    float edgeThreshold_;
    std::vector<Slot> slots_;
};
