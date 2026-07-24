// pipeline.cu
#include "pipeline.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>

#include "cuda_kernels.cuh"

namespace {
#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "[cuda] %s failed at %s:%d: %s\n", #call,        \
                    __FILE__, __LINE__, cudaGetErrorString(err));            \
        }                                                                    \
    } while (0)

float elapsedMs(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}
} // namespace

Pipeline::Pipeline(int numSlots, float edgeThreshold)
    : numSlots_(numSlots), edgeThreshold_(edgeThreshold), slots_(numSlots) {
    kernels::uploadConvolutionKernels();
    for (auto &slot : slots_) {
        CUDA_CHECK(cudaStreamCreate(&slot.stream));
        CUDA_CHECK(cudaEventCreate(&slot.evStart));
        CUDA_CHECK(cudaEventCreate(&slot.evLoadDone));
        CUDA_CHECK(cudaEventCreate(&slot.evGaussianDone));
        CUDA_CHECK(cudaEventCreate(&slot.evEdgeDone));
        CUDA_CHECK(cudaEventCreate(&slot.evVizDone));
    }
}

Pipeline::~Pipeline() {
    for (auto &slot : slots_) {
        freeSlot(slot);
        cudaEventDestroy(slot.evStart);
        cudaEventDestroy(slot.evLoadDone);
        cudaEventDestroy(slot.evGaussianDone);
        cudaEventDestroy(slot.evEdgeDone);
        cudaEventDestroy(slot.evVizDone);
        cudaStreamDestroy(slot.stream);
    }
}

void Pipeline::freeSlot(Slot &slot) {
    if (slot.h_rgbIn) cudaFreeHost(slot.h_rgbIn);
    if (slot.h_overlayOut) cudaFreeHost(slot.h_overlayOut);
    if (slot.h_maskOut) cudaFreeHost(slot.h_maskOut);
    if (slot.d_rgbIn) cudaFree(slot.d_rgbIn);
    if (slot.d_grayBlur) cudaFree(slot.d_grayBlur);
    if (slot.d_edgeMag) cudaFree(slot.d_edgeMag);
    if (slot.d_overlayOut) cudaFree(slot.d_overlayOut);
    if (slot.d_maskOut) cudaFree(slot.d_maskOut);
    slot.h_rgbIn = slot.h_overlayOut = slot.h_maskOut = nullptr;
    slot.d_rgbIn = slot.d_overlayOut = slot.d_maskOut = nullptr;
    slot.d_grayBlur = slot.d_edgeMag = nullptr;
    slot.capacityPixels = 0;
}

void Pipeline::ensureSlotCapacity(Slot &slot, int width, int height) {
    size_t pixels = static_cast<size_t>(width) * height;
    if (pixels <= slot.capacityPixels && slot.h_rgbIn != nullptr) return;

    freeSlot(slot);
    slot.capacityPixels = pixels;

    CUDA_CHECK(cudaHostAlloc(&slot.h_rgbIn, pixels * 3, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&slot.h_overlayOut, pixels * 3, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&slot.h_maskOut, pixels, cudaHostAllocDefault));

    CUDA_CHECK(cudaMalloc(&slot.d_rgbIn, pixels * 3));
    CUDA_CHECK(cudaMalloc(&slot.d_grayBlur, pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.d_edgeMag, pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.d_overlayOut, pixels * 3));
    CUDA_CHECK(cudaMalloc(&slot.d_maskOut, pixels));
}

ImageResult Pipeline::finalizeSlot(Slot &slot, const std::string &inputPath,
                                    const std::string &outputDir) {
    // Block only on this slot's completion event -- other slots/streams keep
    // executing on the GPU concurrently; this does not stop the pipeline.
    CUDA_CHECK(cudaEventSynchronize(slot.evVizDone));

    ImageResult result;
    result.inputPath = inputPath;
    result.width = slot.currentWidth;
    result.height = slot.currentHeight;

    result.timings.load =
        static_cast<float>(slot.loadDecodeMs) + elapsedMs(slot.evStart, slot.evLoadDone);
    result.timings.gaussian = elapsedMs(slot.evLoadDone, slot.evGaussianDone);
    result.timings.edgeDetect = elapsedMs(slot.evGaussianDone, slot.evEdgeDone);
    result.timings.thresholdViz = elapsedMs(slot.evEdgeDone, slot.evVizDone);
    result.timings.total = result.timings.load + result.timings.gaussian +
                            result.timings.edgeDetect + result.timings.thresholdViz;

    // Build output BMP from the pinned overlay buffer (already copied back).
    BmpImage outImg;
    outImg.width = slot.currentWidth;
    outImg.height = slot.currentHeight;
    size_t pixels = static_cast<size_t>(slot.currentWidth) * slot.currentHeight;
    outImg.rgb.assign(slot.h_overlayOut, slot.h_overlayOut + pixels * 3);

    // Derive output filename from input filename.
    size_t slashPos = inputPath.find_last_of("/\\");
    std::string filename = slashPos == std::string::npos ? inputPath : inputPath.substr(slashPos + 1);
    result.outputPath = outputDir + "/" + filename;
    bmp::save(result.outputPath, outImg);

    // CPU-side connected components on the binary edge mask.
    std::vector<uint8_t> mask(slot.h_maskOut, slot.h_maskOut + pixels);
    result.centroids = findCentroids(mask, slot.currentWidth, slot.currentHeight);
    result.objectCount = static_cast<int>(result.centroids.size());

    slot.busy = false;
    return result;
}

std::vector<ImageResult> Pipeline::run(const std::string &inputDir,
                                        const std::string &outputDir) {
    std::vector<std::string> files = bmp::listBmpFiles(inputDir);
    std::vector<ImageResult> resultsByIndex(files.size());
    std::vector<bool> filled(files.size(), false);

    for (size_t i = 0; i < files.size(); ++i) {
        int slotId = static_cast<int>(i % numSlots_);
        Slot &slot = slots_[slotId];

        // If this slot is still occupied by an earlier image, that image's
        // GPU work was issued numSlots_ iterations ago and has almost
        // certainly overlapped with everything since -- finalize it now.
        if (slot.busy) {
            resultsByIndex[slot.imageIndex] = finalizeSlot(slot, resultsByIndex[slot.imageIndex].inputPath, outputDir);
            filled[slot.imageIndex] = true;
        }

        // --- Stage 1: Image Loading (CPU decode, timed with chrono) ---
        auto t0 = std::chrono::high_resolution_clock::now();
        BmpImage img;
        if (!bmp::load(files[i], img)) {
            std::cerr << "Skipping unreadable file: " << files[i] << "\n";
            continue;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double decodeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        ensureSlotCapacity(slot, img.width, img.height);
        slot.currentInputPath = files[i];
        slot.currentWidth = img.width;
        slot.currentHeight = img.height;
        slot.loadDecodeMs = decodeMs;
        std::memcpy(slot.h_rgbIn, img.rgb.data(), img.rgb.size());

        size_t pixels = static_cast<size_t>(img.width) * img.height;

        CUDA_CHECK(cudaEventRecord(slot.evStart, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.d_rgbIn, slot.h_rgbIn, pixels * 3,
                                    cudaMemcpyHostToDevice, slot.stream));
        CUDA_CHECK(cudaEventRecord(slot.evLoadDone, slot.stream));

        // --- Stage 2: Gaussian Filtering ---
        kernels::launchGaussianStage(slot.d_rgbIn, slot.d_grayBlur, img.width,
                                      img.height, slot.stream);
        CUDA_CHECK(cudaEventRecord(slot.evGaussianDone, slot.stream));

        // --- Stage 3: Edge Detection (Laplacian) ---
        kernels::launchEdgeDetectStage(slot.d_grayBlur, slot.d_edgeMag,
                                        img.width, img.height, slot.stream);
        CUDA_CHECK(cudaEventRecord(slot.evEdgeDone, slot.stream));

        // --- Stage 4: Threshold + Visualization ---
        kernels::launchThresholdVisualizeStage(
            slot.d_edgeMag, slot.d_rgbIn, slot.d_overlayOut, slot.d_maskOut,
            img.width, img.height, edgeThreshold_, slot.stream);
        CUDA_CHECK(cudaMemcpyAsync(slot.h_overlayOut, slot.d_overlayOut,
                                    pixels * 3, cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.h_maskOut, slot.d_maskOut, pixels,
                                    cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaEventRecord(slot.evVizDone, slot.stream));

        slot.busy = true;
        slot.imageIndex = static_cast<int>(i);
        resultsByIndex[i].inputPath = files[i]; // placeholder until finalized
    }

    // Drain remaining in-flight slots, oldest submission first.
    std::vector<int> remaining;
    for (int s = 0; s < numSlots_; ++s)
        if (slots_[s].busy) remaining.push_back(s);
    std::sort(remaining.begin(), remaining.end(), [&](int a, int b) {
        return slots_[a].imageIndex < slots_[b].imageIndex;
    });
    for (int s : remaining) {
        Slot &slot = slots_[s];
        resultsByIndex[slot.imageIndex] =
            finalizeSlot(slot, resultsByIndex[slot.imageIndex].inputPath, outputDir);
        filled[slot.imageIndex] = true;
    }

    std::vector<ImageResult> results;
    results.reserve(files.size());
    for (size_t i = 0; i < files.size(); ++i)
        if (filled[i]) results.push_back(resultsByIndex[i]);
    return results;
}
