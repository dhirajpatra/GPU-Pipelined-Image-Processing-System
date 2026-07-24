// connected_components.h
// CPU-side two-pass connected-component labeling (8-connectivity, union-find)
// over the binary edge mask produced by Stage 4. Runs on the host after the
// mask is copied back from the GPU -- see README "Design Decisions" for why
// this stage is deliberately kept on the CPU rather than fully parallelized.
#pragma once

#include <cstdint>
#include <vector>

struct Centroid {
    double x;
    double y;
    int pixelCount;
};

// Returns one Centroid per connected component of foreground (255) pixels in
// `mask` (width x height, single channel, 0/255). Components smaller than
// minPixels are discarded as noise.
std::vector<Centroid> findCentroids(const std::vector<uint8_t> &mask,
                                     int width, int height,
                                     int minPixels = 4);
