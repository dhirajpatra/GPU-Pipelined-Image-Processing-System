// Quick sanity test for the CPU-only pieces (BMP I/O, connected components)
// that can be verified without a CUDA toolkit/GPU present. Not part of the
// main CMake target -- compile directly with g++ as shown below.
//
//   g++ -std=c++17 -I../include test_cpu_stages.cpp ../src/bmp_image.cpp \
//       ../src/connected_components.cpp -o test_cpu_stages && ./test_cpu_stages
#include <cassert>
#include <iostream>

#include "bmp_image.h"
#include "connected_components.h"

static void testBmpRoundTrip() {
    BmpImage img;
    img.width = 5;
    img.height = 3;
    img.rgb.resize(5 * 3 * 3);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 5; ++x) {
            uint8_t v = static_cast<uint8_t>((x + y * 5) * 7 % 256);
            img.rgb[(y * 5 + x) * 3 + 0] = v;
            img.rgb[(y * 5 + x) * 3 + 1] = static_cast<uint8_t>(v / 2);
            img.rgb[(y * 5 + x) * 3 + 2] = static_cast<uint8_t>(v / 3);
        }

    assert(bmp::save("/tmp/test_roundtrip.bmp", img));

    BmpImage loaded;
    assert(bmp::load("/tmp/test_roundtrip.bmp", loaded));
    assert(loaded.width == img.width);
    assert(loaded.height == img.height);
    assert(loaded.rgb == img.rgb);
    std::cout << "[PASS] BMP save/load round trip preserves pixels exactly\n";
}

static void testConnectedComponents() {
    // 6x4 mask with two clearly separated square blobs.
    int w = 6, h = 4;
    std::vector<uint8_t> mask(w * h, 0);
    auto set = [&](int x, int y) { mask[y * w + x] = 255; };
    // Blob A: (0,0)-(1,1) -> 4 px, centroid (0.5, 0.5)
    set(0, 0); set(1, 0); set(0, 1); set(1, 1);
    // Blob B: (4,2)-(5,3) -> 4 px, centroid (4.5, 2.5)
    set(4, 2); set(5, 2); set(4, 3); set(5, 3);

    auto centroids = findCentroids(mask, w, h, /*minPixels=*/1);
    assert(centroids.size() == 2);
    std::cout << "[PASS] Connected components found " << centroids.size()
              << " objects\n";
    for (auto &c : centroids)
        std::cout << "       centroid=(" << c.x << "," << c.y
                  << ") pixels=" << c.pixelCount << "\n";

    // Sanity-check the expected centroid values regardless of label order.
    bool foundA = false, foundB = false;
    for (auto &c : centroids) {
        if (c.x == 0.5 && c.y == 0.5 && c.pixelCount == 4) foundA = true;
        if (c.x == 4.5 && c.y == 2.5 && c.pixelCount == 4) foundB = true;
    }
    assert(foundA && foundB);
    std::cout << "[PASS] Centroid coordinates match expected blob centers\n";
}

static void testNoiseFiltering() {
    int w = 4, h = 4;
    std::vector<uint8_t> mask(w * h, 0);
    mask[0] = 255; // single isolated pixel -> should be filtered by minPixels
    auto centroids = findCentroids(mask, w, h, /*minPixels=*/4);
    assert(centroids.empty());
    std::cout << "[PASS] Sub-threshold noise blob correctly discarded\n";
}

int main() {
    testBmpRoundTrip();
    testConnectedComponents();
    testNoiseFiltering();
    std::cout << "\nAll CPU-stage tests passed.\n";
    return 0;
}
