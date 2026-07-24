// connected_components.cpp
#include "connected_components.h"

#include <numeric>

namespace {

// Simple union-find with path compression + union by rank, used for the
// classic two-pass connected-component labeling algorithm.
struct UnionFind {
    std::vector<int> parent;
    std::vector<int> rank_;

    explicit UnionFind(int n) : parent(n), rank_(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent[b] = a;
        if (rank_[a] == rank_[b]) rank_[a]++;
    }
};

} // namespace

std::vector<Centroid> findCentroids(const std::vector<uint8_t> &mask,
                                     int width, int height, int minPixels) {
    std::vector<int> labels(static_cast<size_t>(width) * height, 0);
    UnionFind uf(width * height + 1);
    int nextLabel = 1;

    auto idx = [width](int x, int y) { return y * width + x; };

    // Pass 1: provisional labeling, 8-connectivity, checking the four
    // already-visited neighbors (N, NW, NE, W) in raster order.
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (mask[idx(x, y)] == 0) continue;

            std::vector<int> neighborLabels;
            auto tryNeighbor = [&](int nx, int ny) {
                if (nx < 0 || nx >= width || ny < 0) return;
                int nl = labels[idx(nx, ny)];
                if (nl != 0) neighborLabels.push_back(nl);
            };
            tryNeighbor(x - 1, y);
            tryNeighbor(x, y - 1);
            tryNeighbor(x - 1, y - 1);
            tryNeighbor(x + 1, y - 1);

            if (neighborLabels.empty()) {
                labels[idx(x, y)] = nextLabel++;
            } else {
                int minLabel = neighborLabels[0];
                for (int l : neighborLabels) minLabel = std::min(minLabel, l);
                labels[idx(x, y)] = minLabel;
                for (int l : neighborLabels) uf.unite(minLabel, l);
            }
        }
    }

    // Pass 2: resolve each label to its root, accumulate centroid sums.
    std::vector<double> sumX(nextLabel, 0.0), sumY(nextLabel, 0.0);
    std::vector<int> count(nextLabel, 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int l = labels[idx(x, y)];
            if (l == 0) continue;
            int root = uf.find(l);
            sumX[root] += x;
            sumY[root] += y;
            count[root] += 1;
        }
    }

    std::vector<Centroid> result;
    for (int l = 1; l < nextLabel; ++l) {
        if (count[l] >= minPixels && uf.find(l) == l) {
            result.push_back({sumX[l] / count[l], sumY[l] / count[l], count[l]});
        }
    }
    return result;
}
