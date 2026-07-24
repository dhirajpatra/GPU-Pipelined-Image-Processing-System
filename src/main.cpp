// main.cpp
// CLI entry point for the GPU pipelined image processing system.
//
// Usage:
//   image_pipeline --input <dir> --output <dir> [--slots N] [--threshold T]
//
//   --input      Directory containing input *.bmp files (default: data/input)
//   --output     Directory to write overlay BMPs + reports (default: data/output)
//   --slots      Pipeline depth / number of concurrent in-flight images
//                and CUDA streams (default: 4)
//   --threshold  Edge-magnitude threshold for binarization (default: 40.0)
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <sys/stat.h>

#include <cuda_runtime.h>

#include "pipeline.h"

namespace {

void ensureDirExists(const std::string &path) {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) {
        std::string cmd = "mkdir -p \"" + path + "\"";
        std::system(cmd.c_str());
    }
}

void printDeviceInfo() {
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        std::cerr << "Warning: could not query CUDA device properties.\n";
        return;
    }
    std::cout << "GPU: " << prop.name << " | SMs: " << prop.multiProcessorCount
              << " | Compute capability: " << prop.major << "." << prop.minor
              << " | Global mem: " << (prop.totalGlobalMem >> 20) << " MB\n\n";
}

void printAndSaveReport(const std::vector<ImageResult> &results,
                         const std::string &outputDir, int numSlots) {
    std::cout << std::left << std::setw(22) << "Image" << std::setw(10)
              << "W x H" << std::setw(10) << "Objects" << std::setw(10)
              << "Load(ms)" << std::setw(12) << "Gauss(ms)" << std::setw(12)
              << "Edge(ms)" << std::setw(14) << "ThreshViz(ms)"
              << std::setw(10) << "Total(ms)" << "\n";
    std::cout << std::string(112, '-') << "\n";

    std::ofstream csv(outputDir + "/performance_report.csv");
    csv << "image,width,height,object_count,load_ms,gaussian_ms,edge_ms,"
           "threshold_viz_ms,total_ms\n";

    std::ofstream centroidsFile(outputDir + "/centroids.csv");
    centroidsFile << "image,object_id,centroid_x,centroid_y,pixel_count\n";

    double sumLoad = 0, sumGauss = 0, sumEdge = 0, sumViz = 0, sumTotal = 0;

    for (const auto &r : results) {
        size_t slashPos = r.inputPath.find_last_of("/\\");
        std::string name = slashPos == std::string::npos ? r.inputPath : r.inputPath.substr(slashPos + 1);

        std::cout << std::left << std::setw(22) << name
                  << std::setw(10) << (std::to_string(r.width) + "x" + std::to_string(r.height))
                  << std::setw(10) << r.objectCount
                  << std::setw(10) << std::fixed << std::setprecision(3) << r.timings.load
                  << std::setw(12) << r.timings.gaussian
                  << std::setw(12) << r.timings.edgeDetect
                  << std::setw(14) << r.timings.thresholdViz
                  << std::setw(10) << r.timings.total << "\n";

        csv << name << "," << r.width << "," << r.height << "," << r.objectCount
            << "," << r.timings.load << "," << r.timings.gaussian << ","
            << r.timings.edgeDetect << "," << r.timings.thresholdViz << ","
            << r.timings.total << "\n";

        for (size_t i = 0; i < r.centroids.size(); ++i) {
            const auto &c = r.centroids[i];
            centroidsFile << name << "," << i << "," << c.x << "," << c.y << ","
                           << c.pixelCount << "\n";
        }

        sumLoad += r.timings.load;
        sumGauss += r.timings.gaussian;
        sumEdge += r.timings.edgeDetect;
        sumViz += r.timings.thresholdViz;
        sumTotal += r.timings.total;
    }

    size_t n = results.size();
    if (n > 0) {
        std::cout << std::string(112, '-') << "\n";
        std::cout << "Averages over " << n << " image(s) [pipeline depth = "
                  << numSlots << " concurrent streams]:\n"
                  << "  Load:          " << std::fixed << std::setprecision(3) << sumLoad / n << " ms\n"
                  << "  Gaussian:      " << sumGauss / n << " ms\n"
                  << "  Edge Detect:   " << sumEdge / n << " ms\n"
                  << "  Threshold/Viz: " << sumViz / n << " ms\n"
                  << "  Total/image:   " << sumTotal / n << " ms\n"
                  << "  Throughput:    " << (1000.0 * n / sumTotal) * numSlots
                  << " img/s (approx, pipelined)\n";
    }
}

} // namespace

int main(int argc, char **argv) {
    std::string inputDir = "data/input";
    std::string outputDir = "data/output";
    int numSlots = 4;
    float threshold = 40.0f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextVal = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--input") inputDir = nextVal("--input");
        else if (arg == "--output") outputDir = nextVal("--output");
        else if (arg == "--slots") numSlots = std::stoi(nextVal("--slots"));
        else if (arg == "--threshold") threshold = std::stof(nextVal("--threshold"));
        else if (arg == "--help") {
            std::cout << "Usage: image_pipeline --input <dir> --output <dir> "
                         "[--slots N] [--threshold T]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    ensureDirExists(outputDir);
    printDeviceInfo();

    std::cout << "Input dir:  " << inputDir << "\n"
              << "Output dir: " << outputDir << "\n"
              << "Pipeline depth (concurrent streams): " << numSlots << "\n"
              << "Edge threshold: " << threshold << "\n\n";

    Pipeline pipeline(numSlots, threshold);
    std::vector<ImageResult> results = pipeline.run(inputDir, outputDir);

    if (results.empty()) {
        std::cerr << "No BMP images processed. Check --input directory.\n";
        return 1;
    }

    printAndSaveReport(results, outputDir, numSlots);
    std::cout << "\nWrote " << results.size() << " overlay image(s) to "
              << outputDir << "\n"
              << "Wrote performance_report.csv and centroids.csv to "
              << outputDir << "\n";
    return 0;
}
