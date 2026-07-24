// bmp_image.h
// Minimal, dependency-free BMP (BITMAPFILEHEADER + BITMAPINFOHEADER) reader/writer.
// Supports uncompressed 24-bpp and 8-bpp (grayscale palette) BMP, top-down or
// bottom-up row order. This intentionally avoids OpenCV / stb so the pipeline
// has zero third-party dependencies beyond the CUDA toolkit.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Always stored in memory as top-down, 3 bytes/pixel, RGB order (not BGR),
// row-major, no padding. Conversion to/from the on-disk BGR/bottom-up/padded
// layout happens inside load()/save().
struct BmpImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // size = width*height*3, RGB, top-down, tightly packed

    bool empty() const { return width <= 0 || height <= 0 || rgb.empty(); }
    size_t pixelCount() const { return static_cast<size_t>(width) * height; }
};

namespace bmp {

// Loads a BMP file from disk. Returns false (and logs to stderr) on failure
// or on unsupported format (compressed, >24bpp exotic masks, etc).
bool load(const std::string &path, BmpImage &out);

// Writes an RGB top-down image to disk as an uncompressed 24-bpp BMP.
bool save(const std::string &path, const BmpImage &img);

// Lists all *.bmp files (case-insensitive) in a directory, sorted by name.
std::vector<std::string> listBmpFiles(const std::string &dirPath);

} // namespace bmp
