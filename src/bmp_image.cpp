// bmp_image.cpp
#include "bmp_image.h"

#include <algorithm>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>

namespace {

#pragma pack(push, 1)
struct BmpFileHeader {
    uint16_t type;       // 'BM'
    uint32_t fileSize;
    uint16_t reserved1;
    uint16_t reserved2;
    uint32_t dataOffset;
};

struct BmpInfoHeader {
    uint32_t headerSize;
    int32_t width;
    int32_t height; // positive = bottom-up, negative = top-down
    uint16_t planes;
    uint16_t bitsPerPixel;
    uint32_t compression; // 0 = BI_RGB (uncompressed)
    uint32_t imageSize;
    int32_t xPixelsPerMeter;
    int32_t yPixelsPerMeter;
    uint32_t colorsUsed;
    uint32_t colorsImportant;
};
#pragma pack(pop)

int rowStride(int width, int bitsPerPixel) {
    int bytesPerPixel = bitsPerPixel / 8;
    return ((width * bytesPerPixel + 3) / 4) * 4; // rows padded to 4 bytes
}

bool hasBmpExtension(const std::string &name) {
    if (name.size() < 4) return false;
    std::string ext = name.substr(name.size() - 4);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".bmp";
}

} // namespace

namespace bmp {

bool load(const std::string &path, BmpImage &out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "[bmp] Failed to open: " << path << "\n";
        return false;
    }

    BmpFileHeader fh{};
    BmpInfoHeader ih{};
    file.read(reinterpret_cast<char *>(&fh), sizeof(fh));
    file.read(reinterpret_cast<char *>(&ih), sizeof(ih));
    if (!file || fh.type != 0x4D42) { // "BM"
        std::cerr << "[bmp] Not a valid BMP file: " << path << "\n";
        return false;
    }
    if (ih.compression != 0) {
        std::cerr << "[bmp] Compressed BMP not supported: " << path << "\n";
        return false;
    }
    if (ih.bitsPerPixel != 24 && ih.bitsPerPixel != 8) {
        std::cerr << "[bmp] Only 8-bpp / 24-bpp BMP supported (got "
                  << ih.bitsPerPixel << "bpp): " << path << "\n";
        return false;
    }

    const int width = ih.width;
    const bool topDown = ih.height < 0;
    const int height = topDown ? -ih.height : ih.height;
    if (width <= 0 || height <= 0) {
        std::cerr << "[bmp] Invalid dimensions in: " << path << "\n";
        return false;
    }

    // 8-bpp files carry a palette we must read to map indices -> gray value.
    std::vector<uint8_t> palette;
    if (ih.bitsPerPixel == 8) {
        uint32_t numColors = ih.colorsUsed ? ih.colorsUsed : 256;
        palette.resize(static_cast<size_t>(numColors) * 4);
        file.seekg(sizeof(fh) + ih.headerSize, std::ios::beg);
        file.read(reinterpret_cast<char *>(palette.data()), palette.size());
    }

    file.seekg(fh.dataOffset, std::ios::beg);
    const int stride = rowStride(width, ih.bitsPerPixel);
    std::vector<uint8_t> rowBuf(stride);

    out.width = width;
    out.height = height;
    out.rgb.assign(static_cast<size_t>(width) * height * 3, 0);

    for (int r = 0; r < height; ++r) {
        file.read(reinterpret_cast<char *>(rowBuf.data()), stride);
        if (!file) {
            std::cerr << "[bmp] Unexpected EOF reading pixel data: " << path << "\n";
            return false;
        }
        // On-disk rows are bottom-up unless height was negative.
        int destRow = topDown ? r : (height - 1 - r);
        uint8_t *dst = &out.rgb[static_cast<size_t>(destRow) * width * 3];

        if (ih.bitsPerPixel == 24) {
            for (int c = 0; c < width; ++c) {
                uint8_t b = rowBuf[c * 3 + 0];
                uint8_t g = rowBuf[c * 3 + 1];
                uint8_t rr = rowBuf[c * 3 + 2];
                dst[c * 3 + 0] = rr;
                dst[c * 3 + 1] = g;
                dst[c * 3 + 2] = b;
            }
        } else { // 8-bpp indexed
            for (int c = 0; c < width; ++c) {
                uint8_t idx = rowBuf[c];
                uint8_t bb = palette[idx * 4 + 0];
                uint8_t gg = palette[idx * 4 + 1];
                uint8_t rr = palette[idx * 4 + 2];
                dst[c * 3 + 0] = rr;
                dst[c * 3 + 1] = gg;
                dst[c * 3 + 2] = bb;
            }
        }
    }
    return true;
}

bool save(const std::string &path, const BmpImage &img) {
    if (img.empty()) {
        std::cerr << "[bmp] Refusing to save empty image: " << path << "\n";
        return false;
    }
    const int stride = rowStride(img.width, 24);
    const uint32_t dataSize = static_cast<uint32_t>(stride) * img.height;

    BmpFileHeader fh{};
    fh.type = 0x4D42;
    fh.dataOffset = sizeof(BmpFileHeader) + sizeof(BmpInfoHeader);
    fh.fileSize = fh.dataOffset + dataSize;

    BmpInfoHeader ih{};
    ih.headerSize = sizeof(BmpInfoHeader);
    ih.width = img.width;
    ih.height = img.height; // positive -> bottom-up on disk (standard BMP)
    ih.planes = 1;
    ih.bitsPerPixel = 24;
    ih.compression = 0;
    ih.imageSize = dataSize;

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "[bmp] Failed to open for write: " << path << "\n";
        return false;
    }
    file.write(reinterpret_cast<const char *>(&fh), sizeof(fh));
    file.write(reinterpret_cast<const char *>(&ih), sizeof(ih));

    std::vector<uint8_t> rowBuf(stride, 0);
    for (int r = img.height - 1; r >= 0; --r) { // write bottom-up
        const uint8_t *src = &img.rgb[static_cast<size_t>(r) * img.width * 3];
        for (int c = 0; c < img.width; ++c) {
            rowBuf[c * 3 + 0] = src[c * 3 + 2]; // B
            rowBuf[c * 3 + 1] = src[c * 3 + 1]; // G
            rowBuf[c * 3 + 2] = src[c * 3 + 0]; // R
        }
        file.write(reinterpret_cast<const char *>(rowBuf.data()), stride);
    }
    return true;
}

std::vector<std::string> listBmpFiles(const std::string &dirPath) {
    std::vector<std::string> result;
    DIR *dir = opendir(dirPath.c_str());
    if (!dir) {
        std::cerr << "[bmp] Cannot open directory: " << dirPath << "\n";
        return result;
    }
    struct dirent *entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (hasBmpExtension(name)) {
            result.push_back(dirPath + "/" + name);
        }
    }
    closedir(dir);
    std::sort(result.begin(), result.end());
    return result;
}

} // namespace bmp
