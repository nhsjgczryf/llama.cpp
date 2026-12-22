#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

// Pred-2D at threshold zero. Compare resized RGB bytes before the per-channel affine normalization.
// Indices refer to whole 2x2 groups in spatial merge order. Empty means the dense graph.
inline std::vector<int32_t> mtmd_pixel_prune(const uint8_t * rgb, int width, int height) {
    constexpr int side = 32;
    constexpr int row_bytes = side * 3;
    const size_t stride = size_t(width) * 3;
    const size_t pitch = stride * side;
    const int cols = width / side;
    const int rows = height / side;

    auto equal = [=](const uint8_t * a, const uint8_t * b) {
        // Test both edges first, then scan the interior in memory order.
        if (std::memcmp(a, b, row_bytes) != 0 ||
            std::memcmp(a + (side - 1) * stride, b + (side - 1) * stride, row_bytes) != 0) {
            return false;
        }
        for (int i = 1; i < side - 1; ++i) {
            if (std::memcmp(a + i * stride, b + i * stride, row_bytes) != 0) {
                return false;
            }
        }
        return true;
    };

    std::vector<int32_t> keep;
    keep.reserve(size_t(cols) * rows);
    int32_t index = 0;
    for (int y = 0; y < rows; ++y) {
        const uint8_t * cur = rgb + y * pitch;
        bool predict_top = y > 0;
        for (int x = 0; x < cols; ++x, ++index, cur += row_bytes) {
            // X == B becomes A == C at the next column.
            const bool vertical = y > 0 && (predict_top || x + 1 < cols) && equal(cur, cur - pitch);
            if (predict_top ? !vertical : (x == 0 || !equal(cur, cur - row_bytes))) {
                keep.push_back(index);
            }
            predict_top = vertical;
        }
    }
    if (keep.size() == size_t(index)) {
        return {};
    }
    return keep;
}

// Anchored Pred-2D. Only the anchors of the previous row are needed for reconstruction.
inline std::vector<int32_t> mtmd_pixel_prune_anchored(const uint8_t * rgb, int width, int height, uint8_t threshold) {
    constexpr int side = 32;
    constexpr int row_bytes = side * 3;
    const size_t stride = size_t(width) * 3;
    const int cols = width / side;
    const int rows = height / side;

    auto row_matches = [=](const uint8_t * a, const uint8_t * b) {
        // A byte reduction allows SIMD without widening to signed integers.
        uint8_t max_diff = 0;
        for (int i = 0; i < row_bytes; ++i) {
            const uint8_t x = a[i];
            const uint8_t y = b[i];
            const uint8_t diff = std::max(x, y) - std::min(x, y);
            max_diff = std::max(max_diff, diff);
        }
        return max_diff <= threshold;
    };
    auto similar = [=](const uint8_t * a, const uint8_t * b) {
        if (a == b) {
            return true;
        }
        if (!row_matches(a, b) || !row_matches(a + (side - 1) * stride, b + (side - 1) * stride)) {
            return false;
        }
        for (int i = 1; i < side - 1; ++i) {
            if (!row_matches(a + i * stride, b + i * stride)) {
                return false;
            }
        }
        return true;
    };

    std::vector<const uint8_t *> refs(cols);
    std::vector<int32_t> keep;
    keep.reserve(size_t(cols) * rows);
    int32_t index = 0;
    for (int y = 0; y < rows; ++y) {
        const uint8_t * cur = rgb + size_t(y) * side * stride;
        const uint8_t * corner = nullptr;
        for (int x = 0; x < cols; ++x, ++index, cur += row_bytes) {
            const uint8_t * top = refs[x];
            const uint8_t * pred = x == 0 ? top : refs[x - 1];
            // Similarity is not transitive. Both comparisons use reconstructed neighbors.
            if (x > 0 && y > 0 && pred != top && corner != top && similar(corner, pred) && !similar(corner, top)) {
                pred = top;
            }
            if (!pred || !similar(cur, pred)) {
                keep.push_back(index);
                pred = cur;
            }
            corner = top;
            refs[x] = pred;
        }
    }
    if (keep.size() == size_t(index)) {
        return {};
    }
    return keep;
}

inline std::vector<int32_t> mtmd_pixel_prune(const uint8_t * rgb, int width, int height, uint8_t threshold) {
    return threshold == 0 ? mtmd_pixel_prune(rgb, width, height)
                          : mtmd_pixel_prune_anchored(rgb, width, height, threshold);
}
