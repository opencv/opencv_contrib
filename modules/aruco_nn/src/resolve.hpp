// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_ARUCO_NN_RESOLVE_HPP
#define OPENCV_ARUCO_NN_RESOLVE_HPP

#include "decode_utils.hpp"

namespace cv {
namespace aruco_nn {
namespace detail {

// Compare conflicting IDs against their own canonical image patches. The
// proposal score and a normalized Hamming score are not interchangeable.
inline float cellError(const Mat& bw, const Mat& expected, int& mismatches)
{
    const int size = expected.rows;
    float error = 0.f;
    bool exact = true, binary = true;
    for (int r = 0; r < size; ++r) {
        for (int c = 0; c < size; ++c) {
            int white = 0;
            for (int dy = 1; dy <= 3; ++dy) {
                const int y = (4 * (r + 1) + dy) * bw.rows / (4 * (size + 2));
                const uchar* row = bw.ptr<uchar>(y);
                for (int dx = 1; dx <= 3; ++dx) {
                    const int x = (4 * (c + 1) + dx) * bw.cols / (4 * (size + 2));
                    white += row[x] != 0;
                }
            }
            const float target = expected.at<float>(r, c);
            error += std::abs(white / 9.f - target);
            const int y = (2 * r + 3) * bw.rows / (2 * (size + 2));
            const int x = (2 * c + 3) * bw.cols / (2 * (size + 2));
            binary = binary && (target == 0.f || target == 1.f);
            exact = exact && ((bw.at<uchar>(y, x) != 0) == (target == 1.f));
        }
    }
    // A fractional cell is represented by its area, not by a binary center.
    mismatches += binary && !exact;
    return error;
}

inline void resolveConflicts(const Mat& gray, const std::vector<Dictionary>& dictionaries,
                             const ArucoNNParams& params, std::vector<NeuralHit>& hits)
{
    if (hits.size() < 2) return;
    std::vector<float> errors(hits.size(), -1.f);
    std::vector<uchar> drop(hits.size(), 0);
    auto error = [&](size_t i) {
        if (errors[i] < 0.f) {
            const NeuralHit& h = hits[i];
            const Mat expected = dictionaries[h.dictIndex].getMarkerBits(h.id);
            Mat otsu, adaptive;
            prepareBitImages(warpMarker(gray, h.quad), params, otsu, adaptive);
            int mismatches = 0;
            float cost = cellError(otsu, expected, mismatches);
            if (!adaptive.empty())
                cost = std::min(cost, cellError(adaptive, expected, mismatches));
            // Charge one cell per threshold image that fails to reproduce
            // the entire code at the cell centers. Normalize across grids.
            errors[i] = (cost + mismatches) / float(expected.total());
        }
        return errors[i];
    };
    for (size_t a = 0; a < hits.size(); ++a) {
        for (size_t b = a + 1; b < hits.size(); ++b) {
            const NeuralHit& u = hits[a];
            const NeuralHit& v = hits[b];
            if (u.id == v.id && u.dictIndex == v.dictIndex) continue;
            if ((quadBounds(u.quad) & quadBounds(v.quad)).empty()) continue;
            if (!isContourConvex(u.quad) || !isContourConvex(v.quad)) continue;
            const double overlap = intersectConvexConvex(u.quad, v.quad, noArray());
            if (overlap <= 0 || 3 * overlap < contourArea(u.quad) + contourArea(v.quad))
                continue;
            // IoU >= 0.5. Keep only a unique winner, independently of input order.
            const float diff = error(a) - error(b);
            if (diff >= -1e-6f) drop[a] = 1;
            if (diff <=  1e-6f) drop[b] = 1;
        }
    }
    size_t n = 0;
    for (size_t i = 0; i < hits.size(); ++i)
        if (!drop[i]) hits[n++] = hits[i];
    hits.resize(n);
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv

#endif
