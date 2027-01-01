// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_ARUCO_NN_DECODE_UTILS_HPP
#define OPENCV_ARUCO_NN_DECODE_UTILS_HPP

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include "stages.hpp"

namespace cv {
namespace aruco_nn {
namespace detail {

inline Mat warpMarker(const Mat& gray, const Quad& ordered)
{
    const Point2f dst[] = {{0, 0}, {63, 0}, {63, 63}, {0, 63}};
    Mat warp;
    warpPerspective(gray, warp, getPerspectiveTransform(ordered.data(), dst),
                    Size(64, 64), INTER_LINEAR, BORDER_REPLICATE);
    return warp;
}

// Binarize once per arm. All dictionary sizes and the border check must see
// the same pixels, and the input warp must remain unchanged.
inline void prepareBitImages(const Mat& warp, const ArucoNNParams& params,
                             Mat& otsu, Mat& adaptive)
{
    const int crop = params.decodeCrop > 0 ? params.decodeCrop : 32;
    Mat src = warp;
    if (!params.decodeDual && crop != warp.cols)
        resize(warp, src, Size(crop, crop), 0, 0, INTER_LINEAR);
    Mat blurred;
    GaussianBlur(src, blurred, Size(3, 3), 0);
    threshold(blurred, otsu, 0, 255, THRESH_BINARY | THRESH_OTSU);
    if (params.decodeDual) {
        Mat small;
        resize(warp, small, Size(32, 32), 0, 0, INTER_LINEAR);
        const double offset = 5;
        adaptiveThreshold(small, adaptive, 255, ADAPTIVE_THRESH_GAUSSIAN_C,
                          THRESH_BINARY, 31, offset);
        // Mean minus offset can turn flat black cells white. Keep the darkest
        // band black, without crossing the midpoint of a low-contrast patch.
        double low, high;
        minMaxLoc(small, &low, &high);
        adaptive.setTo(0, small <= std::min(low + offset, (low + high) * 0.5));
    } else {
        adaptive.release();
    }
}

inline float borderDarkRatio(const Mat& bw, int s)
{
    const double width = double(bw.cols) / (s + 2), height = double(bw.rows) / (s + 2);
    const int n = s + 2;
    int dark = 0, tot = 0;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            if (r != 0 && r != n - 1 && c != 0 && c != n - 1) continue;
            const int y = std::min(bw.rows - 1, int((r + 0.5) * height));
            const int x = std::min(bw.cols - 1, int((c + 0.5) * width));
            ++tot;
            if (bw.at<uchar>(y, x) <= 127) ++dark;
        }
    return tot ? float(dark) / float(tot) : 0.f;
}

inline bool wellResolved4x4(const Quad& quad)
{
    // Each edge includes four data cells and two border cells.
    const float minSide = 6.f * 8.f;
    for (int i = 0; i < 4; ++i) {
        const Point2f edge = quad[(i + 1) % 4] - quad[i];
        if (edge.dot(edge) < minSide * minSide) return false;
    }
    return true;
}

struct GridEvidence
{
    int bright = 0;
    int maxSide = 0;
    int correct = 0;
    int stable = 0;
    int errors = 0;
};

// A 4x4 payload has few bits to reject texture. Check nine interior
// points per cell, including the black border of the 6x6 grid.
inline GridEvidence sampleGrid4x4(const Mat& bw, const uchar* bits)
{
    int xs[6][3], ys[6][3];
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < 3; ++k) {
            xs[i][k] = (4 * i + k + 1) * bw.cols / 24;
            ys[i][k] = (4 * i + k + 1) * bw.rows / 24;
        }
    }
    GridEvidence grid;
    int top = 0, bottom = 0, left = 0, right = 0;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            int white = 0;
            for (int y : ys[r]) {
                const uchar* row = bw.ptr<uchar>(y);
                for (int x : xs[c])
                    white += row[x] != 0;
            }
            if (r == 0 || r == 5 || c == 0 || c == 5) {
                if (white >= 5) {
                    ++grid.bright;
                    top += r == 0;
                    bottom += r == 5;
                    left += c == 0;
                    right += c == 5;
                }
            } else {
                const bool expected = (bits[r - 1] & (1 << (c - 1))) != 0;
                const int support = expected ? white : 9 - white;
                grid.errors += (bw.at<uchar>(ys[r][1], xs[c][1]) != 0) != expected;
                grid.correct += support;
                grid.stable += support >= 7;
            }
        }
    }
    grid.maxSide = std::max(std::max(top, bottom), std::max(left, right));
    return grid;
}

inline bool verifyGrid4x4(const Mat& otsu, const Mat& adaptive, const uchar* bits,
                          int distance, const Quad& quad, bool supplemental, float minDark = 0.f,
                          int* trimEdge = nullptr)
{
    const int maxBright = supplemental ? 4 : 5;
    const int maxSide = supplemental ? 2 : 3;
    const int minStable = supplemental || wellResolved4x4(quad) ? 13 : 11;
    int edge = -1;
    if (trimEdge) *trimEdge = -1;
    for (const Mat* image : {&otsu, &adaptive}) {
        const Mat& bw = *image;
        if (bw.empty() || (minDark > 0.f && borderDarkRatio(bw, 4) < minDark)) continue;
        const GridEvidence grid = sampleGrid4x4(bw, bits);
        // Both the border and the payload must support the winning view.
        if (grid.errors != distance || grid.bright > maxBright || grid.maxSide > maxSide) continue;
        if (grid.stable >= minStable && grid.correct >= 120) return true;

        // A nearby dark line can pull one edge outwards. Only recheck the
        // same exact code, moving one side inwards by half a cell. Require
        // all 16 cells to be stable and the entire border to be dark.
        if (!trimEdge || supplemental || distance != 0 || bw.cols < 24) continue;
        const int cut = (bw.cols + 6) / 12;
        for (int i = 0; i < 4; ++i) {
            const bool horizontal = i % 2 == 0;
            const Rect roi(i == 3 ? cut : 0, i == 0 ? cut : 0,
                           horizontal ? bw.cols : bw.cols - cut, horizontal ? bw.rows - cut : bw.rows);
            const Mat patch = bw(roi);
            const GridEvidence aligned = sampleGrid4x4(patch, bits);
            if (aligned.errors || aligned.bright || aligned.stable != 16 || aligned.correct < 120) continue;
            if (minDark > 0.f && borderDarkRatio(patch, 4) < minDark) continue;
            if (edge == -1) edge = i;
            else if (edge != i) edge = -2;
        }
    }
    if (!trimEdge || edge < 0) return false;
    *trimEdge = edge;
    return true;
}

inline void trimGridEdge(Quad& quad, int edge)
{
    const int next = (edge + 1) % 4;
    quad[edge] += (quad[(edge + 3) % 4] - quad[edge]) / 12.f;
    quad[next] += (quad[(edge + 2) % 4] - quad[next]) / 12.f;
}

inline bool passesBorder(const Mat& otsu, const Mat& adaptive, int size, float minimum)
{
    return minimum <= 0.f || borderDarkRatio(otsu, size) >= minimum ||
           (!adaptive.empty() && borderDarkRatio(adaptive, size) >= minimum);
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv

#endif
