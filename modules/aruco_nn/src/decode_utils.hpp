// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_ARUCO_NN_DECODE_UTILS_HPP
#define OPENCV_ARUCO_NN_DECODE_UTILS_HPP

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <opencv2/aruco_nn.hpp>

namespace cv {
namespace aruco_nn {
namespace detail {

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
        adaptiveThreshold(small, adaptive, 255, ADAPTIVE_THRESH_GAUSSIAN_C,
                          THRESH_BINARY, 31, 5);
    } else {
        adaptive.release();
    }
}

// A 4x4 payload has few bits to reject texture. For each cell in the
// 6x6 grid (including the border), check a 3x3 array of interior points.
inline bool verifyGrid4x4(const Mat& otsu, const Mat& adaptive, const uchar* bits)
{
    bool border = false, grid = false;
    for (const Mat* image : {&otsu, &adaptive}) {
        if (image->empty()) continue;
        const Mat& bw = *image;
        int coord[6][3];
        for (int i = 0; i < 6; ++i)
            for (int k = 0; k < 3; ++k)
                coord[i][k] = (4 * i + k + 1) * bw.cols / 24;
        int bright = 0, top = 0, bottom = 0, left = 0, right = 0;
        int correct = 0, stable = 0;
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                int white = 0;
                for (int y : coord[r]) {
                    const uchar* row = bw.ptr<uchar>(y);
                    for (int x : coord[c])
                        white += row[x] != 0;
                }
                if (r == 0 || r == 5 || c == 0 || c == 5) {
                    if (white >= 5) {
                        ++bright;
                        top += r == 0;
                        bottom += r == 5;
                        left += c == 0;
                        right += c == 5;
                    }
                } else {
                    const bool expected = (bits[r - 1] & (1 << (c - 1))) != 0;
                    const int support = expected ? white : 9 - white;
                    correct += support;
                    stable += support >= 7;
                }
            }
        }
        // Each check may be satisfied by either binarization. Never change ID.
        // At most four bright border cells, no more than two on a side.
        // At least 13 of 16 payload cells need 7/9 votes, and 120/144 samples agree.
        border = border || (bright <= 4 && top <= 2 && bottom <= 2 && left <= 2 && right <= 2);
        grid = grid || (stable >= 13 && correct >= 120);
        if (border && grid) return true;
    }
    return false;
}

inline float borderDarkRatio(const Mat& bw, int s)
{
    const int crop = bw.cols;
    const double cell = double(crop) / (s + 2);
    const int n = s + 2;
    int dark = 0, tot = 0;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            if (r != 0 && r != n - 1 && c != 0 && c != n - 1) continue;
            const int y = std::min(crop - 1, int((r + 0.5) * cell));
            const int x = std::min(crop - 1, int((c + 0.5) * cell));
            ++tot;
            if (bw.at<uchar>(y, x) <= 127) ++dark;
        }
    return tot ? float(dark) / float(tot) : 0.f;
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
