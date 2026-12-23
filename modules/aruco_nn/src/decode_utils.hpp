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
