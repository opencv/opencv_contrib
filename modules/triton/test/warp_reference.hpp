// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright 2026, The FlagOS Contributors.
#ifndef OPENCV_TRITON_TEST_WARP_REFERENCE_HPP
#define OPENCV_TRITON_TEST_WARP_REFERENCE_HPP

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace opencv_test
{
namespace triton_test
{

using cv::Mat;
using cv::Matx22d;
using cv::Matx23d;
using cv::Scalar;
using cv::Size;
using cv::Vec2d;
using cv::saturate_cast;

inline float multiplyThenAdd(float a, float b, float c)
{
    const volatile float product = a * b;
    return product + c;
}

inline std::array<float, 4> affineCubicWeights(float fraction)
{
    const float complement = 1.f - fraction;
    const float square = fraction * fraction, complementSquare = complement * complement;
    const float left = -0.75f * (fraction * complementSquare);
    const float right = -0.75f * (square * complement);
    const float middle = std::fma(square, std::fma(1.25f, fraction, -2.25f), 1.f);
    return {{left, middle, 1.f - left - middle - right, right}};
}

// Scalar reference with fixed rounding for the test matrices and border modes exercised in the accuracy tests.
template <typename T>
Mat fixedWarpReference(const Mat &src, const Mat &matrix, Size size, int flags, int border,
                       const Scalar &value, const Mat &initial)
{
    Mat samplingMatrix = matrix;
    if (!(flags & cv::WARP_INVERSE_MAP))
    {
        const Matx22d linear(matrix.at<double>(0, 0), matrix.at<double>(0, 1),
                             matrix.at<double>(1, 0), matrix.at<double>(1, 1));
        const Matx22d inverse = linear.inv();
        const Vec2d translation =
            -(inverse * Vec2d(matrix.at<double>(0, 2), matrix.at<double>(1, 2)));
        samplingMatrix = Mat(Matx23d(inverse(0, 0), inverse(0, 1), translation(0),
                                     inverse(1, 0), inverse(1, 1), translation(1)));
    }
    Mat coefficients;
    samplingMatrix.convertTo(coefficients, CV_32F);
    const float *mx = coefficients.ptr<float>(0), *my = coefficients.ptr<float>(1);
    const int mode = flags & cv::INTER_MAX;
    const int channels = src.channels();
    const bool transparent = border == cv::BORDER_TRANSPARENT;
    CV_Assert(!transparent || (mode != cv::INTER_CUBIC && initial.size() == size &&
                               initial.type() == src.type()));
    Mat result = transparent ? initial.clone() : Mat(size, src.type());
    const auto inside = [&](int col, int row)
    {
        return 0 <= col && col < src.cols && 0 <= row && row < src.rows;
    };
    for (int y = 0; y < size.height; ++y)
    {
        const float tx = multiplyThenAdd(float(y), mx[1], mx[2]);
        const float ty = multiplyThenAdd(float(y), my[1], my[2]);
        T *output = result.ptr<T>(y);
        for (int x = 0; x < size.width; ++x)
        {
            float sx = std::fma(float(x), mx[0], tx);
            float sy = std::fma(float(x), my[0], ty);
            if (mode == cv::INTER_CUBIC)
            {
                const float width = float(std::max(src.cols, 16));
                const float height = float(std::max(src.rows, 16));
                sx = std::clamp(multiplyThenAdd(float(x), mx[0], tx), -width, 2 * width);
                sy = std::clamp(multiplyThenAdd(float(x), my[0], ty), -height, 2 * height);
            }
            const int ix = int(std::floor(sx)), iy = int(std::floor(sy));
            const float ax = sx - float(ix), ay = sy - float(iy);
            const int nearestX = cvRound(sx), nearestY = cvRound(sy);
            if (transparent)
            {
                if (mode == cv::INTER_NEAREST ? !inside(nearestX, nearestY)
                                              : ix < -1 || ix >= src.cols ||
                                                    iy < -1 || iy >= src.rows)
                    continue;
            }
            for (int c = 0; c < channels; ++c)
            {
                const auto sample = [&](int col, int row) -> float
                {
                    if (transparent)
                        return inside(col, row) ? src.ptr<T>(row)[col * channels + c]
                                                : output[x * channels + c];
                    col = cv::borderInterpolate(col, src.cols, border);
                    row = cv::borderInterpolate(row, src.rows, border);
                    return col < 0 || row < 0 ? saturate_cast<T>(value[c])
                                              : src.ptr<T>(row)[col * channels + c];
                };
                float out = 0.f;
                if (mode == cv::INTER_NEAREST)
                    out = sample(nearestX, nearestY);
                else if (mode == cv::INTER_CUBIC)
                {
                    const auto wx = affineCubicWeights(ax), wy = affineCubicWeights(ay);
                    for (int j = 0; j < 4; ++j)
                    {
                        float row = 0.f;
                        for (int i = 0; i < 4; ++i)
                            row = std::fma(sample(ix + i - 1, iy + j - 1), wx[i], row);
                        out = std::fma(row, wy[j], out);
                    }
                }
                else
                {
                    const float p00 = sample(ix, iy), p10 = sample(ix, iy + 1);
                    const float top = std::fma(ax, sample(ix + 1, iy) - p00, p00);
                    const float bottom = std::fma(ax, sample(ix + 1, iy + 1) - p10, p10);
                    out = std::fma(ay, bottom - top, top);
                }
                output[x * channels + c] = saturate_cast<T>(out);
            }
        }
    }
    return result;
}

inline Mat fixedWarpReference(const Mat &src, const Mat &matrix, Size size, int flags,
                              int border, const Scalar &value = Scalar(), const Mat &initial = Mat())
{
    if (src.depth() == CV_8U)
        return fixedWarpReference<uchar>(src, matrix, size, flags, border, value, initial);
    if (src.depth() == CV_16U)
        return fixedWarpReference<ushort>(src, matrix, size, flags, border, value, initial);
    CV_Assert(src.depth() == CV_32F);
    return fixedWarpReference<float>(src, matrix, size, flags, border, value, initial);
}

} // namespace triton_test
} // namespace opencv_test

#endif
