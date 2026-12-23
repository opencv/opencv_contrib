// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Copyright 2026, The FlagOS Contributors.
// Private backend-neutral image view.
// Public adapters validate native buffers and streams before calling the runtime.
#ifndef OPENCV_TRITON_CORE_INTERNAL_HPP
#define OPENCV_TRITON_CORE_INTERNAL_HPP
#include <cstddef>
#include <cstdint>
namespace cv
{
namespace triton
{

// Adapter view of a pitched device image. The pointer already includes any ROI offset.
struct ImageView
{
    std::uintptr_t ptr;
    int rows;
    int cols;
    int type;
    std::size_t step;
};

}
} // namespace cv::triton
#endif  // OPENCV_TRITON_CORE_INTERNAL_HPP
