// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Copyright 2026, The FlagOS Contributors.
// Shared adapter entry points for runtime submission and OpenCV error mapping.
#include "precomp.hpp"
#include "runtime/cvtcolor.hpp"
#include "runtime/warpaffine.hpp"
#include "runtime/runtime.hpp"
#include "entry.hpp"
namespace cv
{
namespace triton
{

namespace detail
{

cv_triton_runtime::DeviceView toDeviceView(const ImageView &v, int device,
                                           std::uintptr_t alloc_base, std::size_t alloc_bytes)
{
    cv_triton_runtime::DeviceView d;
    d.ctx.device = device; // the runtime identifies the context itself (cuCtxGetId)
    d.ptr = v.ptr;         // the first element of the view: the ROI offset is already applied
    d.rows = v.rows;
    d.cols = v.cols;
    d.channels = CV_MAT_CN(v.type);
    const int depth = CV_MAT_DEPTH(v.type);
    if (depth != CV_8U && depth != CV_32F && depth != CV_16U)
        CV_Error(Error::StsUnsupportedFormat,
                 "cv::triton: only CV_8U, CV_16U and CV_32F are supported");
    d.type = depth == CV_8U ? cv_triton_runtime::ElemType::U8
                            : (depth == CV_16U ? cv_triton_runtime::ElemType::U16
                                               : cv_triton_runtime::ElemType::F32);
    d.step = v.step;
    d.alloc_base = alloc_base;
    d.alloc_bytes = alloc_bytes;
    return d;
}

void resizeDevice(const cv_triton_runtime::DeviceView &src,
                  const cv_triton_runtime::DeviceView &dst, Size dsize, double fx, double fy,
                  int interpolation, int device, std::uintptr_t stream)
{
    cv_triton_runtime::ResizeRequest req;
    req.src = src;
    req.dst = dst;
    req.dsize_w = dsize.width;
    req.dsize_h = dsize.height;
    req.fx = fx;
    req.fy = fy;
    req.interpolation = interpolation;
    cv_triton_runtime::ExecContext ex;
    ex.ctx = req.src.ctx;
    ex.ctx.device = device;
    ex.stream = stream;
    const cv_triton_runtime::Status s = runtime::resize(req, ex);
    requireStatus(s, "resize", true);
    // Asynchronous: everything is on `stream`. No implicit synchronisation.
}

void warpAffineDevice(const cv_triton_warp::Request &req, int device, std::uintptr_t stream)
{
    cv_triton_runtime::ExecContext ex;
    ex.ctx = req.src.ctx;
    ex.ctx.device = device;
    ex.stream = stream;
    const cv_triton_runtime::Status s = runtime::warpAffine(req, ex);
    requireStatus(s, "warpAffine", true);
    // Asynchronous: same contract as resizeDevice().
}

void cvtColorDevice(const cv_triton_color::Request &req, int device, std::uintptr_t stream)
{
    cv_triton_runtime::ExecContext ex;
    ex.ctx = req.src.ctx;
    ex.ctx.device = device;
    ex.stream = stream;
    const cv_triton_runtime::Status s = runtime::cvtColor(req, ex);
    requireStatus(s, "cvtColor", true);
    // Asynchronous: same contract as resizeDevice().
}

} // namespace detail

}
} // namespace cv::triton
