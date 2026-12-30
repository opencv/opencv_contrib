// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "opencv2/face/weberface.hpp"

namespace cv {
namespace face {

void weberFace(InputArray _src, OutputArray _dst, double sigma, double alpha)
{
    CV_INSTRUMENT_REGION();

    Mat src = _src.getMat();
    CV_Assert(!src.empty());
    CV_Assert(src.channels() == 1);
    CV_Assert(src.depth() == CV_8U || src.depth() == CV_16U || src.depth() == CV_32F);
    CV_Assert(sigma >= 0 && alpha > 0);

    Mat f;
    src.convertTo(f, CV_32F);
    if (sigma > 0)
        GaussianBlur(f, f, Size(), sigma, sigma, BORDER_REPLICATE);

    double minVal = 0, maxVal = 0;
    minMaxLoc(f, &minVal, &maxVal);
    CV_Assert(minVal >= 0);
    // offset proportional to the image maximum: safe division, and invariance to a global positive scale
    const float eps = (float)std::max(1e-3 * maxVal, (double)FLT_MIN);
    Mat fe = f + eps;

    // sum over the 8 neighbours of (centre - neighbour) = 9 * centre - (3x3 box sum)
    Mat box;
    boxFilter(fe, box, CV_32F, Size(3, 3), Point(-1, -1), false, BORDER_REPLICATE);

    _dst.create(src.size(), CV_32F);
    Mat dst = _dst.getMat();
    const float a = (float)alpha;
    for (int y = 0; y < fe.rows; y++)
    {
        const float* c = fe.ptr<float>(y);
        const float* b = box.ptr<float>(y);
        float* d = dst.ptr<float>(y);
        for (int x = 0; x < fe.cols; x++)
            d[x] = std::atan(a * (9.f * c[x] - b[x]) / c[x]);
    }
}

}} // namespace cv::face
