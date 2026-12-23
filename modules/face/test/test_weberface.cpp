// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"
#include "opencv2/face/weberface.hpp"

namespace opencv_test { namespace {

// straightforward reference: Gaussian smoothing, then the 8-neighbour Weber contrast with replicated borders
static Mat weberReference(const Mat& src, double sigma, double alpha)
{
    Mat f;
    src.convertTo(f, CV_32F);
    if (sigma > 0)
        GaussianBlur(f, f, Size(), sigma, sigma, BORDER_REPLICATE);
    double mn, mx;
    minMaxLoc(f, &mn, &mx);
    const float eps = (float)std::max(1e-3 * mx, (double)FLT_MIN);
    Mat out(f.size(), CV_32F);
    for (int y = 0; y < f.rows; y++)
        for (int x = 0; x < f.cols; x++)
        {
            const float c = f.at<float>(y, x) + eps;
            float s = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                {
                    if (dx == 0 && dy == 0)
                        continue;
                    const int yy = std::min(std::max(y + dy, 0), f.rows - 1);
                    const int xx = std::min(std::max(x + dx, 0), f.cols - 1);
                    s += c - (f.at<float>(yy, xx) + eps);
                }
            out.at<float>(y, x) = std::atan((float)alpha * s / c);
        }
    return out;
}

TEST(Face_WeberFace, matches_reference)
{
    RNG& rng = TS::ptr()->get_rng();
    Mat img(48, 42, CV_32F);
    rng.fill(img, RNG::UNIFORM, 10, 250);
    for (double sigma : {0.0, 0.75, 1.0, 2.0})
    {
        Mat dst;
        face::weberFace(img, dst, sigma, 2.0);
        EXPECT_EQ(CV_32F, dst.type());
        EXPECT_EQ(img.size(), dst.size());
        EXPECT_LE(cvtest::norm(dst, weberReference(img, sigma, 2.0), NORM_INF), 1e-4) << "sigma=" << sigma;
    }
}

TEST(Face_WeberFace, constant_image_is_zero)
{
    Mat img(32, 32, CV_8U, Scalar(120));
    Mat dst;
    face::weberFace(img, dst);
    EXPECT_LE(cvtest::norm(dst, NORM_INF), 1e-5);
}

TEST(Face_WeberFace, invariant_to_global_illumination_scale)
{
    RNG& rng = TS::ptr()->get_rng();
    Mat img(64, 56, CV_32F);
    rng.fill(img, RNG::UNIFORM, 5, 200);
    Mat a, b;
    face::weberFace(img, a);
    face::weberFace(img * 3.7, b);
    EXPECT_LE(cvtest::norm(a, b, NORM_INF), 1e-4);
}

TEST(Face_WeberFace, output_range_and_input_depths)
{
    RNG& rng = TS::ptr()->get_rng();
    Mat img8(40, 40, CV_8U);
    rng.fill(img8, RNG::UNIFORM, 0, 256);
    Mat img16, img32;
    img8.convertTo(img16, CV_16U);
    img8.convertTo(img32, CV_32F);
    Mat d8, d16, d32;
    face::weberFace(img8, d8);
    face::weberFace(img16, d16);
    face::weberFace(img32, d32);
    EXPECT_LE(cvtest::norm(d8, d32, NORM_INF), 1e-5);
    EXPECT_LE(cvtest::norm(d16, d32, NORM_INF), 1e-5);
    double mn, mx;
    minMaxLoc(d8, &mn, &mx);
    EXPECT_GT(mn, -CV_PI / 2);
    EXPECT_LT(mx, CV_PI / 2);
}

TEST(Face_WeberFace, rejects_invalid_input)
{
    Mat color(16, 16, CV_8UC3, Scalar::all(100)), dst;
    EXPECT_THROW(face::weberFace(color, dst), cv::Exception);
    Mat gray(16, 16, CV_8U, Scalar(100));
    EXPECT_THROW(face::weberFace(gray, dst, -1.0), cv::Exception);
    EXPECT_THROW(face::weberFace(gray, dst, 1.0, 0.0), cv::Exception);
    EXPECT_THROW(face::weberFace(Mat(), dst), cv::Exception);
}

}} // namespace
