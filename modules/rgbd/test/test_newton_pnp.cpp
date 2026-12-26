// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "test_precomp.hpp"

namespace opencv_test { namespace {

#ifdef HAVE_EIGEN

struct PnPScene
{
    std::vector<Point3d> object;
    std::vector<Point2d> image;
    Matx33d R;
    Vec3d t;
};

static const Matx33d cameraMatrix(800, 0, 320, 0, 780, 240, 0, 0, 1);

// The object is far from its own origin, so errors in the translation are visible
static PnPScene generateScene(RNG& rng, int npoints, bool planar, double noise, InputArray distCoeffs)
{
    PnPScene s;
    const Vec3d center(3, -2, 1);
    for (int i = 0; i < npoints; i++)
    {
        s.object.push_back(Point3d(center[0] + rng.uniform(-1., 1.), center[1] + rng.uniform(-1., 1.),
                                   center[2] + (planar ? 0. : rng.uniform(-1., 1.))));
    }
    const Vec3d axis(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1));
    const Vec3d rvec = normalize(axis) * rng.uniform(0., 3.);
    Rodrigues(rvec, s.R);
    s.t = Vec3d(rng.uniform(-1., 1.), rng.uniform(-1., 1.), rng.uniform(4., 8.)) - s.R * center;
    projectPoints(s.object, rvec, s.t, cameraMatrix, distCoeffs, s.image);
    for (Point2d& p : s.image)
        p += Point2d(rng.gaussian(noise), rng.gaussian(noise));
    return s;
}

static double reprojectionRMSE(const PnPScene& s, InputArray distCoeffs, const Mat& rvec, const Mat& tvec)
{
    std::vector<Point2d> projected;
    projectPoints(s.object, rvec, tvec, cameraMatrix, distCoeffs, projected);
    return cv::norm(projected, s.image, NORM_L2) / std::sqrt((double)s.image.size());
}

typedef testing::TestWithParam<tuple<int, bool> > Rgbd_NewtonPnP_Points;

TEST_P(Rgbd_NewtonPnP_Points, exact)
{
    const int npoints = get<0>(GetParam());
    const bool planar = get<1>(GetParam());
    const Vec<double, 5> distCoeffs(0.1, -0.05, 0.001, -0.002, 0.01);

    RNG& rng = theRNG();
    for (int i = 0; i < 20; i++)
    {
        SCOPED_TRACE(i);
        const PnPScene s = generateScene(rng, npoints, planar, 0, distCoeffs);
        Mat rvec, tvec;
        ASSERT_TRUE(solvePnPNewton(s.object, s.image, cameraMatrix, distCoeffs, rvec, tvec));
        EXPECT_LT(reprojectionRMSE(s, distCoeffs, rvec, tvec), 1e-2);
        Matx33d R;
        Rodrigues(rvec, R);
        EXPECT_LT(cv::norm(R, s.R, NORM_INF), 1e-3);
        EXPECT_LT(cv::norm(Vec3d(tvec), s.t, NORM_INF), 1e-2);
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Rgbd_NewtonPnP_Points, testing::Combine(testing::Values(6, 10, 100), testing::Bool()));

TEST(Rgbd_NewtonPnP, noise_same_as_iterative)
{
    RNG& rng = theRNG();
    for (int i = 0; i < 20; i++)
    {
        SCOPED_TRACE(i);
        const PnPScene s = generateScene(rng, 50, false, 1., noArray());
        Mat rvec, tvec, rvecRef, tvecRef;
        ASSERT_TRUE(solvePnPNewton(s.object, s.image, cameraMatrix, noArray(), rvec, tvec));
        ASSERT_TRUE(solvePnP(s.object, s.image, cameraMatrix, noArray(), rvecRef, tvecRef));
        EXPECT_LT(reprojectionRMSE(s, noArray(), rvec, tvec),
                  1.05 * reprojectionRMSE(s, noArray(), rvecRef, tvecRef));
    }
}

TEST(Rgbd_NewtonPnP, input_types)
{
    const PnPScene s = generateScene(theRNG(), 10, false, 0, noArray());
    Mat rvecRef, tvecRef;
    ASSERT_TRUE(solvePnPNewton(s.object, s.image, cameraMatrix, noArray(), rvecRef, tvecRef));

    std::vector<Point3f> object32f(s.object.begin(), s.object.end());
    std::vector<Point2f> image32f(s.image.begin(), s.image.end());
    const Matx33f cameraMatrix32f = cameraMatrix;
    Mat rvec, tvec;
    ASSERT_TRUE(solvePnPNewton(object32f, image32f, cameraMatrix32f, noArray(), rvec, tvec));
    EXPECT_LT(cvtest::norm(tvec, tvecRef, NORM_INF), 1e-3);

    const Mat objectMat = Mat(s.object).reshape(1), imageMat = Mat(s.image).reshape(1);
    ASSERT_EQ(objectMat.size(), Size(3, 10));
    ASSERT_TRUE(solvePnPNewton(objectMat, imageMat, cameraMatrix, noArray(), rvec, tvec));
    EXPECT_EQ(0, cvtest::norm(tvec, tvecRef, NORM_INF));

    ASSERT_TRUE(solvePnPNewton(Mat(s.object).t(), Mat(s.image).t(), cameraMatrix, noArray(), rvec, tvec));
    EXPECT_EQ(0, cvtest::norm(tvec, tvecRef, NORM_INF));
}

TEST(Rgbd_NewtonPnP, bad_arguments)
{
    const PnPScene s = generateScene(theRNG(), 5, false, 0, noArray());
    Mat rvec, tvec;
    const std::vector<Point3d> object3(s.object.begin(), s.object.begin() + 3);
    const std::vector<Point2d> image3(s.image.begin(), s.image.begin() + 3);
    EXPECT_THROW(solvePnPNewton(object3, image3, cameraMatrix, noArray(), rvec, tvec), cv::Exception);
    EXPECT_THROW(solvePnPNewton(s.object, image3, cameraMatrix, noArray(), rvec, tvec), cv::Exception);
}

TEST(Rgbd_NewtonPnP, degenerate)
{
    // All lines of sight are the same, the depth can't be found
    const std::vector<Point3d> object(5, Point3d(1, 2, 3));
    const std::vector<Point2d> image(5, Point2d(320, 240));
    Mat rvec, tvec;
    EXPECT_FALSE(solvePnPNewton(object, image, cameraMatrix, noArray(), rvec, tvec));
    EXPECT_TRUE(rvec.empty());
    EXPECT_TRUE(tvec.empty());
}

#else

TEST(Rgbd_NewtonPnP, requires_eigen)
{
    Mat rvec, tvec;
    EXPECT_THROW(solvePnPNewton(Mat(), Mat(), Mat(), Mat(), rvec, tvec), cv::Exception);
}

#endif

}} // namespace
