// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "perf_precomp.hpp"

#ifdef HAVE_EIGEN

namespace opencv_test { namespace {

typedef perf::TestBaseWithParam<tuple<int, bool> > Rgbd_NewtonPnP;

PERF_TEST_P(Rgbd_NewtonPnP, solve, testing::Combine(testing::Values(6, 50, 500), testing::Bool()))
{
    const int npoints = get<0>(GetParam());
    const bool planar = get<1>(GetParam());
    const Matx33d cameraMatrix(800, 0, 320, 0, 800, 240, 0, 0, 1);

    RNG& rng = theRNG();
    std::vector<Point3d> object;
    for (int i = 0; i < npoints; i++)
        object.push_back(Point3d(rng.uniform(-1., 1.), rng.uniform(-1., 1.), planar ? 0. : rng.uniform(-1., 1.)));
    std::vector<Point2d> image;
    projectPoints(object, Vec3d(0.5, -0.3, 0.2), Vec3d(0.2, 0.1, 5.), cameraMatrix, noArray(), image);
    for (Point2d& p : image)
        p += Point2d(rng.gaussian(0.5), rng.gaussian(0.5));

    Mat rvec, tvec;
    bool ok = false;
    TEST_CYCLE() ok = solvePnPNewton(object, image, cameraMatrix, noArray(), rvec, tvec);

    EXPECT_TRUE(ok);
    SANITY_CHECK_NOTHING();
}

}} // namespace

#endif // HAVE_EIGEN
