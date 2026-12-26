// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"

#ifdef HAVE_EIGEN
#include "NPnP/BarrierMethodSettings.h"
#include "NPnP/NPnpInput.h"
#include "NPnP/NPnpObjective.h"
#include "NPnP/NPnpProblemSolver.h"
#endif

namespace cv
{
namespace rgbd
{

#ifdef HAVE_EIGEN

// Object-space error does not see the sign of the depth. For a planar object the pose mirrored through the
// camera center is also a rigid motion and has the same error, so the solver may return either of the two.
// Points are relative to their centroid, so tvec is the position of the centroid.
static void mirrorPlanarPose(const std::vector<Eigen::Vector3d>& points, Eigen::Matrix3d& R, Eigen::Vector3d& t)
{
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const Eigen::Vector3d& p : points)
        cov += p * p.transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    if (eig.eigenvalues()[0] > 1e-9 * eig.eigenvalues()[2])
        return;
    const Eigen::Vector3d n = eig.eigenvectors().col(0);
    R = (R * (2.0 * n * n.transpose() - Eigen::Matrix3d::Identity())).eval();
    t = -t;
}

static bool allPointsInFront(const std::vector<Eigen::Vector3d>& points, const Eigen::Matrix3d& R,
                             const Eigen::Vector3d& t)
{
    for (const Eigen::Vector3d& p : points)
    {
        if (!(R.row(2).dot(p) + t.z() > 0))
            return false;
    }
    return true;
}

bool solvePnPNewton(InputArray _objectPoints, InputArray _imagePoints, InputArray _cameraMatrix,
                    InputArray _distCoeffs, OutputArray _rvec, OutputArray _tvec)
{
    CV_INSTRUMENT_REGION();

    Mat opoints = _objectPoints.getMat(), ipoints = _imagePoints.getMat();
    const int npoints = std::max(opoints.checkVector(3, CV_32F), opoints.checkVector(3, CV_64F));
    CV_CheckGE(npoints, 4, "At least 4 object points of type CV_32F or CV_64F are required");
    CV_CheckEQ(npoints, std::max(ipoints.checkVector(2, CV_32F), ipoints.checkVector(2, CV_64F)),
               "The number of image points must match the number of object points");

    std::vector<Point3d> object;
    std::vector<Point2d> image, normalized;
    opoints.reshape(3, npoints).convertTo(object, CV_64F);
    ipoints.reshape(2, npoints).convertTo(image, CV_64F);
    undistortPoints(image, normalized, _cameraMatrix, _distCoeffs);

    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (const Point3d& p : object)
        centroid += Eigen::Vector3d(p.x, p.y, p.z);
    centroid /= npoints;

    std::vector<Eigen::Vector3d> points, lines;
    std::vector<int> indices;
    points.reserve(npoints);
    lines.reserve(npoints);
    indices.reserve(npoints);
    for (int i = 0; i < npoints; i++)
    {
        points.push_back(Eigen::Vector3d(object[i].x, object[i].y, object[i].z) - centroid);
        lines.push_back(Eigen::Vector3d(normalized[i].x, normalized[i].y, 1.0).normalized());
        indices.push_back(i);
    }

    const std::vector<double> weights(npoints, 1.0);
    auto objective = NPnP::PnpObjective::init(NPnP::PnpInput::init(points, lines, weights, indices));
    auto settings = NPnP::BarrierMethodSettings::init(1E-14, 20, 1000, 50);
    NPnP::PnpResult result = NPnP::PnpProblemSolver::init()->solve_pnp(objective, settings);

    Eigen::Matrix3d R = result.rotation_matrix().transpose();
    Eigen::Vector3d t = result.translation_vector();
    if (!R.allFinite() || !t.allFinite())
        return false;
    if (t.z() < 0)
        mirrorPlanarPose(points, R, t);
    if (!allPointsInFront(points, R, t))
        return false;
    t -= R * centroid;

    Matx33d rmat;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            rmat(i, j) = R(i, j);
    Rodrigues(rmat, _rvec);
    Mat(Vec3d(t.x(), t.y(), t.z())).copyTo(_tvec);
    return true;
}

#else

bool solvePnPNewton(InputArray, InputArray, InputArray, InputArray, OutputArray, OutputArray)
{
    CV_Error(Error::StsNotImplemented, "solvePnPNewton requires OpenCV built with Eigen");
}

#endif

} // namespace rgbd
} // namespace cv
