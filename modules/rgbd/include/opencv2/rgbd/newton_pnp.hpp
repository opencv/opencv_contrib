// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef __OPENCV_RGBD_NEWTON_PNP_HPP__
#define __OPENCV_RGBD_NEWTON_PNP_HPP__

#include "opencv2/core.hpp"

namespace cv
{
namespace rgbd
{

//! @addtogroup rgbd
//! @{

/** @brief Finds an object pose from 3D-2D point correspondences with the Newton-PnP solver @cite jubran2022newton.

The solver minimizes the sum of squared distances between the transformed object points and the lines of sight
of the matching image points. The problem is relaxed to a semidefinite program, solved with a barrier (interior
point) method, and the result is refined with a local search on the unit quaternion. No initial guess is needed.

The rotation and translation have the same meaning as in cv::solvePnP: they bring points from the object
coordinate system to the camera coordinate system.

@param objectPoints Object points in the object coordinate space, Nx3 1-channel or 1xN/Nx1 3-channel,
or vector\<Point3f\> / vector\<Point3d\>. At least 4 points are required.
@param imagePoints Corresponding image points, Nx2 1-channel or 1xN/Nx1 2-channel,
or vector\<Point2f\> / vector\<Point2d\>.
@param cameraMatrix Input camera intrinsic matrix \f$\cameramatrix{A}\f$ .
@param distCoeffs Input vector of distortion coefficients, see cv::solvePnP. If the vector is empty, zero
distortion is assumed.
@param rvec Output rotation vector (3x1, CV_64F), see cv::Rodrigues.
@param tvec Output translation vector (3x1, CV_64F).

@return true if a finite pose that puts the object in front of the camera was found. On false, rvec and tvec
are not changed.

@note
-   The function requires OpenCV built with Eigen. Without it, an Error::StsNotImplemented exception is thrown.
-   All points are used, so outliers must be removed first, for example with cv::solvePnPRansac.
-   The error is measured in object space. To minimize the reprojection error, pass the result to
    cv::solvePnPRefineLM.
 */
CV_EXPORTS_W bool solvePnPNewton(InputArray objectPoints, InputArray imagePoints,
                                 InputArray cameraMatrix, InputArray distCoeffs,
                                 OutputArray rvec, OutputArray tvec);

//! @}

} // namespace rgbd
} // namespace cv

#endif // __OPENCV_RGBD_NEWTON_PNP_HPP__
