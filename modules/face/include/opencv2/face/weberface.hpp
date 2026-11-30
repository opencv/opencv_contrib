// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_FACE_WEBERFACE_HPP
#define OPENCV_FACE_WEBERFACE_HPP

#include "opencv2/core.hpp"

namespace cv {
namespace face {

//! @addtogroup face
//! @{

/** @brief Weber-face illumination normalization.

Computes the Weber-face representation described in @cite Wang2011Weber. Following Weber's law, every
pixel is compared with its 8 neighbours relative to its own intensity, so a multiplicative illumination
field that varies slowly across the face cancels out:

\f[ WF(x, y) = \arctan\left( \alpha \sum_{i=1}^{8} \frac{I(x, y) - I_i(x, y)}{I(x, y)} \right) \f]

where \f$I\f$ is the input smoothed with a Gaussian of standard deviation \p sigma and \f$I_i\f$ are its
8 neighbours (borders are replicated). The output is a single-channel CV_32F image of the same size, with
values in \f$(-\pi/2, \pi/2)\f$. It is a preprocessing step for face recognition and verification under
varying lighting and can be used with any recognizer of this module.

@param src Input image: a single channel, CV_8U, CV_16U or CV_32F, non-negative (linear light works best).
@param dst Output image, CV_32F, same size as @p src.
@param sigma Standard deviation of the Gaussian pre-smoothing, in pixels (0 disables the smoothing).
@param alpha Magnification of the local Weber contrast before the arctangent (> 0).

A small offset proportional to the image maximum is added before the division, so dark pixels are handled
safely and scaling the whole image by a positive constant leaves the result unchanged.
 */
CV_EXPORTS_W void weberFace(InputArray src, OutputArray dst, double sigma = 1.0, double alpha = 2.0);

//! @}

}} // namespace cv::face

#endif // OPENCV_FACE_WEBERFACE_HPP
