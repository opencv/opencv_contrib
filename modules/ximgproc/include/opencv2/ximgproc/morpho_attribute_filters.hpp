// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef __OPENCV_ATTRIBUTE_FILTERS_MORPHOLOGY_HPP__
#define __OPENCV_ATTRIBUTE_FILTERS_MORPHOLOGY_HPP__

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace cv {
namespace ximgproc {
namespace morpho_attribute_filters{

 /**
 * @addtogroup ximgproc_morpho_attribute_filters Morphological attribute filters
 *
 * Attribute opening and closing are connected morphological filters that remove or fill image structures based on attribute criteria (like area, diameter, or length)
 * rather than a fixed structuring element.
 * Unlike traditional morphological opening and closing which erode/dilate with a structuring element, shapes—attribute operators preserve the exact
 * geometry of the remaining components.
 * (As a reminder in order to be an opening or closing, the operator must be idempotent, increasing and anti-extensive/extensive.)
 * Implementations of such filters is based on the component tree representation of the image (max-tree or min-tree) see \cite salembier1998maxtree.
 * Efficients algorithms for computing these tree are described in \cite carlinet2013fair and \cite blin2022maxtreegpu.
 * @ingroup ximgproc_connected_operators_morphology
 *@{
 */

/**
* @brief Area opening.
*
* Performs an area opeing on single-channel image. All connected components of src that have an area smaller than lambda are removed.
*
* @param   src   input array (single-channel).
* @param   dest  output array result of the opening of src using criterion lambda.
* @param   lambda thresold value for the area opening.
* @param   shape structuring element shape for the morphological operation. (only cv::MORPH_RECT, cv::MORPH_CROSS are supported)
*
*/
CV_EXPORTS_W void areaOpening(InputArray src, OutputArray dst, double lambda, cv::MorphShapes shape=cv::MORPH_RECT);

//! @}
} //morpho_attribute_filters
} //ximgproc
} //cv
#endif //__OPENCV_ATTRIBUTE_FILTERS_MORPHOLOGY_HPP__
