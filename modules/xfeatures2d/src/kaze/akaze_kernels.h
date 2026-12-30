// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef __OPENCV_XFEATURES_2D_AKAZE_KERNELS_H__
#define __OPENCV_XFEATURES_2D_AKAZE_KERNELS_H__

namespace cv
{
namespace xfeatures2d
{

/// Input and output images of one evolution level, shared by all its row stripes
struct AKAZELevelJob
{
  Mat Lstart;          ///< image before the diffusion (unused when tsteps is empty)
  Mat Lt;              ///< image after the diffusion; with no tsteps it is an input: the smoothed image
  Mat Lx, Ly, Ldet;    ///< output first derivatives and detector response
  int sigma_size;      ///< scale of the derivatives
  float kcontrast;     ///< contrast factor
  int diffusivity;     ///< KAZE::DiffusivityType
  std::vector<float> tsteps;  ///< FED steps
  int border;          ///< width of the image border without keypoints
  float threshold;     ///< detector response threshold
  float gauss5[3];     ///< central, +-1 and +-2 taps of the 5x5 smoothing kernel
};

}
}

#endif
