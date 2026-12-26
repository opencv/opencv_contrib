// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef PNP_USING_EIGEN_LIBRARY_PNPINPUT_H
#define PNP_USING_EIGEN_LIBRARY_PNPINPUT_H
#ifdef HAVE_EIGEN
#include "../Utils_Npnp/Definitions.h"
#include <memory>

namespace NPnP
{
  class PnpInput
  {

  public:
    std::vector<Eigen::Vector3d> points;
    std::vector<Eigen::Vector3d> lines;
    std::vector<double> weights;
    std::vector<int> indices;
    int indices_amount;
    int points_amount;

    PnpInput(std::vector<Eigen::Vector3d> a_points,
             std::vector<Eigen::Vector3d> a_lines, std::vector<double> a_weights,
             std::vector<int> a_indices, int a_indices_amount, int a_points_amount);

    static std::shared_ptr<PnpInput> init(std::vector<Eigen::Vector3d> points,
                                          std::vector<Eigen::Vector3d> lines,
                                          std::vector<double> weights,
                                          std::vector<int> indices);
  };
} // namespace NPnP
#endif
#endif // PNP_USING_EIGEN_LIBRARY_PNPINPUT_H
