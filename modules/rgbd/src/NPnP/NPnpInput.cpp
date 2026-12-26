// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "../precomp.hpp"

#ifdef HAVE_EIGEN
#include "NPnpInput.h"
namespace NPnP
{
    PnpInput::PnpInput(std::vector<Eigen::Vector3d> a_points,
                       std::vector<Eigen::Vector3d> a_lines,
                       std::vector<double> a_weights, std::vector<int> a_indices,
                       int a_indices_amount, int a_points_amount)
        : points(std::move(a_points)), lines(std::move(a_lines)),
          weights(std::move(a_weights)), indices(std::move(a_indices)),
          indices_amount(a_indices_amount), points_amount(a_points_amount) {}

    std::shared_ptr<PnpInput> PnpInput::init(std::vector<Eigen::Vector3d> a_points,
                                             std::vector<Eigen::Vector3d> a_lines,
                                             std::vector<double> a_weights,
                                             std::vector<int> a_indices)
    {
        return std::make_shared<PnpInput>(std::move(a_points), std::move(a_lines),
                                          std::move(a_weights), std::move(a_indices),
                                          a_indices.size(), a_points.size());
    }
} // namespace NPnP
#endif
