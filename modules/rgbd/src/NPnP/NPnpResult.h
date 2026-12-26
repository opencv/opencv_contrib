// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef PNP_SOLVER_PNPRESULT_H
#define PNP_SOLVER_PNPRESULT_H
#ifdef HAVE_EIGEN
#include "../Utils_Npnp/Definitions.h"
#include "NPnpObjective.h"
#include <memory>

namespace NPnP
{
  class PnpResult
  {
  public:
    Eigen::Vector4d quaternions;
    std::shared_ptr<PnpObjective> pnp_objective;

    PnpResult(Eigen::Vector4d quats, std::shared_ptr<PnpObjective> objective)
        : quaternions(std::move(quats)), pnp_objective(std::move(objective)) {}

    double cost();
    Eigen::Matrix3d rotation_matrix();
    Eigen::Vector3d translation_vector();
  };
} // namespace NPnP

#endif
#endif // PNP_SOLVER_PNPRESULT_H
