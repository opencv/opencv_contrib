// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef PNP_USING_EIGEN_LIBRARY_PNPOBJECTIVE_H
#define PNP_USING_EIGEN_LIBRARY_PNPOBJECTIVE_H
#ifdef HAVE_EIGEN
#include "../Utils_Npnp/Definitions.h"
#include "NPnpInput.h"
#include <Eigen/Core>
#include <memory>

namespace NPnP
{
    class PnpObjective
    {
    public:
        RowMatrix<9, 9> M;
        RowMatrix<3, 9> T;
        RowVector<Y_SIZE> b;
        double sum_weights;

        static std::shared_ptr<PnpObjective> init(std::shared_ptr<PnpInput> input);

        static void set_C(ColMatrix<3, 9> &C, Eigen::Vector3d point);
    };
} // namespace NPnP

#endif
#endif // PNP_USING_EIGEN_LIBRARY_PNPOBJECTIVE_H
