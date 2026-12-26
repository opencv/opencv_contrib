// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef PNP_USING_EIGEN_LIBRARY_DEFINITIONS_H
#define PNP_USING_EIGEN_LIBRARY_DEFINITIONS_H
#ifdef HAVE_EIGEN
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Sparse>

namespace NPnP
{
    template <int ROWS>
    using ColVector = Eigen::Matrix<double, ROWS, 1, Eigen::ColMajor>;
    template <int COLS>
    using RowVector = Eigen::Matrix<double, 1, COLS, Eigen::RowMajor>;

    template <int ROWS, int COLS>
    using ColMatrix = Eigen::Matrix<double, ROWS, COLS, Eigen::ColMajor>;
    template <int ROWS, int COLS>
    using RowMatrix = Eigen::Matrix<double, ROWS, COLS, Eigen::RowMajor>;

    typedef Eigen::SparseMatrix<double, Eigen::RowMajor> SparseRowMatrix;
    typedef Eigen::SparseMatrix<double, Eigen::ColMajor> SparseColMatrix;

    enum
    {
        Y_SIZE = 69,
        NUM_CONSTRAINTS = 15,
        M_MATRIX_DIM = 15,
        A_ROWS = 240
    };
} // namespace NPnP
#endif
#endif // PNP_USING_EIGEN_LIBRARY_DEFINITIONS_H
