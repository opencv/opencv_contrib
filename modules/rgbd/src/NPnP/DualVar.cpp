// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "../precomp.hpp"

#ifdef HAVE_EIGEN
#include "DualVar.h"
#include "../Utils_Npnp/Definitions.h"
#include "NPnpProblemSolver.h"
#include <Eigen/Eigenvalues>
#include <memory>

namespace NPnP
{

    Eigen::Vector4d DualVar::extract_quaternions()
    {
        const double eps = 1E-3;
        auto q11 = y_vec[4];
        auto q12 = y_vec[5];
        auto q13 = y_vec[6];
        auto q14 = y_vec[7];
        auto q22 = y_vec[8];
        auto q23 = y_vec[9];
        auto q24 = y_vec[10];
        auto q33 = y_vec[11];
        auto q34 = y_vec[12];
        auto q44 = y_vec[13];
        double q1 = 1.0;
        double q2 = 0.0;
        double q3 = 0.0;
        double q4 = 0.0;

        if (q11 > eps)
        {
            q1 = std::sqrt(q11);
            q2 = q12 / q1;
            q3 = q13 / q1;
            q4 = q14 / q1;
        }
        else if (q22 > eps)
        {
            q1 = 0.0;
            q2 = std::sqrt(q22);
            q3 = q23 / q2;
            q4 = q24 / q2;
        }
        else if (q33 > eps)
        {
            q1 = 0.0;
            q2 = 0.0;
            q3 = std::sqrt(q33);
            q4 = q34 / q3;
        }
        else if (q44 > eps)
        {
            q1 = 0.0;
            q2 = 0.0;
            q3 = 0.0;
            q4 = 1.0;
        }
        Eigen::Vector4d quats(q1, q2, q3, q4);
        quats.normalize();
        return quats;
    }

    Eigen::Matrix4d DualVar::second_moments() const
    {
        Eigen::Matrix4d res;
        res << y_vec[4], y_vec[5], y_vec[6], y_vec[7],
            y_vec[5], y_vec[8], y_vec[9], y_vec[10],
            y_vec[6], y_vec[9], y_vec[11], y_vec[12],
            y_vec[7], y_vec[10], y_vec[12], y_vec[13];
        return res;
    }

    DualVar::DualVar(ColVector<Y_SIZE> a_y_vec, ColVector<NUM_CONSTRAINTS> a_zero_vars,
                     ColVector<A_ROWS> a_slack,
                     ColMatrix<M_MATRIX_DIM, M_MATRIX_DIM> a_matrix_15_15,
                     ColMatrix<M_MATRIX_DIM, M_MATRIX_DIM> a_matrix_15_15_inv,
                     ColVector<M_MATRIX_DIM * M_MATRIX_DIM> a_matrix_15_15_inv_vec,
                     Eigen::Array<double, M_MATRIX_DIM, 1> a_eigenvals,
                     const RowMatrix<NUM_CONSTRAINTS, Y_SIZE> &A_sub_rows)
        : y_vec(std::move(a_y_vec)), zero_vars(std::move(a_zero_vars)),
          slack(std::move(a_slack)), matrix_15_15(std::move(a_matrix_15_15)),
          matrix_15_15_inv(std::move(a_matrix_15_15_inv)),
          matrix_15_15_inv_vec(std::move(a_matrix_15_15_inv_vec)),
          eigenvals(std::move(a_eigenvals))
    {
        this->gradient_helper_vec = Eigen::VectorXd(A_ROWS);
        this->gradient_vec = Eigen::VectorXd(Y_SIZE);
        this->hessian_mat = Eigen::MatrixXd::Zero(Y_SIZE, Y_SIZE);
        this->equation_result = Eigen::VectorXd(Y_SIZE + NUM_CONSTRAINTS);
        this->res_vec_84 = Eigen::VectorXd::Zero(Y_SIZE + NUM_CONSTRAINTS);
        this->temp_vec_69 = Eigen::VectorXd::Zero(Y_SIZE);

        this->equation_mat =
            Eigen::MatrixXd::Zero(Y_SIZE + NUM_CONSTRAINTS, Y_SIZE + NUM_CONSTRAINTS);
        this->equation_mat.block(0, Y_SIZE, Y_SIZE, NUM_CONSTRAINTS) =
            A_sub_rows.transpose();
        this->equation_mat.block(Y_SIZE, 0, NUM_CONSTRAINTS, Y_SIZE) = A_sub_rows;
    }

    Eigen::VectorXd *DualVar::cone_barrier_gradient(const PnpProblemSolver &pnp)
    {
        gradient_helper_vec.block<NUM_CONSTRAINTS, 1>(0, 0).setZero();
        gradient_helper_vec.block<M_MATRIX_DIM * M_MATRIX_DIM, 1>(
            NUM_CONSTRAINTS, 0) = this->matrix_15_15_inv_vec;
        gradient_vec.noalias() = pnp.A_cols.transpose() * gradient_helper_vec;
        return &gradient_vec;
    }

    Eigen::MatrixXd *DualVar::cone_barrier_hessian(const PnpProblemSolver &pnp)
    {
        // Row (NUM_CONSTRAINTS + M_MATRIX_DIM * j + i) of A describes element (i, j) of the 15x15 matrix M(y).
        // The Hessian of -log(det(M(y))) is H(a, b) = tr(M^-1 * dM/dy_a * M^-1 * dM/dy_b). Every element of M
        // depends on one variable at most, so H is accumulated directly from pairs of elements.
        hessian_mat.setZero();
        for (int j1 = 0; j1 < M_MATRIX_DIM; j1++)
            for (int i1 = 0; i1 < M_MATRIX_DIM; i1++)
            {
                SparseRowMatrix::InnerIterator it1(
                    pnp.A_rows, NUM_CONSTRAINTS + M_MATRIX_DIM * j1 + i1);
                if (!it1)
                    continue;
                double *hessian_col = hessian_mat.col(it1.col()).data();
                for (int j2 = 0; j2 < M_MATRIX_DIM; j2++)
                {
                    const double scale = it1.value() * matrix_15_15_inv(i1, j2);
                    for (int i2 = 0; i2 < M_MATRIX_DIM; i2++)
                    {
                        SparseRowMatrix::InnerIterator it2(
                            pnp.A_rows, NUM_CONSTRAINTS + M_MATRIX_DIM * j2 + i2);
                        if (it2)
                            hessian_col[it2.col()] +=
                                scale * it2.value() * matrix_15_15_inv(i2, j1);
                    }
                }
            }
        return &hessian_mat;
    }

    std::shared_ptr<DualVar>
    DualVar::init(ColVector<Y_SIZE> y_vec, const SparseRowMatrix &A_mat_rows,
                  const RowMatrix<NUM_CONSTRAINTS, Y_SIZE> &A_sub_rows,
                  const SparseColMatrix &c_vec)
    {
        ColVector<A_ROWS> slack = (c_vec - A_mat_rows * y_vec).toDense();
        Eigen::Map<ColVector<NUM_CONSTRAINTS>> zero_part(slack.data(),
                                                         NUM_CONSTRAINTS);
        Eigen::Map<ColMatrix<M_MATRIX_DIM, M_MATRIX_DIM>> matrix_15_15(
            slack.data() + NUM_CONSTRAINTS, M_MATRIX_DIM, M_MATRIX_DIM);
        for (int i = 0; i < M_MATRIX_DIM; i++)
            matrix_15_15(i, i) += 0.00000001;
        auto matrix_15_15_inv = matrix_15_15.inverse().eval();
        Eigen::Map<ColVector<M_MATRIX_DIM * M_MATRIX_DIM>> matrix_15_15_inv_vec(
            matrix_15_15_inv.data(), M_MATRIX_DIM * M_MATRIX_DIM);
        auto eigenvals = matrix_15_15.selfadjointView<Eigen::Upper>().eigenvalues();

        return std::make_shared<DualVar>(std::move(y_vec), zero_part, slack,
                                         matrix_15_15, matrix_15_15_inv,
                                         matrix_15_15_inv_vec, eigenvals, A_sub_rows);
    }

    void DualVar::set_y_vec(ColVector<Y_SIZE> new_y_vec,
                            const SparseRowMatrix &A_mat_rows,
                            const SparseColMatrix &c_vec)
    {
        this->y_vec = std::move(new_y_vec);
        this->slack = (c_vec - A_mat_rows * y_vec).toDense();

        Eigen::Map<ColVector<NUM_CONSTRAINTS>> new_zero_vars(slack.data(),
                                                             NUM_CONSTRAINTS);
        Eigen::Map<ColMatrix<M_MATRIX_DIM, M_MATRIX_DIM>> new_matrix_15_15(
            slack.data() + NUM_CONSTRAINTS, M_MATRIX_DIM, M_MATRIX_DIM);
        for (int i = 0; i < M_MATRIX_DIM; i++)
        {
            new_matrix_15_15(i, i) += 0.00000001;
        }
        this->matrix_15_15 = new_matrix_15_15;
        this->zero_vars = new_zero_vars;
        this->matrix_15_15_inv = new_matrix_15_15.inverse();

        Eigen::Map<ColVector<M_MATRIX_DIM * M_MATRIX_DIM>> new_matrix_15_15_inv_vec(
            matrix_15_15_inv.data(), M_MATRIX_DIM * M_MATRIX_DIM);
        this->matrix_15_15_inv_vec = new_matrix_15_15_inv_vec;
        this->eigenvals = matrix_15_15.selfadjointView<Eigen::Upper>().eigenvalues();
    }
} // namespace NPnP
#endif
