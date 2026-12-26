// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#ifndef PNP_USING_EIGEN_LIBRARY_BARRIERMETHODSETTINGS_H
#define PNP_USING_EIGEN_LIBRARY_BARRIERMETHODSETTINGS_H
#ifdef HAVE_EIGEN
#include <memory>

namespace NPnP
{
    class BarrierMethodSettings
    {
    public:
        double epsilon;
        int binary_search_depth;
        int max_inner_iterations;
        double miu;

        BarrierMethodSettings(double a_epsilon, int a_binary_search_depth,
                              int a_max_inner_iterations, double a_miu)
            : epsilon(a_epsilon), binary_search_depth(a_binary_search_depth),
              max_inner_iterations(a_max_inner_iterations), miu(a_miu) {}

        static std::shared_ptr<BarrierMethodSettings>
        init(double epsilon = 4E-8, int binary_search_depth = 20,
             int max_inner_iterations = 20, double miu = 50)
        {
            return std::make_shared<BarrierMethodSettings>(
                epsilon, binary_search_depth, max_inner_iterations, miu);
        }
    };
} // namespace NPnP
#endif
#endif // PNP_USING_EIGEN_LIBRARY_BARRIERMETHODSETTINGS_H
