// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include <math.h>
#include <vector>
#include <iostream>
#include <opencv2/ximgproc/morpho_attribute_filters.hpp>
#include "morpho_maxtree.hpp"

namespace cv {
namespace ximgproc {
namespace morpho_attribute_filters {
namespace {

    template< cv::MorphShapes shape, typename Tinout, typename ordering = std::less< Tinout > > class AreaFilterVisitor : public morpho_maxtree::MaxTreeVisitor< shape, Tinout, ordering >
    {
        double areaThreshold_;
        Tinout*  dataPtrOut_;
    public:
        using parent_class = morpho_maxtree::MaxTreeVisitor<shape, Tinout, ordering>;
        AreaFilterVisitor(size_t area_threshold, Tinout* dataPtrOut): parent_class(), areaThreshold_(area_threshold), dataPtrOut_(dataPtrOut) {}

        void visit(morpho_maxtree::MaxTree<shape,Tinout,ordering>& tree) override {
            const auto num_pixels = tree.sorted_indices_.size();

            if (num_pixels == 0) {return;}

            // Compute the area of each node in the max-tree
            // area[i] will hold the number of pixels in the connected component represented by node i
            // At start each node has area 1 (itself)
            std::vector<std::size_t> area(num_pixels, 1);

            // Then accumulate
            for (auto it = tree.sorted_indices_.begin(); it != tree.sorted_indices_.end(); ++it) {
                const auto idx = *it;
                const auto parent = tree.parent_[static_cast<std::size_t>(idx)];
                area[static_cast<size_t>(parent)] += area[static_cast<std::size_t>(idx)];
            }

            // pruning the tree based on area threshold
            const auto proot = tree.sorted_indices_[0];
            if (area[static_cast<size_t>(proot)] < areaThreshold_) {
                dataPtrOut_[static_cast<std::size_t>(proot)] = 0;
            }
            else {
                dataPtrOut_[static_cast<std::size_t>(proot)] = tree.dataPtrIn_[static_cast<std::size_t>(proot)];
            }

            // rebuild the output image based on the pruned tree
            for (const auto p : tree.sorted_indices_) {
            const auto q = tree.parent_[static_cast<std::size_t>(p)];

            if (tree.dataPtrIn_[static_cast<std::size_t>(p)] == tree.dataPtrIn_[static_cast<std::size_t>(q)]) { // P not canonical
                dataPtrOut_[static_cast<std::size_t>(p)] = dataPtrOut_[static_cast<std::size_t>(q)];
            } else if (area[static_cast<size_t>(p)] < areaThreshold_) {
                dataPtrOut_[static_cast<std::size_t>(p)] = dataPtrOut_[static_cast<std::size_t>(q)]; // fail criterion
            } else {
                dataPtrOut_[static_cast<std::size_t>(p)] = tree.dataPtrIn_[static_cast<std::size_t>(p)]; // sucess
            }
            }
        }
   };


    template <cv::MorphShapes shape,typename TInOut>
    void _areaOpeningDispatchShape(const TInOut* dataPtrIn , int nWidth, int nRow, double lambda, TInOut* dataPtrOut)
    {
        morpho_maxtree::MaxTree<shape, TInOut> maxtree(dataPtrIn, nWidth, nRow);
        AreaFilterVisitor<shape, TInOut> visitor(lambda, dataPtrOut);
        maxtree.accept(visitor);

    }

    template <typename TInOut>
    void _areaOpeningDispatchType(const Mat& inputpData, int nWidth, int nRow, double lambda, cv::MorphShapes shape, Mat& dstData)
    {
        const TInOut* dataPtrIn = (const TInOut*)inputpData.ptr(0);
        TInOut* dataPtrOut = (TInOut*)dstData.ptr(0);
        switch (shape)
        {
        case MORPH_RECT:
            _areaOpeningDispatchShape<MORPH_RECT, TInOut>(dataPtrIn, nWidth, nRow, lambda, dataPtrOut);
            break;
        case MORPH_CROSS:
            _areaOpeningDispatchShape<MORPH_CROSS, TInOut>(dataPtrIn, nWidth, nRow, lambda, dataPtrOut);
            break;
        default:
            CV_Error(Error::StsUnsupportedFormat, "areaOpening unsupported shape type");
            break;
        }
    }
} // namespace

CV_EXPORTS void areaOpening(InputArray src, OutputArray dst, double lambda, cv::MorphShapes shape)
{
    CV_INSTRUMENT_REGION();

    CV_Assert( shape == MORPH_RECT || shape == MORPH_CROSS );
    CV_Assert( lambda > 0 );

    Mat mat_src = src.getMat();
    CV_Assert(!mat_src.empty() && mat_src.channels() == 1);
    dst.create(src.size(), src.type());
    Mat mat_dst = dst.getMat();
    int type = mat_src.depth();
    CV_CheckType(type, type == CV_8UC1 || type == CV_8SC1 || type == CV_16SC1 || type == CV_16UC1 || type == CV_32SC1 || type == CV_32FC1, "Wrong input type for areaOpening");

    int rows = mat_src.rows;
    int cols = mat_src.cols;

    switch (mat_src.type())
    {
    case CV_8UC1:
        _areaOpeningDispatchType<uchar>(mat_src, cols, rows, lambda, shape, mat_dst);
        break;
    case CV_8SC1:
        _areaOpeningDispatchType<schar>(mat_src, cols, rows, lambda, shape, mat_dst);
        break;
    case CV_16UC1:
        _areaOpeningDispatchType<unsigned short>(mat_src, cols, rows, lambda, shape, mat_dst);
        break;
    case CV_16SC1:
        _areaOpeningDispatchType<short>(mat_src, cols, rows, lambda, shape, mat_dst);
        break;
    case CV_32SC1:
        _areaOpeningDispatchType<int>(mat_src, cols, rows, lambda, shape, mat_dst);
        break;
    case CV_32FC1:
        _areaOpeningDispatchType<float>(mat_src, cols, rows, lambda, shape, mat_dst);
        break;
    default:
        CV_Error(Error::StsUnsupportedFormat, "areaOpening unsupported image type");
        break;
    }
}
}
}
}
