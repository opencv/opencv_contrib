// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level
// directory of this distribution and at http://opencv.org/license.html.
//
#ifndef __OPENCV_MORPHO_MAXTREE_HPP__
#define __OPENCV_MORPHO_MAXTREE_HPP__

#include "precomp.hpp"
#include <math.h>
#include <vector>

namespace cv {
namespace ximgproc {
namespace morpho_maxtree {
/**
 * @addtogroup max_tree_group Max Tree facilities
 * @ingroup ximgproc_connected_operators_morphology
 *@{
 */

template <cv::MorphShapes> struct connectivity_traits {
  static_assert(false,
                "Traits must be defined for each cv::MorphShapes shapes");
};

template <> struct connectivity_traits<MorphShapes::MORPH_RECT> {
  static const ptrdiff_t connectivity = 8;
  static constexpr std::array<ptrdiff_t, 8> dx_no_center = {
      -1, -1, -1, 0, 0, 1, +1, +1,
  };
  static constexpr std::array<ptrdiff_t, 8> dy_no_center = {
      -1, 0, 1, -1, +1, -1, 0, +1,
  };
};

template <> struct connectivity_traits<MorphShapes::MORPH_CROSS> {
  static const ptrdiff_t connectivity = 4;
  static constexpr std::array<ptrdiff_t, 4> dx_no_center = {
      -1, 0, 1, 0,
  };
  static constexpr std::array<ptrdiff_t, 4> dy_no_center = {
      0, -1, 0, 1,
  };
};

//! @brief MaxTree class for morphological operations
template <cv::MorphShapes shape, typename Tinout,
          typename ordering = std::less<Tinout>>
class MaxTree;

//! @brief MaxTreeVisitor base class for morphological operations
template <cv::MorphShapes shape, typename Tinout,
          typename ordering = std::less<Tinout>>
class MaxTreeVisitor {
public:
  virtual void visit(MaxTree<shape, Tinout, ordering> &tree) = 0;
  virtual ~MaxTreeVisitor() = default;

  MaxTreeVisitor() = default;
  MaxTreeVisitor(const MaxTreeVisitor &rhs) = delete;
  MaxTreeVisitor &operator=(const MaxTreeVisitor &rhs) = delete;
  MaxTreeVisitor(MaxTreeVisitor &&other) noexcept = default;
  MaxTreeVisitor &operator=(MaxTreeVisitor &&other) noexcept = default;
};

// union-find with path compression but non recursive implementation to avoid
// stack overflow for large images
CV_ALWAYS_INLINE std::ptrdiff_t findRoot(std::vector<std::ptrdiff_t> &parent,
                                         std::ptrdiff_t i) {
  std::ptrdiff_t root = i;

  // Step 1: Find the actual root of the set
  while (root != parent[static_cast<std::size_t>(root)]) {
    root = parent[static_cast<std::size_t>(root)];
  }

  // Step 2: Iterative Path Compression
  // Update all nodes along the path to point directly to the root
  std::ptrdiff_t curr = i;
  while (curr != root) {
    std::ptrdiff_t next = parent[static_cast<std::size_t>(curr)];
    parent[static_cast<std::size_t>(curr)] = root;
    curr = next;
  }

  return root;
}

template <cv::MorphShapes shape, typename Tinout, typename ordering>
class MaxTree {
public:
  std::vector<std::ptrdiff_t> parent_;
  std::vector<std::ptrdiff_t> sorted_indices_;
  const Tinout *dataPtrIn_;

  MaxTree(const Tinout *dataPtrIn, int nWidth, int nRow,
          ordering order = ordering())
      : parent_(), sorted_indices_(), dataPtrIn_(dataPtrIn) {
    build(dataPtrIn_, nWidth, nRow, order);
  }

  MaxTree(const MaxTree &rhs) = delete;
  MaxTree &operator=(const MaxTree &rhs) = delete;
  MaxTree(MaxTree &&other) noexcept = default;
  MaxTree &operator=(MaxTree &&other) noexcept = default;

  virtual ~MaxTree() = default;

  void accept(MaxTreeVisitor<shape, Tinout, ordering> &visitor) {
    visitor.visit(*this);
  }

private:
  void build(const Tinout *dataPtrIn, int nWidth, int nRow, ordering order) {
    // Build the max-tree structure using union-find with path compression and
    // union by rank optimization see implementations details in \cite
    // carlinet2013fair
    const auto numpixels = nWidth * nRow;
    if (numpixels == 0) {
      return;
    }
    parent_.resize(numpixels);
    std::fill(parent_.begin(), parent_.end(), -1);

    sorted_indices_.resize(numpixels);
    std::iota(sorted_indices_.begin(), sorted_indices_.end(), 0);

    // Sort indices based on pixel values in descending order
    // FIXME provide counting sort for integer types for better performance
    std::sort(sorted_indices_.begin(), sorted_indices_.end(),
              [&](std::ptrdiff_t offset1, std::ptrdiff_t offset2) {
                return order(dataPtrIn[offset1],
                             dataPtrIn[offset2]); // Sort by pixel value
              });

    constexpr auto dx = connectivity_traits<shape>::dx_no_center;
    constexpr auto dy = connectivity_traits<shape>::dy_no_center;
    constexpr auto connectivity = connectivity_traits<shape>::connectivity;

    { // make set and union
      std::vector<std::ptrdiff_t> zpar(numpixels);
      std::vector<std::ptrdiff_t> rank(numpixels);
      std::vector<std::ptrdiff_t> repr(numpixels);

      for (auto it = sorted_indices_.rbegin(); it != sorted_indices_.rend();
           ++it) {
        const auto p = *it;
        // make set
        parent_[static_cast<std::size_t>(p)] = p;
        zpar[static_cast<std::size_t>(p)] = p;
        rank[static_cast<std::size_t>(p)] = 0;
        repr[static_cast<std::size_t>(p)] = p;

        std::ptrdiff_t x = p % nWidth;
        std::ptrdiff_t y = p / nWidth;

        auto zp = p;
        for (std::ptrdiff_t i = 0; i < connectivity; ++i) {
          std::ptrdiff_t nx = x + dx[i];
          std::ptrdiff_t ny = y + dy[i];
          if (nx < 0 || nx >= nWidth || ny < 0 || ny >= nRow) {
            continue;
          }
          std::ptrdiff_t n = ny * nWidth + nx;
          if (parent_[static_cast<std::size_t>(n)] == -1) {
            continue;
          }
          auto zn = findRoot(zpar, n);
          if (zn != zp) { // make union
            parent_[static_cast<std::size_t>(
                repr[static_cast<std::size_t>(zn)])] = p;
            if (rank[static_cast<std::size_t>(zp)] <
                rank[static_cast<std::size_t>(zn)]) {
              std::swap(zp, zn);
            }
            zpar[static_cast<std::size_t>(zn)] = zp;
            repr[static_cast<std::size_t>(zp)] = p;
            if (rank[static_cast<std::size_t>(zp)] ==
                rank[static_cast<std::size_t>(zn)]) {
              rank[static_cast<std::size_t>(zp)] += 1;
            }
          }
        }
      }
    } // end make set and union
    { // canonize

      for (auto off : sorted_indices_) {
        std::ptrdiff_t q = parent_[static_cast<std::size_t>(off)];
        if (dataPtrIn[static_cast<std::size_t>(q)] ==
            dataPtrIn[parent_[static_cast<std::size_t>(q)]]) {
          parent_[static_cast<std::size_t>(off)] =
              parent_[static_cast<std::size_t>(q)];
        }
      }
    } // end canonize
  } // end build
};

//! @}
} // namespace morpho_maxtree
} // namespace ximgproc
} // namespace cv
#endif //__OPENCV_MORPHO_MAXTREE_HPP__