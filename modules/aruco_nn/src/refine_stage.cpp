// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "stages.hpp"

#include <algorithm>
#include <cmath>

namespace cv {
namespace aruco_nn {
namespace detail {

void classicRefine(const Mat& gray, const std::vector<Box>& boxes,
                   aruco::ArucoDetector& detector, const NeuralDecoder& decoder,
                   const ArucoNNParams& params,
                   std::vector<uchar>& decoded, std::vector<uchar>& resolved,
                   std::vector<NeuralHit>& hits)
{
    if (!params.classicRefine || boxes.empty()) return;
    const double expand = params.classicRoiExpand;
    for (size_t i = 0; i < boxes.size(); ++i) {
        const Box& b = boxes[i];
        const int X1 = int(std::max(0.f, b.x1 - float(expand * (b.x2 - b.x1))));
        const int Y1 = int(std::max(0.f, b.y1 - float(expand * (b.y2 - b.y1))));
        const int X2 = int(std::min(float(gray.cols), b.x2 + float(expand * (b.x2 - b.x1))));
        const int Y2 = int(std::min(float(gray.rows), b.y2 + float(expand * (b.y2 - b.y1))));
        if (X2 - X1 < 8 || Y2 - Y1 < 8) continue;
        const Rect roi(X1, Y1, X2 - X1, Y2 - Y1);
        const Mat crop = gray(roi);
        const Point2f origin(float(roi.x), float(roi.y));
        std::vector<std::vector<Point2f>> corners;
        std::vector<int> ids, dictIdx;
        detector.detectMarkersMultiDict(crop, corners, ids, noArray(), dictIdx);

        for (size_t k : selectClassicCandidates(b, origin, corners, params.classicAssoc)) {
            NeuralHit h;
            h.id = ids[k];
            h.dictIndex = k < dictIdx.size() ? dictIdx[k] : 0;
            if (decoder.isAmbiguous(h.dictIndex, h.id)) continue;
            h.score = 0.f;
            h.src = 1;
            for (int j = 0; j < 4; ++j)
                h.quad[j] = corners[k][j] + origin;
            recordHit(h, i, boxes, decoded, hits);
            resolved[i] = params.skipResolvedProposals && resolvesProposal(b, h.quad, corners.size());
        }
    }
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv
