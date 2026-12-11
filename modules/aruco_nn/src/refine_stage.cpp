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
                   aruco::ArucoDetector& detector, const ArucoNNParams& params,
                   std::vector<NeuralHit>& hits)
{
    if (!params.classicRefine || boxes.empty()) return;
    const double expand = params.classicRoiExpand;
    for (const auto& b : boxes) {
        const int X1 = int(std::max(0.f, b.x1 - float(expand * (b.x2 - b.x1))));
        const int Y1 = int(std::max(0.f, b.y1 - float(expand * (b.y2 - b.y1))));
        const int X2 = int(std::min(float(gray.cols), b.x2 + float(expand * (b.x2 - b.x1))));
        const int Y2 = int(std::min(float(gray.rows), b.y2 + float(expand * (b.y2 - b.y1))));
        if (X2 - X1 < 8 || Y2 - Y1 < 8) continue;
        const Rect roi(X1, Y1, X2 - X1, Y2 - Y1);
        const Mat crop = gray(roi);
        const Point2f c(b.x1 + (b.x2 - b.x1) / 2 - X1, b.y1 + (b.y2 - b.y1) / 2 - Y1);
        std::vector<std::vector<Point2f>> corners;
        std::vector<int> ids, dictIdx;
        detector.detectMarkersMultiDict(crop, corners, ids, noArray(), dictIdx);

        std::vector<NeuralHit> inside, near;
        for (size_t k = 0; k < ids.size(); ++k) {
            Point2f mc(0, 0);
            for (const auto& p : corners[k]) mc += p;
            mc *= 0.25f;
            const float side = static_cast<float>(norm(corners[k][1] - corners[k][0]));
            NeuralHit h;
            h.id = ids[k];
            h.dictIndex = k < dictIdx.size() ? dictIdx[k] : 0;
            h.size = detector.getDictionaries()[h.dictIndex].markerSize;
            h.score = 0.f;
            h.confidence = -1.f;
            h.src = 1;
            for (int j = 0; j < 4; ++j)
                h.quad[j] = corners[k][j] + Point2f(float(roi.x), float(roi.y));
            if (mc.x >= 0 && mc.y >= 0 && mc.x <= float(b.x2 - b.x1) &&
                mc.y <= float(b.y2 - b.y1))
                inside.push_back(h);
            else if (norm(mc - c) < params.classicAssoc * side)
                near.push_back(h);
        }
        if (!inside.empty()) {
            hits.insert(hits.end(), inside.begin(), inside.end());
        } else if (!near.empty()) {
            float bd = 1e9f;
            size_t best = 0;
            for (size_t k = 0; k < near.size(); ++k) {
                Point2f mc(0, 0);
                for (const auto& p : near[k].quad) mc += p;
                mc *= 0.25f;
                const float d = static_cast<float>(norm(mc - c));
                if (d < bd) { bd = d; best = k; }
            }
            hits.push_back(near[best]);
        }
    }
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv
