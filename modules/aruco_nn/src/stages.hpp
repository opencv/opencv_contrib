// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Internal interfaces of the aruco_nn pipeline stages.
#ifndef OPENCV_ARUCO_NN_STAGES_HPP
#define OPENCV_ARUCO_NN_STAGES_HPP

#include <algorithm>
#include <array>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include "opencv2/aruco_nn.hpp"

namespace cv {
namespace aruco_nn {
namespace detail {

using Quad = std::array<Point2f, 4>;

// Each output is read as a contiguous, interleaved row per prediction.
inline void checkOutput(const Mat& output, size_t rows, int width)
{
    CV_CheckTypeEQ(output.type(), CV_32FC1, "Expected float model output");
    CV_Assert(output.isContinuous() && output.total() == rows * width);
    CV_Assert(output.size[output.dims - 1] == width);
}

struct Box
{
    float x1 = 0.f, y1 = 0.f, x2 = 0.f, y2 = 0.f;
    float score = 0.f;
    int src = 0;  // 0 = main pass, 1 = extra pass, 2 = tile
};

struct NeuralHit
{
    Quad quad;
    int id = -1;
    int dictIndex = -1;
    int rot = 0;
    float score = 0.f;       // normalized Hamming
    float confidence = 0.f; // neural match or classic source proposal score
    int src = 0;             // 0 = neural decode, 1 = classicRefine
    size_t proposal = 0;     // index within the current pass
};

// Track successful proposals before duplicate removal. A classic hit may
// lie outside its proposal, or inside an unrelated overlapping proposal.
inline void recordHit(NeuralHit& hit, size_t index, const std::vector<Box>& boxes,
                      std::vector<uchar>& decoded, std::vector<NeuralHit>& hits)
{
    decoded[index] = 1;
    hit.proposal = index;
    if (hit.src == 1) hit.confidence = boxes[index].score;
    hits.push_back(hit);
}

inline std::vector<std::vector<Point2f>> rejectedBoxes(const std::vector<Box>& boxes,
                                                       const std::vector<uchar>& decoded, Size size)
{
    std::vector<std::vector<Point2f>> rejected;
    for (size_t i = 0; i < boxes.size(); ++i) {
        const Box& b = boxes[i];
        const bool border = b.x1 <= 2 || b.y1 <= 2 ||
                            b.x2 >= size.width - 3 || b.y2 >= size.height - 3;
        if (border || !decoded[i])
            rejected.push_back({{b.x1, b.y1}, {b.x2, b.y1}, {b.x2, b.y2}, {b.x1, b.y2}});
    }
    return rejected;
}

// Proposal stage: full pass (small/large route), optional low-contrast pass, optional tiles.
void detectBoxes(const Mat& bgr, dnn::Net& net, const ArucoNNParams& params,
                 std::vector<Box>& boxes);

// Rect excludes its right and bottom edges.
inline Rect cornerRoi(const Box& b, Size size)
{
    const float bw = b.x2 - b.x1, bh = b.y2 - b.y1;
    const int X1 = int(std::max(b.x1 - (0.2f * bw + .5f), 0.0f));
    const int Y1 = int(std::max(b.y1 - (0.2f * bh + .5f), 0.0f));
    const int X2 = int(std::min(b.x2 + (0.2f * bw + .5f), float(size.width)));
    const int Y2 = int(std::min(b.y2 + (0.2f * bh + .5f), float(size.height)));
    return Rect(X1, Y1, X2 - X1, Y2 - Y1);
}

// Corner stage: one 64x64 heatmap per box, blob/peak corners.
bool cornerQuads(const Mat& bgr, const std::vector<Box>& boxes, const std::vector<uchar>& resolved,
                 dnn::Net& net,
                 const ArucoNNParams& params, std::vector<Quad>& quads,
                 std::vector<int>& boxIndices);

// MD64 predicts four binary payload sizes. A thresholded ratio dictionary
// can merge distinct markers and must be handled by ArucoDetector instead.
inline bool supportsNeuralDictionary(const Dictionary& d)
{
    return d.dictEncoding == aruco::DICT_ENCODING_BINARY &&
           d.markerSize >= 4 && d.markerSize <= 7;
}

class NeuralDecoder
{
public:
    NeuralDecoder(const dnn::Net& decoderNet,
                  const std::vector<Dictionary>& dictionaries);
    bool isAmbiguous(int dictIndex, int id) const;
    bool decode(const Mat& gray, const Quad& quad, const ArucoNNParams& params,
                bool multiDict, NeuralHit& hit) const;
    // Strict grid verification for the opt-in high-resolution pass only.
    bool decodeSmall(const Mat& gray, const Quad& quad, const ArucoNNParams& params,
                     bool multiDict, NeuralHit& hit) const;

private:
    struct Impl;
    Ptr<Impl> impl_;
};

void recoverSmallMarkers(const Mat& bgr, const Mat& gray, dnn::Net& detector, dnn::Net& corner,
                         aruco::ArucoDetector& classic, const NeuralDecoder& decoder,
                         const ArucoNNParams& params, bool multiDict, std::vector<NeuralHit>& kept,
                         std::vector<Box>& allBoxes, std::vector<uchar>& allDecoded);

// Return all inside candidates, or the closest eligible outside candidate.
inline std::vector<size_t> selectClassicCandidates(const Box& b, const Point2f& origin,
        const std::vector<std::vector<Point2f>>& corners, float assoc)
{
    const Point2f c(b.x1 + (b.x2 - b.x1) / 2, b.y1 + (b.y2 - b.y1) / 2);
    std::vector<size_t> inside;
    size_t best = corners.size();
    double bestDistance = 0;
    for (size_t k = 0; k < corners.size(); ++k) {
        Point2f mc(0, 0);
        for (const auto& p : corners[k]) mc += p;
        mc *= 0.25f;
        mc += origin;
        if (mc.x >= b.x1 && mc.y >= b.y1 && mc.x <= b.x2 && mc.y <= b.y2) {
            inside.push_back(k);
        } else if (inside.empty()) {
            const float side = static_cast<float>(norm(corners[k][1] - corners[k][0]));
            const double d = norm(mc - c);
            if (d < assoc * side && (best == corners.size() || d < bestDistance)) {
                best = k;
                bestDistance = d;
            }
        }
    }
    if (inside.empty() && best != corners.size())
        inside.push_back(best);
    return inside;
}

// classicRefine: classic detector on each proposal ROI; appends classic hits.
void classicRefine(const Mat& gray, const std::vector<Box>& boxes,
                   aruco::ArucoDetector& detector, const NeuralDecoder& decoder,
                   const ArucoNNParams& params,
                   std::vector<uchar>& decoded, std::vector<uchar>& resolved,
                   std::vector<NeuralHit>& hits);

inline Rect2f quadBounds(const Quad& q)
{
    Point2f lo = q[0], hi = q[0];
    for (size_t k = 1; k < q.size(); ++k) {
        lo.x = std::min(lo.x, q[k].x);
        lo.y = std::min(lo.y, q[k].y);
        hi.x = std::max(hi.x, q[k].x);
        hi.y = std::max(hi.y, q[k].y);
    }
    return Rect2f(lo, hi);
}

// Skip neural inference only for an unambiguous classic detection covering
// most of the proposal. Keep the fallback for partial and crowded crops.
inline bool resolvesProposal(const Box& b, const Quad& q, size_t candidates)
{
    if (candidates != 1) return false;
    const Rect2f proposal(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    const Rect2f marker = quadBounds(q);
    const float intersection = (proposal & marker).area();
    return 3 * intersection > proposal.area() + marker.area(); // IoU > 0.5
}

float iouQuad(const Quad& a, const Quad& b);

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv

#endif
