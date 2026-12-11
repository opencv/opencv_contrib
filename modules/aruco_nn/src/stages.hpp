// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Internal interfaces of the aruco_nn pipeline stages.
#ifndef OPENCV_ARUCO_NN_STAGES_HPP
#define OPENCV_ARUCO_NN_STAGES_HPP

#include <array>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include "opencv2/aruco_nn.hpp"

namespace cv {
namespace aruco_nn {
namespace detail {

using Quad = std::array<Point2f, 4>;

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
    int size = 0;
    int rot = 0;
    float score = 0.f;       // normalized Hamming
    float confidence = -1.f; // 1 - normalized Hamming
    int src = 0;             // 0 = neural decode, 1 = classicRefine
};

// Proposal stage: full pass (small/large route), optional low-contrast pass, optional tiles.
void detectBoxes(const Mat& bgr, dnn::Net& net, const ArucoNNParams& params,
                 std::vector<Box>& boxes);

// Corner stage: one 64x64 heatmap per box, blob/peak corners.
bool cornerQuads(const Mat& bgr, const std::vector<Box>& boxes, dnn::Net& net,
                 const ArucoNNParams& params, std::vector<Quad>& quads,
                 std::vector<int>& boxIndices);

// Decoder stage: closed-set codebook over the declared dictionaries.
class NeuralDecoder
{
public:
    NeuralDecoder(const String& decoderModel,
                  const std::vector<Dictionary>& dictionaries);
    bool decode(const Mat& gray, const Quad& quad, const ArucoNNParams& params,
                NeuralHit& hit) const;

private:
    struct Impl;
    Ptr<Impl> impl_;
};

// classicRefine: classic detector on each proposal ROI; appends classic hits.
void classicRefine(const Mat& gray, const std::vector<Box>& boxes,
                   aruco::ArucoDetector& detector, const ArucoNNParams& params,
                   std::vector<NeuralHit>& hits);

float iouQuad(const Quad& a, const Quad& b);

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv

#endif
