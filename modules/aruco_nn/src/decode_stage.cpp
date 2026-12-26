// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "stages.hpp"
#include "decode_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace cv {
namespace aruco_nn {
namespace detail {
namespace {

const int SIZES[4] = {4, 5, 6, 7};

// Up to 7x7 cells, with the unused bits kept zero.
using Bits = std::array<uchar, 7>;

struct Code
{
    int id;
    int dict;
    int rot;
    Bits bits;
};

Bits sampleBits(const Mat& bw, int s)
{
    Bits bits = {};
    const double cell = double(bw.cols) / (s + 2);
    for (int r = 0; r < s; ++r)
        for (int c = 0; c < s; ++c) {
            const int y = int((r + 1.5) * cell), x = int((c + 1.5) * cell);
            if (bw.at<uchar>(y, x) > 127)
                bits[r] |= uchar(1 << c);
        }
    return bits;
}

}  // namespace

Quad orderQuad(const Quad& in)
{
    Quad q = in;
    Point2f c(0, 0);
    for (const auto& p : q) c += p;
    c *= 0.25f;
    std::array<int, 4> idx = {0, 1, 2, 3};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return std::atan2(q[a].y - c.y, q[a].x - c.x) <
               std::atan2(q[b].y - c.y, q[b].x - c.x);
    });
    Quad out;
    for (int k = 0; k < 4; ++k) out[k] = q[idx[k]];
    double area = 0;
    for (int i = 0; i < 4; ++i) {
        const auto a = out[i], b = out[(i + 1) % 4];
        area += double(a.x) * b.y - double(b.x) * a.y;
    }
    if (area < 0) std::reverse(out.begin(), out.end());
    return out;
}

struct NeuralDecoder::Impl
{
    dnn::Net net;
    std::map<int, std::vector<Code>> codes;

    Impl(const String& model, const std::vector<Dictionary>& dicts)
        : net(dnn::readNetFromONNX(model))
    {
        for (size_t di = 0; di < dicts.size(); ++di) {
            const Dictionary& d = dicts[di];
            const int size = d.markerSize;
            if (size < 4 || size > 7) continue;
            auto& book = codes[size];
            book.reserve(book.size() + size_t(d.bytesList.rows) * 4);
            for (int id = 0; id < d.bytesList.rows; ++id) {
                Mat marker = d.getMarkerBits(id);
                for (int k = 0; k < 4; ++k) {
                    Bits bits = {};
                    for (int r = 0; r < size; ++r)
                        for (int c = 0; c < size; ++c)
                            if (marker.at<float>(r, c) > 0.5f)
                                bits[r] |= uchar(1 << c);
                    book.push_back({id, int(di), k, bits});
                    if (k != 3) rotate(marker, marker, ROTATE_90_CLOCKWISE);
                }
            }
        }
    }
};

NeuralDecoder::NeuralDecoder(const String& decoderModel,
                             const std::vector<Dictionary>& dictionaries)
    : impl_(makePtr<Impl>(decoderModel, dictionaries))
{
}

bool NeuralDecoder::decode(const Mat& gray, const Quad& quad,
                           const ArucoNNParams& params, NeuralHit& hit) const
{
    hit = NeuralHit();
    if (gray.empty()) return false;
    const Quad qo = orderQuad(quad);
    Mat g64, H;
    std::vector<Point2f> src(qo.begin(), qo.end());
    std::vector<Point2f> dst = {{0, 0}, {63, 0}, {63, 63}, {0, 63}};
    H = getPerspectiveTransform(src, dst);
    warpPerspective(gray, g64, H, Size(64, 64), INTER_LINEAR, BORDER_REPLICATE);

    Mat blob = dnn::blobFromImage(g64, 1.0 / 255.0, Size(64, 64), Scalar(),
                                  false, false, CV_32F);
    impl_->net.setInput(blob);
    Mat sizeOut = impl_->net.forward("size");
    checkOutput(sizeOut, 1, 4);
    const float* logits = sizeOut.ptr<float>();
    float mx = -1e9f;
    for (int k = 0; k < 4; ++k) mx = std::max(mx, logits[k]);
    float prob[4], psum = 0.f;
    for (int k = 0; k < 4; ++k) {
        prob[k] = std::exp(logits[k] - mx);
        psum += prob[k];
    }
    for (int k = 0; k < 4; ++k) prob[k] /= psum;
    std::vector<int> order = {0, 1, 2, 3};
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return prob[a] > prob[b]; });

    int bestD[4];
    for (int k = 0; k < 4; ++k) bestD[k] = 1 << 20;
    Code bestCode[4] = {};
    auto tryArm = [&](const Mat& bw) {
        for (int k = 0; k < 3; ++k) {
            const int si = order[k];
            const int s = SIZES[si];
            const auto it = impl_->codes.find(s);
            if (bestD[si] == 0 || it == impl_->codes.end()) continue;
            const auto bits = sampleBits(bw, s);
            for (const auto& code : it->second) {
                const int d = Hamming()(bits.data(), code.bits.data(), s);
                if (d < bestD[si]) { bestD[si] = d; bestCode[si] = code; }
                if (d == 0) break;
            }
        }
    };
    Mat otsu, adaptive;
    prepareBitImages(g64, params, otsu, adaptive);
    tryArm(otsu);
    if (!adaptive.empty()) tryArm(adaptive);

    float bestAdj = 1e9f, bestScore = 1e9f;
    int chosenD = 0, chosenSize = 0;
    for (int k = 0; k < 3; ++k) {
        const int si = order[k];
        if (bestD[si] >= (1 << 20)) continue;
        const int s = SIZES[si];
        const float d = float(bestD[si]);
        const float score = d / float(s * s);
        if (score < bestAdj) {
            bestAdj = score;
            bestScore = score;
            chosenD = bestD[si];
            chosenSize = s;
            hit.id = bestCode[si].id;
            hit.dictIndex = bestCode[si].dict;
            hit.size = s;
            hit.rot = bestCode[si].rot;
        }
    }
    if (chosenSize == 0) return false;

    if (!passesBorder(otsu, adaptive, chosenSize, params.decodeBorderMin)) return false;
    const bool exactViolated = params.exactBitsForSmall && chosenSize <= 5 &&
                               chosenD > 0;
    hit.score = bestScore;
    hit.confidence = std::max(0.f, 1.f - bestScore);
    for (int k = 0; k < 4; ++k) hit.quad[k] = qo[(k + hit.rot) % 4];
    return bestScore <= params.decodeHammingGate && !exactViolated;
}

float iouQuad(const Quad& a, const Quad& b)
{
    Rect2f ra(a[0], a[1]), rb(b[0], b[1]);
    for (int k = 2; k < 4; ++k) {
        ra |= Rect2f(a[0], a[k]);
        rb |= Rect2f(b[0], b[k]);
    }
    const float inter = (ra & rb).area();
    const float uni = ra.area() + rb.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv
