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

static Quad orderQuad(const Quad& in)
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
    std::vector<int> correctionLimits;
    std::vector<std::vector<uchar>> ambiguousCodes;

    Impl(const dnn::Net& model, const std::vector<Dictionary>& dicts)
        : net(model), ambiguousCodes(dicts.size())
    {
        for (size_t di = 0; di < dicts.size(); ++di) {
            const Dictionary& d = dicts[di];
            correctionLimits.push_back(d.maxCorrectionBits);
            const int size = d.markerSize;
            if (!supportsNeuralDictionary(d)) continue;
            // A classic ROI can report just the first matching row. Flag
            // aliases within this dictionary, including rotational symmetry,
            // while building the codebook. Other IDs remain usable.
            auto& flags = ambiguousCodes[di];
            flags.resize(d.bytesList.rows, 0);
            std::map<Bits, int> seen;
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
                    const auto entry = seen.emplace(bits, id);
                    if (!entry.second)
                        flags[entry.first->second] = flags[id] = 1;
                    book.push_back({id, int(di), k, bits});
                    if (k != 3) rotate(marker, marker, ROTATE_90_CLOCKWISE);
                }
            }
        }
    }

    // Pool the two threshold images per codeword, not per grid. A tie between
    // different dictionaries, IDs or orientations has no unique solution.
    bool match(const Mat& gray64, const Quad& ordered, const std::array<int, 4>& order,
               const ArucoNNParams& params, bool multiDict, bool supplemental,
               NeuralHit& hit) const
    {
        Mat otsu, adaptive;
        prepareBitImages(gray64, params, otsu, adaptive);
        const Code* best = nullptr;
        int distance = 0, size = 0, trimEdge = -1;
        bool tied = false;
        for (int k = 0; k < 4; ++k) {
            const int s = SIZES[order[k]];
            // MD64 can rank even a clean, low-contrast 7x7 marker last.
            // At that rank only search longer codes with half the usual gate.
            const bool fallback = !supplemental && k == 3;
            if (fallback && s < 6) continue;
            const auto it = codes.find(s);
            if (it == codes.end()) continue;
            const Bits first = sampleBits(otsu, s);
            const Bits second = adaptive.empty() ? Bits() : sampleBits(adaptive, s);
            const Code* candidate = nullptr;
            int nearest = 0;
            bool ambiguous = false;
            for (const Code& code : it->second) {
                if (!multiDict && code.dict != 0) break;
                int d = Hamming()(first.data(), code.bits.data(), s);
                if (!adaptive.empty() && d > 0)
                    d = std::min(d, Hamming()(second.data(), code.bits.data(), s));
                if (!candidate || d < nearest) {
                    candidate = &code;
                    nearest = d;
                    ambiguous = false;
                } else if (d == nearest) {
                    ambiguous = true;
                    if (d == 0) break;
                }
            }
            if (!candidate) continue;
            if (fallback && float(nearest) / float(s * s) > 0.5f * params.decodeHammingGate)
                continue;
            // A spurious exact match on a 4x4 grid can mask the correct larger
            // grid. Check its structure before comparing sizes. Never break a
            // tie between codewords by their order in the dictionary.
            if (!supplemental && s == 4 && !ambiguous && (nearest == 0 || !params.exactBitsForSmall) &&
                !verifyGrid4x4(otsu, adaptive, candidate->bits.data(), nearest, ordered, false,
                               params.decodeBorderMin, &trimEdge))
                continue;

            const int diff = nearest * size * size - distance * s * s;
            if (!best || diff < 0) {
                best = candidate;
                distance = nearest;
                size = s;
                tied = ambiguous;
            } else if (diff == 0) {
                tied = true;
            }
        }
        if (!best || tied || distance > correctionLimits[best->dict]) return false;
        const float score = float(distance) / float(size * size);
        const float border = supplemental ? std::max(0.8f, params.decodeBorderMin) : params.decodeBorderMin;
        if (!(score <= params.decodeHammingGate) ||
            (params.exactBitsForSmall && size <= 5 && distance > 0) ||
            (size != 4 && !passesBorder(otsu, adaptive, size, border)))
            return false;
        if (supplemental && size == 4 &&
            !verifyGrid4x4(otsu, adaptive, best->bits.data(), distance, ordered, true, border))
            return false;

        hit.id = best->id;
        hit.dictIndex = best->dict;
        hit.rot = best->rot;
        hit.score = score;
        hit.confidence = 1.f - score;
        for (int k = 0; k < 4; ++k) hit.quad[k] = ordered[(k + hit.rot) % 4];
        if (size == 4 && trimEdge >= 0)
            trimGridEdge(hit.quad, (trimEdge + 4 - hit.rot) % 4);
        return true;
    }
};

NeuralDecoder::NeuralDecoder(const dnn::Net& decoderNet,
                             const std::vector<Dictionary>& dictionaries)
    : impl_(makePtr<Impl>(decoderNet, dictionaries))
{
}

bool NeuralDecoder::isAmbiguous(int dictIndex, int id) const
{
    const auto& flags = impl_->ambiguousCodes[dictIndex];
    return !flags.empty() && flags[id] != 0;
}

bool NeuralDecoder::decode(const Mat& gray, const Quad& quad,
                           const ArucoNNParams& params, bool multiDict,
                           NeuralHit& hit) const
{
    hit = NeuralHit();
    if (gray.empty()) return false;
    const Quad qo = orderQuad(quad);
    const Mat g64 = warpMarker(gray, qo);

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
    std::array<int, 4> order = {0, 1, 2, 3};
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return prob[a] > prob[b]; });

    return impl_->match(g64, qo, order, params, multiDict, false, hit);
}

// Tiny proposals use every configured grid without another MD64 inference.
bool NeuralDecoder::decodeSmall(const Mat& gray, const Quad& quad, const ArucoNNParams& params,
                                bool multiDict, NeuralHit& hit) const
{
    hit = NeuralHit();
    const Quad ordered = orderQuad(quad);
    const std::array<int, 4> order = {0, 1, 2, 3};
    return impl_->match(warpMarker(gray, ordered), ordered, order, params, multiDict, true, hit);
}

float iouQuad(const Quad& a, const Quad& b)
{
    const Rect2f ra = quadBounds(a), rb = quadBounds(b);
    const float inter = (ra & rb).area();
    const float uni = ra.area() + rb.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv
