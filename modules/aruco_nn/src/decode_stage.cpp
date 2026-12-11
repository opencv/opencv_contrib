// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "stages.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace cv {
namespace aruco_nn {
namespace detail {
namespace {

const int SIZES[4] = {4, 5, 6, 7};

struct Code
{
    int id = -1;
    int dict = -1;
    int rot = 0;
    std::vector<unsigned char> bits;
};

std::vector<unsigned char> rotate90(const std::vector<unsigned char>& a, int s)
{
    std::vector<unsigned char> o(a.size());
    for (int r = 0; r < s; ++r)
        for (int c = 0; c < s; ++c)
            o[c * s + (s - 1 - r)] = a[r * s + c];
    return o;
}

std::vector<unsigned char> sampleBits(const Mat& g, int s, int crop, bool otsu)
{
    Mat gray = g, bw;
    if (otsu) {
        GaussianBlur(gray, gray, Size(3, 3), 0);
        threshold(gray, bw, 0, 255, THRESH_BINARY + THRESH_OTSU);
    } else {
        adaptiveThreshold(gray, bw, 255, ADAPTIVE_THRESH_GAUSSIAN_C,
                          THRESH_BINARY, 31, 5);
    }
    std::vector<unsigned char> bits(s * s);
    const double cell = double(crop) / (s + 2);
    for (int r = 0; r < s; ++r)
        for (int c = 0; c < s; ++c) {
            const int y = int((r + 1.5) * cell), x = int((c + 1.5) * cell);
            bits[r * s + c] = bw.at<uchar>(y, x) > 127;
        }
    return bits;
}

int hamming(const std::vector<unsigned char>& a,
            const std::vector<unsigned char>& b)
{
    int d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}

float borderDarkRatio(const Mat& g, int s, int crop, bool otsu)
{
    Mat gray = g, bw;
    if (otsu) {
        GaussianBlur(gray, gray, Size(3, 3), 0);
        threshold(gray, bw, 0, 255, THRESH_BINARY + THRESH_OTSU);
    } else {
        adaptiveThreshold(gray, bw, 255, ADAPTIVE_THRESH_GAUSSIAN_C,
                          THRESH_BINARY, 31, 5);
    }
    const double cell = double(crop) / (s + 2);
    const int n = s + 2;
    int dark = 0, tot = 0;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            if (r != 0 && r != n - 1 && c != 0 && c != n - 1) continue;
            const int y = std::min(crop - 1, int((r + 0.5) * cell));
            const int x = std::min(crop - 1, int((c + 0.5) * cell));
            ++tot;
            if (bw.at<uchar>(y, x) <= 127) ++dark;
        }
    return tot ? float(dark) / float(tot) : 0.f;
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
            const int side = (size + 2) * 8;
            const double cell = side / double(size + 2);
            for (int id = 0; id < d.bytesList.rows; ++id) {
                Mat img;
                d.generateImageMarker(id, side, img, 1);
                std::vector<unsigned char> bits(size * size);
                for (int r = 0; r < size; ++r)
                    for (int c = 0; c < size; ++c)
                        bits[r * size + c] =
                            img.at<uchar>(int((r + 1.5) * cell),
                                          int((c + 1.5) * cell)) > 127;
                auto b = bits;
                for (int k = 0; k < 4; ++k) {
                    Code code;
                    code.id = id;
                    code.dict = int(di);
                    code.rot = k;
                    code.bits = b;
                    codes[size].push_back(std::move(code));
                    b = rotate90(b, size);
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

    const int crop = params.decodeCrop > 0 ? params.decodeCrop : 32;
    Mat g32;
    if (crop == 64) g32 = g64;
    else resize(g64, g32, Size(crop, crop), 0, 0, INTER_LINEAR);
    Mat g32s;
    if (params.decodeDual) resize(g64, g32s, Size(32, 32), 0, 0, INTER_LINEAR);

    Mat blob = dnn::blobFromImage(g64, 1.0 / 255.0, Size(64, 64), Scalar(),
                                  false, false, CV_32F);
    impl_->net.setInput(blob);
    Mat sizeOut = impl_->net.forward("size");
    if (sizeOut.total() != 4) return false;
    float mx = -1e9f;
    for (int k = 0; k < 4; ++k) mx = std::max(mx, sizeOut.at<float>(0, k));
    float prob[4], psum = 0.f;
    for (int k = 0; k < 4; ++k) {
        prob[k] = std::exp(sizeOut.at<float>(0, k) - mx);
        psum += prob[k];
    }
    for (int k = 0; k < 4; ++k) prob[k] /= psum;
    std::vector<int> order = {0, 1, 2, 3};
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return prob[a] > prob[b]; });

    int bestD[4];
    for (int k = 0; k < 4; ++k) bestD[k] = 1 << 20;
    Code bestCode[4];
    auto tryArm = [&](const Mat& g, int c, bool otsu) {
        for (int k = 0; k < 3; ++k) {
            const int si = order[k];
            const int s = SIZES[si];
            const auto it = impl_->codes.find(s);
            if (it == impl_->codes.end()) continue;
            const auto bits = sampleBits(g, s, c, otsu);
            for (const auto& code : it->second) {
                const int d = hamming(bits, code.bits);
                if (d < bestD[si]) { bestD[si] = d; bestCode[si] = code; }
            }
        }
    };
    if (params.decodeDual) {
        tryArm(g64, 64, true);
        tryArm(g32s, 32, false);
    } else {
        tryArm(g32, crop, true);
    }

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

    if (params.decodeBorderMin > 0.f) {
        const float b0 = borderDarkRatio(g64, chosenSize, 64, true);
        const float b1 = params.decodeDual
            ? borderDarkRatio(g32s, chosenSize, 32, false) : 1.f;
        if (std::max(b0, b1) < params.decodeBorderMin) return false;
    }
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
