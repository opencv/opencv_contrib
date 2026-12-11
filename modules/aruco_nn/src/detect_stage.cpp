// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "stages.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cv {
namespace aruco_nn {
namespace detail {
namespace {

const char* const DET_NAMES[] = {
    "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32",
    "bbox_8", "bbox_16", "bbox_32"};

struct Span
{
    int a = 0, b = 0;
};

std::vector<Span> spans(int len, int n, float overlap)
{
    std::vector<Span> out;
    if (n <= 0) return out;
    const float step = float(len) / n;
    const float ext = step * (1.0f + overlap);
    for (int i = 0; i < n; ++i) {
        int a = std::max(0, int(std::lround((i + .5f) * step - ext / 2)));
        int b = std::min(len, int(std::lround((i + .5f) * step + ext / 2)));
        if (b - a >= 32) out.push_back({a, b});
    }
    return out;
}

float boxIou(const Box& a, const Box& b)
{
    const float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.f, x2 - x1), ih = std::max(0.f, y2 - y1);
    const float inter = iw * ih;
    const float aa = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    const float bb = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    return inter / (aa + bb - inter + 1e-9f);
}

std::vector<Box> nmsBoxes(std::vector<Box> boxes, float thr)
{
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
        return a.score > b.score;
    });
    std::vector<Box> out;
    for (const auto& b : boxes) {
        bool keep = true;
        for (const auto& o : out)
            if (boxIou(b, o) > thr) { keep = false; break; }
        if (keep) out.push_back(b);
    }
    return out;
}

void detectRegion(const Mat& bgr, int rx, int ry, int rw, int rh, int input,
                  float scoreThr, const std::vector<float>& level, int src,
                  float nmsThr, dnn::Net& net, std::vector<Box>& boxes)
{
    const Mat crop = bgr(Rect(rx, ry, rw, rh));
    const float scale = float(input) / std::max(rw, rh);
    const int tw = std::max(32, int(std::lround(rw * scale)));
    const int th = std::max(32, int(std::lround(rh * scale)));
    const int pw = (32 - tw % 32) % 32, ph = (32 - th % 32) % 32;
    Mat rs, padded;
    resize(crop, rs, Size(tw, th), 0, 0, INTER_AREA);
    copyMakeBorder(rs, padded, 0, ph, 0, pw, BORDER_CONSTANT, Scalar(0, 0, 0));

    const int strides[3] = {8, 16, 32};
    const float sx = float(rw) / tw, sy = float(rh) / th;
    Mat blob = dnn::blobFromImage(padded, 1.0, Size(padded.cols, padded.rows),
                                  Scalar(), false, false, CV_32F);
    net.setInput(blob);
    std::vector<Mat> outs;
    net.forward(outs, std::vector<String>(DET_NAMES, DET_NAMES + 9));

    for (int li = 0; li < 3; ++li) {
        const Mat& c = outs[li];
        const Mat& o = outs[3 + li];
        const Mat& b = outs[6 + li];
        const int gh = padded.rows / strides[li];
        const int gw = padded.cols / strides[li];
        const float* cp = c.ptr<float>(0);
        const float* op = o.ptr<float>(0);
        const float* bp = b.ptr<float>(0);
        const float gate = size_t(li) < level.size() ? level[li] : scoreThr;
        const int st = strides[li];
        for (int yy = 0; yy < gh; ++yy)
            for (int xx = 0; xx < gw; ++xx) {
                const int idx = yy * gw + xx;
                const float sc = cp[idx] * op[idx];
                if (sc < gate) continue;
                const float cx = bp[idx * 4 + 0] * st + xx * st;
                const float cy = bp[idx * 4 + 1] * st + yy * st;
                const float bw = std::exp(bp[idx * 4 + 2]) * st;
                const float bh = std::exp(bp[idx * 4 + 3]) * st;
                Box d;
                d.x1 = std::max(0.f, rx + (cx - bw / 2) * sx);
                d.y1 = std::max(0.f, ry + (cy - bh / 2) * sy);
                d.x2 = std::min(float(bgr.cols - 1), rx + (cx + bw / 2) * sx);
                d.y2 = std::min(float(bgr.rows - 1), ry + (cy + bh / 2) * sy);
                d.score = sc;
                d.src = src;
                if (d.x2 > d.x1 && d.y2 > d.y1) boxes.push_back(d);
            }
    }
    (void)nmsThr;
}

}  // namespace

void detectBoxes(const Mat& bgr, dnn::Net& net, const ArucoNNParams& params,
                 std::vector<Box>& boxes)
{
    boxes.clear();
    if (bgr.empty()) return;
    const int w = bgr.cols, h = bgr.rows;
    const long long area = (long long)w * h;
    const int fs = (params.smallMaxArea > 0 && area <= params.smallMaxArea)
                       ? params.smallFullSize : params.fullImageSize;
    if (fs > 0)
        detectRegion(bgr, 0, 0, w, h, fs, params.scoreThreshold,
                     params.levelThresholds, 0, params.nmsThreshold, net, boxes);
    if (params.extraImageSize > 0 &&
        (params.smallMaxArea <= 0 || area <= params.smallMaxArea))
        detectRegion(bgr, 0, 0, w, h, params.extraImageSize, params.scoreThreshold,
                     params.levelThresholds, 1, params.nmsThreshold, net, boxes);
    if (params.tileImageSize > 0) {
        const int nx = 4, ny = 2;
        const std::vector<Span> xs = spans(w, nx, params.tileOverlap);
        const std::vector<Span> ys = spans(h, ny, params.tileOverlap);
        for (const auto& sy : ys)
            for (const auto& sx : xs)
                detectRegion(bgr, sx.a, sy.a, sx.b - sx.a, sy.b - sy.a,
                             params.tileImageSize, params.tileScoreThreshold,
                             params.tileLevelThresholds, 2, params.nmsThreshold,
                             net, boxes);
    }
    boxes = nmsBoxes(boxes, params.nmsThreshold);
    // The reference pipeline always keeps proposals down to the lower of the
    // full/tile score thresholds, even when tiling is disabled.
    const float floorScore = std::min(params.scoreThreshold,
                                      params.tileScoreThreshold);
    boxes.erase(std::remove_if(boxes.begin(), boxes.end(),
                               [&](const Box& b) { return b.score < floorScore; }),
                boxes.end());
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv
