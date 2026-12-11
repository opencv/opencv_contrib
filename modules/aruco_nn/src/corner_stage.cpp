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

std::vector<Point2f> canonical(std::vector<Point2f> pts)
{
    Point2f c(0, 0);
    for (auto& p : pts) c += p;
    c *= 1.f / float(pts.size());
    std::array<int, 4> idx = {0, 1, 2, 3};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return std::atan2(pts[a].x - c.x, -(pts[a].y - c.y)) <
               std::atan2(pts[b].x - c.x, -(pts[b].y - c.y));
    });
    std::vector<Point2f> out;
    for (int k = 0; k < 4; ++k) out.push_back(pts[idx[k]]);
    return out;
}

std::vector<Point2f> decodeHeatmap(const Mat& hmIn)
{
    Mat hm = hmIn.clone();
    double mn, mx;
    minMaxLoc(hm, &mn, &mx);
    hm = (hm - mn) / (mx - mn + 1e-9);
    // Equivalent of the blob path: connected regions of the bright heatmap with
    // an area in [60, 90] px on the 64x64 grid, weighted by heat.
    Mat bin;
    threshold(hm, bin, 0.5, 255, THRESH_BINARY);
    bin.convertTo(bin, CV_8U);
    Mat labels, stats, cents;
    const int n = connectedComponentsWithStats(bin, labels, stats, cents, 8);
    struct Peak { double sum, x, y; };
    std::vector<Peak> peaks;
    for (int i = 1; i < n; ++i) {
        const int area = stats.at<int>(i, CC_STAT_AREA);
        if (area < 60 || area > 90) continue;
        double total = 0, sx = 0, sy = 0;
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x)
                if (labels.at<int>(y, x) == i) {
                    const double v = hm.at<float>(y, x);
                    total += v; sx += v * x; sy += v * y;
                }
        if (total <= 1e-9) continue;
        peaks.push_back({total, sx / (total * 63.0), sy / (total * 63.0)});
    }
    if (peaks.size() < 4) return {};
    std::sort(peaks.begin(), peaks.end(),
              [](const Peak& a, const Peak& b) { return a.sum > b.sum; });
    std::vector<Point2f> pts;
    for (int k = 0; k < 4; ++k) pts.emplace_back(float(peaks[k].x), float(peaks[k].y));
    return canonical(pts);
}

std::vector<Point2f> fastHeat(const Mat& hmIn, float thr, int nmsRad, int win)
{
    Mat h = hmIn.clone();
    double mn, mx;
    minMaxLoc(h, &mn, &mx);
    h = (h - mn) / (mx - mn + 1e-9);
    struct Peak { float v; int x, y; };
    std::vector<Peak> cand;
    for (int y = 2; y < 62; ++y)
        for (int x = 2; x < 62; ++x) {
            const float v = h.at<float>(y, x);
            if (v < thr) continue;
            bool isMax = true;
            for (int dy = -2; dy <= 2 && isMax; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (h.at<float>(y + dy, x + dx) > v + 1e-7f) {
                        isMax = false; break;
                    }
                }
            if (isMax) cand.push_back({v, x, y});
        }
    std::sort(cand.begin(), cand.end(),
              [](const Peak& a, const Peak& b) { return a.v > b.v; });
    std::vector<Peak> sel;
    for (const auto& pk : cand) {
        bool ok = true;
        for (const auto& q : sel) {
            const int dx = pk.x - q.x, dy = pk.y - q.y;
            if (dx * dx + dy * dy < nmsRad * nmsRad) { ok = false; break; }
        }
        if (!ok) continue;
        sel.push_back(pk);
        if (sel.size() == 4) break;
    }
    if (sel.size() < 4) return {};
    std::vector<Point2f> pts;
    for (const auto& pk : sel) {
        double total = 0, sx = 0, sy = 0;
        for (int y = std::max(0, pk.y - win); y <= std::min(63, pk.y + win); ++y)
            for (int x = std::max(0, pk.x - win); x <= std::min(63, pk.x + win); ++x) {
                double w = double(h.at<float>(y, x));
                w *= w;
                total += w; sx += w * x; sy += w * y;
            }
        if (total <= 1e-9) return {};
        pts.emplace_back(float(sx / (total * 63.0)), float(sy / (total * 63.0)));
    }
    double cx = 0, cy = 0;
    for (auto& q : pts) { cx += q.x; cy += q.y; }
    cx /= 4; cy /= 4;
    std::array<int, 4> idx = {0, 1, 2, 3};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return std::atan2(pts[a].x - cx, pts[a].y - cy) <
               std::atan2(pts[b].x - cx, pts[b].y - cy);
    });
    std::vector<Point2f> out;
    for (int k = 0; k < 4; ++k) out.push_back(pts[idx[k]]);
    return out;
}

struct Prep
{
    Mat f;
    int x1 = 0, y1 = 0, w = 0, h = 0;
    int boxIndex = -1;
};

}  // namespace

bool cornerQuads(const Mat& bgr, const std::vector<Box>& boxes, dnn::Net& net,
                 const ArucoNNParams& params, std::vector<Quad>& quads,
                 std::vector<int>& boxIndices)
{
    quads.clear();
    boxIndices.clear();
    if (bgr.empty() || boxes.empty()) return false;

    std::vector<Prep> preps;
    preps.reserve(boxes.size());
    for (size_t bi = 0; bi < boxes.size(); ++bi) {
        const Box& b = boxes[bi];
        const float bw = b.x2 - b.x1, bh = b.y2 - b.y1;
        const int X1 = int(std::max(b.x1 - (0.2f * bw + .5f), 0.0f));
        const int Y1 = int(std::max(b.y1 - (0.2f * bh + .5f), 0.0f));
        const int X2 = int(std::min(b.x2 + (0.2f * bw + .5f), float(bgr.cols - 1)));
        const int Y2 = int(std::min(b.y2 + (0.2f * bh + .5f), float(bgr.rows - 1)));
        if (X2 - X1 < 4 || Y2 - Y1 < 4) continue;
        Mat crop;
        resize(bgr(Rect(X1, Y1, X2 - X1, Y2 - Y1)), crop, Size(64, 64), 0, 0,
               INTER_AREA);
        Mat f;
        crop.convertTo(f, CV_32FC3);
        double mn, mx;
        minMaxLoc(f.reshape(1), &mn, &mx);
        f = (f - mn) / (mx - mn + 1e-9);
        preps.push_back({f, X1, Y1, X2 - X1, Y2 - Y1, int(bi)});
    }
    if (preps.empty()) return false;

    const bool useFast = params.cornerFastMinBoxes > 0 &&
                         int(boxes.size()) >= params.cornerFastMinBoxes;
    const std::vector<String> names = {"hm"};
    const size_t kBatch = 16;
    for (size_t off = 0; off < preps.size(); off += kBatch) {
        const size_t n = std::min(kBatch, preps.size() - off);
        std::vector<Mat> fs;
        fs.reserve(n);
        for (size_t i = 0; i < n; ++i) fs.push_back(preps[off + i].f);
        Mat blob = dnn::blobFromImages(fs, 1.0, Size(64, 64), Scalar(), false,
                                       false, CV_32F);
        net.setInput(blob);
        std::vector<Mat> outs;
        net.forward(outs, names);
        for (size_t i = 0; i < n; ++i) {
            Mat hm(64, 64, CV_32F, outs[0].ptr<float>(int(i)));
            auto cs = useFast ? fastHeat(hm, 0.30f, 8, 3) : decodeHeatmap(hm);
            if (cs.size() != 4) continue;
            const Prep& p = preps[off + i];
            Quad q;
            for (int k = 0; k < 4; ++k)
                q[k] = Point2f(p.x1 + cs[k].x * p.w, p.y1 + cs[k].y * p.h);
            quads.push_back(q);
            boxIndices.push_back(p.boxIndex);
        }
    }
    return !quads.empty();
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv
