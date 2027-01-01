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
namespace {

// Pixel units in the input image. The largest detector canvas is 384x384.
constexpr int regionSize = 96;
constexpr int maxRegions = 16;
constexpr int cellSize = 64;     // keep one local maximum per cell
constexpr int minWidth = 10;     // scanline span in source pixels
constexpr int maxWidth = 50;

struct Seed
{
    int x = 0, y = 0, score = 0;
};

// Look for two dark edges enclosing texture on a scanline, then check for
// a similar pair above and below. A bright surround is more informative
// than a large absolute gradient in an underexposed frame.
void scanRow(const Mat& gray, int y, Seed* best)
{
    const uchar* p = gray.ptr<uchar>(y);
    for (int left = 2; left < gray.cols - minWidth; left += 2) {
        const int drop = p[left - 1] - p[left + 1];
        // Relax the minimum gradient for dark markers in underexposed images.
        const int threshold = std::min(42, 10 + p[left + 1] / 3);
        if (drop < threshold) continue;
        const int end = std::min(gray.cols - 2, left + maxWidth);
        int peak = 0;
        for (int right = left + 4; right <= end; right += 2) {
            peak = std::max(peak, int(p[right - 1]));
            const int rise = p[right + 1] - p[right - 1];
            const int width = right - left;
            if (rise < threshold || width < minWidth) continue;
            const int change = peak - std::max(p[left + 1], p[right - 1]);
            if (change < threshold) continue;

            const int x = left + width / 2;
            const int radius = std::min(width * 3 / 4, 31);
            int down = 0, up = 0, top = 0, bottom = 0;
            for (int t = std::max(1, y - radius); t < y - 2; ++t) {
                const int g = gray.ptr<uchar>(t - 1)[x] - gray.ptr<uchar>(t + 1)[x];
                if (g > down) { down = g; top = t; }
            }
            if (down < threshold) continue;
            const int last = std::min(gray.rows - 2, y + radius);
            for (int t = y + 3; t <= last; ++t) {
                const int g = gray.ptr<uchar>(t + 1)[x] - gray.ptr<uchar>(t - 1)[x];
                if (g > up) { up = g; bottom = t; }
            }
            const int height = bottom - top;
            if (up < threshold || height < 8 || 2 * height < width) continue;
            const int a = p[left + 1], b = p[right - 1];
            const int c = gray.ptr<uchar>(top + 1)[x], d = gray.ptr<uchar>(bottom - 1)[x];
            const int light = std::min({p[left - 1], p[right + 1],
                                        gray.ptr<uchar>(top - 1)[x], gray.ptr<uchar>(bottom + 1)[x]});
            const int contrast = light - std::max({a, b, c, d});
            if (contrast < threshold / 2) continue;
            const int edge = std::min({drop, rise, down, up, change});
            const int dark = (a + b + c + d) / 4;
            // Normalize edge strength by local brightness and cap the raw
            // gradient contribution so that one strong edge cannot dominate.
            const int score = (2 * contrast + edge) * 300 / (dark + light + 20) + std::min(105, edge);
            Seed& seed = best[x / cellSize];
            if (score > seed.score) seed = {x, y, score};
        }
    }
}

std::vector<Rect> selectRegions(const Mat& gray)
{
    if (gray.cols < 12 || gray.rows < 12) return {};
    const int cols = (gray.cols - 1) / cellSize + 1;
    const int rows = (gray.rows - 1) / cellSize + 1;
    std::vector<Seed> seeds(size_t(rows) * cols);
    // Each worker writes to a disjoint group of complete cell rows.
    parallel_for_(Range(0, rows), [&](const Range& range) {
        for (int r = range.start; r < range.end; ++r) {
            const int end = std::min(gray.rows, (r + 1) * cellSize);
            for (int y = r * cellSize + 2; y < end; y += 4)
                scanRow(gray, y, seeds.data() + size_t(r) * cols);
        }
    });
    seeds.erase(std::remove_if(seeds.begin(), seeds.end(),
                               [](const Seed& s) { return s.score == 0; }), seeds.end());
    std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.y == b.y ? a.x < b.x : a.y < b.y;
    });
    // Do not spend a second window on a seed near the center of an earlier crop.
    std::vector<Rect> regions;
    regions.reserve(maxRegions);
    for (const Seed& s : seeds) {
        bool covered = false;
        for (const Rect& r : regions) {
            const Rect inner(r.x + 16, r.y + 16, r.width - 32, r.height - 32);
            if (inner.contains(Point(s.x, s.y))) { covered = true; break; }
        }
        if (covered) continue;
        const Rect roi(s.x - regionSize / 2, s.y - regionSize / 2, regionSize, regionSize);
        regions.push_back(roi & Rect(Point(), gray.size()));
        if (regions.size() == maxRegions) break;
    }
    return regions;
}

// Only localize on the mosaic. Crops for corners and decoding must not see
// adjacent tiles or padding. Drop boxes touching a seam before remapping.
void propose(const Mat& bgr, const std::vector<Rect>& regions, dnn::Net& detector,
             const ArucoNNParams& params, std::vector<Box>& boxes)
{
    const int count = int(regions.size());
    if (!count) return;
    const int cols = cvCeil(std::sqrt(double(count)));
    const int rows = (count + cols - 1) / cols;
    Mat canvas(rows * regionSize, cols * regionSize, CV_8UC3, Scalar::all(128));
    for (int j = 0; j < count; ++j) {
        const Rect& r = regions[j];
        const Point origin(j % cols * regionSize, j / cols * regionSize);
        bgr(r).copyTo(canvas(Rect(origin, r.size())));
    }
    ArucoNNParams p = params;
    p.smallMaxArea = p.extraImageSize = p.tileImageSize = 0;
    p.fullImageSize = std::max(canvas.cols, canvas.rows);
    // Use the small-marker gates independently of the full image and tiles.
    // The stricter checks below apply even when the main border gate is off.
    p.scoreThreshold = 0.03f;
    p.levelThresholds = {0.07f, 0.1f, 0.1f};
    std::vector<Box> local;
    detectBoxes(canvas, detector, p, local);
    for (Box b : local) {
        const int col = int(b.x1) / regionSize, row = int(b.y1) / regionSize;
        const int index = row * cols + col;
        if (col < 0 || row < 0 || col >= cols || index >= count) continue;
        const Rect& r = regions[index];
        const float x = float(col * regionSize), y = float(row * regionSize);
        if (b.x1 < x + 2 || b.y1 < y + 2 || b.x2 > x + r.width - 2 || b.y2 > y + r.height - 2)
            continue;
        if (std::max(b.x2 - b.x1, b.y2 - b.y1) > regionSize - 12) continue;
        b.x1 += r.x - x;
        b.x2 += r.x - x;
        b.y1 += r.y - y;
        b.y2 += r.y - y;
        boxes.push_back(b);
    }
}

}  // namespace

void recoverSmallMarkers(const Mat& bgr, const Mat& gray, dnn::Net& detector, dnn::Net& corner,
                         aruco::ArucoDetector& classic, const NeuralDecoder& decoder,
                         const ArucoNNParams& params, bool multiDict, std::vector<NeuralHit>& kept,
                         std::vector<Box>& allBoxes, std::vector<uchar>& allDecoded)
{
    std::vector<Box> boxes;
    propose(bgr, selectRegions(gray), detector, params, boxes);
    if (boxes.empty()) return;
    std::vector<uchar> decoded(boxes.size(), 0), resolved(boxes.size(), 0);
    // Apply one grid check to either source of corners. A classic result
    // must agree with the codebook on dictionary, ID and canonical first corner.
    auto append = [&](const Quad& quad, size_t index, const NeuralHit* expected) {
        double perimeter = 0;
        for (int k = 0; k < 4; ++k)
            perimeter += norm(quad[k] - quad[(k + 1) % 4]);
        if (perimeter < 28 || perimeter > 256) return;
        NeuralHit h;
        if (!decoder.decodeSmall(gray, quad, params, multiDict, h)) return;
        if (expected) {
            if (h.dictIndex != expected->dictIndex || h.id != expected->id ||
                h.quad[0] != expected->quad[0])
                return;
            h = *expected;  // preserve the classic confidence and corner order
        }
        decoded[index] = 1;
        for (const NeuralHit& old : kept)
            if (iouQuad(h.quad, old.quad) > 0.25f) return;
        kept.push_back(h);
    };

    if (params.classicRefine) {
        std::vector<NeuralHit> classicHits;
        classicRefine(gray, boxes, classic, decoder, params, decoded, resolved, classicHits);
        std::fill(decoded.begin(), decoded.end(), uchar(0));
        for (const NeuralHit& h : classicHits)
            append(h.quad, h.proposal, &h);
        // A failed verification must not suppress the neural corner estimate.
        for (size_t i = 0; i < boxes.size(); ++i)
            if (!decoded[i]) resolved[i] = 0;
    }

    std::vector<Quad> quads;
    std::vector<int> indices;
    cornerQuads(bgr, boxes, resolved, corner, params, quads, indices);
    for (size_t i = 0; i < quads.size(); ++i)
        append(quads[i], indices[i], nullptr);

    allBoxes.insert(allBoxes.end(), boxes.begin(), boxes.end());
    allDecoded.insert(allDecoded.end(), decoded.begin(), decoded.end());
}

}  // namespace detail
}  // namespace aruco_nn
}  // namespace cv
