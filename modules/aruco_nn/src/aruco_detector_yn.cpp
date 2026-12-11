// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "stages.hpp"

#include <cmath>
#include <map>
#include <utility>
#include <vector>

namespace cv {
namespace aruco_nn {

ArucoNNParams::ArucoNNParams()
{
    scoreThreshold = 0.03f;
    levelThresholds = {0.1f, 0.3f, 0.3f};
    nmsThreshold = 0.45f;
    fullImageSize = 1280;
    smallFullSize = 960;
    smallMaxArea = 2000000;
    extraImageSize = 400;
    tileImageSize = 0;
    tileScoreThreshold = 0.01f;
    tileLevelThresholds = {0.05f, 0.1f, 0.1f};
    tileOverlap = 0.2f;
    cornerFastMinBoxes = 1;
    decodeHammingGate = 0.15f;
    decodeCrop = 32;
    decodeBorderMin = 0.f;
    decodeDual = true;
    exactBitsForSmall = true;
    classicRefine = true;
    classicRoiExpand = 0.25;
    classicAssoc = 0.35f;
}

namespace {

static void copyVector2Output(std::vector<std::vector<Point2f>>& vec,
                              OutputArrayOfArrays out)
{
    const size_t nvecs = vec.size();
    if (out.isMatVector()) {
        std::vector<Mat>& out_ = out.getMatVecRef();
        out_.resize(nvecs);
        for (size_t i = 0; i < nvecs; ++i)
            Mat(vec[i]).reshape(2, 1).convertTo(out_[i], CV_32F);
    } else if (out.isUMatVector()) {
        std::vector<UMat>& out_ = out.getUMatVecRef();
        out_.resize(nvecs);
        for (size_t i = 0; i < nvecs; ++i)
            Mat(vec[i]).reshape(2, 1).convertTo(out_[i], CV_32F);
    } else if (out.kind() == _OutputArray::STD_VECTOR_VECTOR &&
               out.type() == CV_32FC2) {
        std::vector<std::vector<Point2f>>& out_ = out.getVecVecRef<Point2f>();
        out_.resize(nvecs);
        for (size_t i = 0; i < nvecs; ++i) out_[i] = vec[i];
    } else {
        CV_Error(Error::StsBadArg, "unsupported output array type");
    }
}

class ArucoDetectorYNImpl CV_FINAL : public ArucoDetectorYN
{
public:
    ArucoDetectorYNImpl(const String& detectorModel, const String& cornerModel,
                        const String& decoderModel,
                        const std::vector<Dictionary>& dictionaries,
                        const ArucoNNParams& params)
        : detectorModel_(detectorModel),
          cornerModel_(cornerModel),
          decoderModel_(decoderModel),
          detNet_(dnn::readNetFromONNX(detectorModel)),
          cornerNet_(dnn::readNetFromONNX(cornerModel)),
          dictionaries_(dictionaries),
          params_(params)
    {
        CV_Assert(!dictionaries_.empty());
        CV_Assert(!params_.levelThresholds.empty());
        rebuildDecoders();
    }

    void detectMarkers(InputArray image, OutputArrayOfArrays corners,
                       OutputArray ids,
                       OutputArrayOfArrays rejectedImgPoints) CV_OVERRIDE
    {
        run(image, corners, ids, rejectedImgPoints, noArray(), false, noArray());
    }

    void detectMarkersMultiDict(InputArray image, OutputArrayOfArrays corners,
                                OutputArray ids,
                                OutputArrayOfArrays rejectedImgPoints,
                                OutputArray dictIndices) CV_OVERRIDE
    {
        run(image, corners, ids, rejectedImgPoints, dictIndices, true, noArray());
    }

    void detectMarkersWithConfidence(InputArray image, OutputArrayOfArrays corners,
                                     OutputArray ids, OutputArray markersConfidence,
                                     OutputArrayOfArrays rejectedImgPoints) CV_OVERRIDE
    {
        run(image, corners, ids, rejectedImgPoints, noArray(), false,
            markersConfidence);
    }

    std::vector<Dictionary> getDictionaries() const CV_OVERRIDE
    {
        return dictionaries_;
    }

    void setDictionaries(const std::vector<Dictionary>& dictionaries) CV_OVERRIDE
    {
        CV_Assert(!dictionaries.empty());
        dictionaries_ = dictionaries;
        rebuildDecoders();
    }

    const DetectorParameters& getDetectorParameters() const CV_OVERRIDE
    {
        return params_.detectorParams;
    }

    void setDetectorParameters(const DetectorParameters& detectorParameters) CV_OVERRIDE
    {
        params_.detectorParams = detectorParameters;
        rebuildClassicDetectors();
    }

    ArucoNNParams getParams() const CV_OVERRIDE { return params_; }

    void setParams(const ArucoNNParams& params) CV_OVERRIDE
    {
        CV_Assert(!params.levelThresholds.empty());
        params_ = params;
        rebuildClassicDetectors();
    }

private:
    void rebuildDecoders()
    {
        single_ = makePtr<detail::NeuralDecoder>(decoderModel_,
                                                 std::vector<Dictionary>{dictionaries_[0]});
        multi_ = makePtr<detail::NeuralDecoder>(decoderModel_, dictionaries_);
        rebuildClassicDetectors();
    }

    void rebuildClassicDetectors()
    {
        classicSingle_ = makePtr<aruco::ArucoDetector>(
            std::vector<Dictionary>{dictionaries_[0]}, params_.detectorParams);
        classicMulti_ = makePtr<aruco::ArucoDetector>(
            dictionaries_, params_.detectorParams);
    }

    void run(InputArray _image, OutputArrayOfArrays _corners, OutputArray _ids,
             OutputArrayOfArrays _rejected, OutputArray _dictIndices,
             bool multiDict, OutputArray _confidence)
    {
        Mat image = _image.getMat();
        if (image.empty()) {
            std::vector<std::vector<Point2f>> none;
            copyVector2Output(none, _corners);
            _ids.create(0, 1, CV_32S);
            if (_dictIndices.needed()) _dictIndices.create(0, 1, CV_32S);
            if (_confidence.needed()) _confidence.create(0, 1, CV_32F);
            if (_rejected.needed()) copyVector2Output(none, _rejected);
            return;
        }
        CV_Assert(image.depth() == CV_8U);
        CV_Assert(image.channels() == 1 || image.channels() == 3 ||
                  image.channels() == 4);
        Mat bgr;
        if (image.channels() == 1) cvtColor(image, bgr, COLOR_GRAY2BGR);
        else if (image.channels() == 4) cvtColor(image, bgr, COLOR_BGRA2BGR);
        else bgr = image;
        Mat gray;
        cvtColor(bgr, gray, COLOR_BGR2GRAY);

        std::vector<detail::Box> boxes;
        detail::detectBoxes(bgr, detNet_, params_, boxes);
        std::vector<detail::Quad> quads;
        std::vector<int> boxIndices;
        detail::cornerQuads(bgr, boxes, cornerNet_, params_, quads, boxIndices);

        const std::vector<Dictionary> subset = multiDict
            ? dictionaries_ : std::vector<Dictionary>{dictionaries_[0]};
        const Ptr<detail::NeuralDecoder>& decoder = multiDict ? multi_ : single_;

        std::vector<detail::NeuralHit> hits;
        for (size_t i = 0; i < quads.size(); ++i) {
            detail::NeuralHit h;
            if (decoder->decode(gray, quads[i], params_, h)) hits.push_back(h);
        }
        // same-id duplicates across proposal boxes: keep the better decode
        if (hits.size() > 1) {
            std::vector<bool> drop(hits.size(), false);
            for (size_t a = 0; a < hits.size(); ++a) {
                if (drop[a]) continue;
                for (size_t b = a + 1; b < hits.size(); ++b) {
                    if (drop[b] || hits[a].id != hits[b].id ||
                        hits[a].dictIndex != hits[b].dictIndex)
                        continue;
                    if (detail::iouQuad(hits[a].quad, hits[b].quad) > 0.2f) {
                        if (hits[b].score < hits[a].score) { drop[a] = true; break; }
                        drop[b] = true;
                    }
                }
            }
            std::vector<detail::NeuralHit> keep;
            for (size_t a = 0; a < hits.size(); ++a)
                if (!drop[a]) keep.push_back(hits[a]);
            hits.swap(keep);
        }
        if (params_.classicRefine)
            detail::classicRefine(gray, boxes,
                                  multiDict ? *classicMulti_ : *classicSingle_,
                                  params_, hits);

        std::vector<detail::NeuralHit> kept;
        auto isDup = [&](const detail::NeuralHit& h) {
            for (const auto& k : kept)
                if (k.id == h.id && k.dictIndex == h.dictIndex &&
                    detail::iouQuad(k.quad, h.quad) > 0.3f)
                    return true;
            return false;
        };
        for (const auto& h : hits)
            if (h.src == 1 && !isDup(h)) kept.push_back(h);
        for (const auto& h : hits)
            if (h.src == 0 && !isDup(h)) kept.push_back(h);

        std::vector<std::vector<Point2f>> cornerVec;
        std::vector<int> idVec, dictVec;
        std::vector<float> confVec;
        cornerVec.reserve(kept.size());
        for (const auto& h : kept) {
            cornerVec.emplace_back(h.quad.begin(), h.quad.end());
            idVec.push_back(h.id);
            dictVec.push_back(h.dictIndex);
            float conf = h.confidence;
            if (conf < 0.f) {
                Point2f c(0, 0);
                for (const auto& p : h.quad) c += p;
                c *= 0.25f;
                conf = 0.f;
                for (const auto& b : boxes)
                    if (c.x >= b.x1 && c.x <= b.x2 && c.y >= b.y1 &&
                        c.y <= b.y2) {
                        conf = b.score;
                        break;
                    }
            }
            confVec.push_back(conf);
        }
        copyVector2Output(cornerVec, _corners);
        Mat(idVec).copyTo(_ids);
        if (_dictIndices.needed()) Mat(dictVec).copyTo(_dictIndices);
        if (_confidence.needed()) Mat(confVec).copyTo(_confidence);

        if (_rejected.needed()) {
            std::vector<std::vector<Point2f>> rej;
            for (const auto& b : boxes) {
                const bool border = b.x1 <= 2 || b.y1 <= 2 ||
                                    b.x2 >= image.cols - 3 ||
                                    b.y2 >= image.rows - 3;
                bool used = false;
                for (const auto& h : kept) {
                    Point2f c(0, 0);
                    for (const auto& p : h.quad) c += p;
                    c *= 0.25f;
                    if (c.x >= b.x1 && c.x <= b.x2 && c.y >= b.y1 && c.y <= b.y2) {
                        used = true;
                        break;
                    }
                }
                if (border || !used)
                    rej.push_back({{b.x1, b.y1}, {b.x2, b.y1}, {b.x2, b.y2},
                                   {b.x1, b.y2}});
            }
            copyVector2Output(rej, _rejected);
        }
    }

    String detectorModel_, cornerModel_, decoderModel_;
    dnn::Net detNet_, cornerNet_;
    std::vector<Dictionary> dictionaries_;
    ArucoNNParams params_;
    Ptr<detail::NeuralDecoder> single_, multi_;
    Ptr<aruco::ArucoDetector> classicSingle_, classicMulti_;
};

}  // namespace

Ptr<aruco_nn::ArucoDetectorYN> aruco_nn::ArucoDetectorYN::create(
    const String& detectorModel, const String& cornerModel,
    const String& decoderModel, const Dictionary& dictionary,
    const ArucoNNParams& params)
{
    return create(detectorModel, cornerModel, decoderModel,
                  std::vector<Dictionary>{dictionary}, params);
}

Ptr<aruco_nn::ArucoDetectorYN> aruco_nn::ArucoDetectorYN::create(
    const String& detectorModel, const String& cornerModel,
    const String& decoderModel, const std::vector<Dictionary>& dictionaries,
    const ArucoNNParams& params)
{
#ifdef HAVE_OPENCV_DNN
    return makePtr<aruco_nn::ArucoDetectorYNImpl>(
        detectorModel, cornerModel, decoderModel, dictionaries, params);
#else
    CV_UNUSED(detectorModel); CV_UNUSED(cornerModel); CV_UNUSED(decoderModel);
    CV_UNUSED(dictionaries); CV_UNUSED(params);
    CV_Error(Error::StsNotImplemented,
             "cv::aruco_nn::ArucoDetectorYN requires enabled 'dnn' module.");
#endif
}

}  // namespace aruco_nn
}  // namespace cv
