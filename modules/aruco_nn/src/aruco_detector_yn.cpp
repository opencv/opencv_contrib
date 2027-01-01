// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "resolve.hpp"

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
    skipResolvedProposals = false;
    classicRoiExpand = 0.25;
    classicAssoc = 0.35f;
    recoverSmallMarkers = false;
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

// Dictionary copies share bytesList by default. Keep the classic detector
// and the precomputed neural codebook on the same snapshot.
static std::vector<Dictionary> copyDictionaries(std::vector<Dictionary> dictionaries)
{
    for (Dictionary& d : dictionaries)
        d.bytesList = d.bytesList.clone();
    return dictionaries;
}

class ArucoDetectorYNImpl CV_FINAL : public ArucoDetectorYN
{
public:
    ArucoDetectorYNImpl(const String& detectorModel, const String& cornerModel,
                        const String& decoderModel,
                        const std::vector<Dictionary>& dictionaries,
                        const ArucoNNParams& params)
        : detNet_(dnn::readNetFromONNX(detectorModel)),
          cornerNet_(dnn::readNetFromONNX(cornerModel)),
          decoderNet_(dnn::readNetFromONNX(decoderModel)),
          params_(params)
    {
        CV_Assert(!params_.levelThresholds.empty());
        setDictionaries(dictionaries);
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
        return copyDictionaries(dictionaries_);
    }

    void setDictionaries(const std::vector<Dictionary>& dictionaries) CV_OVERRIDE
    {
        CV_Assert(!dictionaries.empty());
        // Build the new codebook before replacing the working configuration.
        std::vector<Dictionary> snapshot = copyDictionaries(dictionaries);
        Ptr<detail::NeuralDecoder> decoder = makePtr<detail::NeuralDecoder>(decoderNet_, snapshot);
        dictionaries_.swap(snapshot);
        decoder_ = decoder;
        rebuildClassicDetectors();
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
    void rebuildClassicDetectors()
    {
        classicSingle_ = makePtr<aruco::ArucoDetector>(
            std::vector<Dictionary>{dictionaries_[0]}, params_.detectorParams);
        classicMulti_ = dictionaries_.size() == 1 ? classicSingle_ :
            makePtr<aruco::ArucoDetector>(dictionaries_, params_.detectorParams);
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
        const size_t active = multiDict ? dictionaries_.size() : 1;
        const size_t supported = std::count_if(dictionaries_.begin(), dictionaries_.begin() + active,
                                               detail::supportsNeuralDictionary);
        if (!params_.classicRefine && supported != active)
            CV_Error(Error::StsBadArg, "Non-binary dictionaries and grids outside 4x4 to 7x7 require classicRefine");
        Mat bgr;
        if (image.channels() == 1) cvtColor(image, bgr, COLOR_GRAY2BGR);
        else if (image.channels() == 4) cvtColor(image, bgr, COLOR_BGRA2BGR);
        else bgr = image;
        std::vector<detail::Box> boxes;
        detail::detectBoxes(bgr, detNet_, params_, boxes);
        Mat gray;
        if (image.channels() == 1) gray = image;
        else if (!boxes.empty()) cvtColor(bgr, gray, COLOR_BGR2GRAY);
        std::vector<uchar> decoded(boxes.size(), 0), resolved(boxes.size(), 0);
        std::vector<detail::NeuralHit> classicHits, hits;
        if (params_.classicRefine)
            detail::classicRefine(gray, boxes,
                                  multiDict ? *classicMulti_ : *classicSingle_,
                                  *decoder_, params_, decoded, resolved, classicHits);

        std::vector<detail::Quad> quads;
        std::vector<int> boxIndices;
        if (supported)
            detail::cornerQuads(bgr, boxes, resolved, cornerNet_, params_, quads, boxIndices);

        for (size_t i = 0; i < quads.size(); ++i) {
            detail::NeuralHit h;
            if (decoder_->decode(gray, quads[i], params_, multiDict, h))
                detail::recordHit(h, boxIndices[i], boxes, decoded, hits);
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

        std::vector<detail::NeuralHit> kept;
        auto isDup = [&](const detail::NeuralHit& h) {
            for (const auto& k : kept)
                if (k.id == h.id && k.dictIndex == h.dictIndex &&
                    detail::iouQuad(k.quad, h.quad) > 0.3f)
                    return true;
            return false;
        };
        for (const auto& h : classicHits)
            if (!isDup(h)) kept.push_back(h);
        for (const auto& h : hits)
            if (!isDup(h)) kept.push_back(h);

        detail::resolveConflicts(gray, dictionaries_, params_, kept);

        if (params_.recoverSmallMarkers && supported &&
            (params_.smallMaxArea <= 0 || bgr.total() > size_t(params_.smallMaxArea))) {
            if (gray.empty()) cvtColor(bgr, gray, COLOR_BGR2GRAY);
            detail::recoverSmallMarkers(bgr, gray, detNet_, cornerNet_,
                                        multiDict ? *classicMulti_ : *classicSingle_, *decoder_,
                                        params_, multiDict, kept, boxes, decoded);
        }

        std::vector<std::vector<Point2f>> cornerVec;
        std::vector<int> idVec, dictVec;
        std::vector<float> confVec;
        cornerVec.reserve(kept.size());
        for (const auto& h : kept) {
            cornerVec.emplace_back(h.quad.begin(), h.quad.end());
            idVec.push_back(h.id);
            dictVec.push_back(h.dictIndex);
            confVec.push_back(h.confidence);
        }
        copyVector2Output(cornerVec, _corners);
        Mat(idVec).copyTo(_ids);
        if (_dictIndices.needed()) Mat(dictVec).copyTo(_dictIndices);
        if (_confidence.needed()) Mat(confVec).copyTo(_confidence);

        if (_rejected.needed()) {
            auto rej = detail::rejectedBoxes(boxes, decoded, image.size());
            copyVector2Output(rej, _rejected);
        }
    }

    dnn::Net detNet_, cornerNet_, decoderNet_;
    std::vector<Dictionary> dictionaries_;
    ArucoNNParams params_;
    Ptr<detail::NeuralDecoder> decoder_;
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
