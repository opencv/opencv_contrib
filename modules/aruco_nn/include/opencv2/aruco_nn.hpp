// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_ARUCO_NN_HPP
#define OPENCV_ARUCO_NN_HPP

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <opencv2/objdetect/aruco_dictionary.hpp>

namespace cv {
namespace aruco_nn {

using cv::aruco::DetectorParameters;
using cv::aruco::Dictionary;

/** @brief Parameters of the neural ArUco pipeline.

YuNet proposes regions for the optional classic detector and the neural corner
and decoding stages. Classic detections take precedence over overlapping neural
detections with the same dictionary and id. The decoder size head always uses a
64x64 warp. decodeCrop controls only single-arm bit sampling.
 */
struct CV_EXPORTS_W_SIMPLE ArucoNNParams
{
    CV_PROP_RW float scoreThreshold;          //!< minimum full/extra score in addition to per-stride gates (default 0.03)
    CV_PROP_RW std::vector<float> levelThresholds; //!< per-stride score gates (default {0.1, 0.3, 0.3})
    CV_PROP_RW float nmsThreshold;            //!< proposal NMS threshold (default 0.45)
    CV_PROP_RW int fullImageSize;             //!< long side of the full detection pass (default 1280)
    CV_PROP_RW int smallFullSize;             //!< long side for images with area <= smallMaxArea (default 960)
    CV_PROP_RW int smallMaxArea;              //!< area threshold for smallFullSize (default 2 MP)
    CV_PROP_RW int extraImageSize;            //!< extra low-contrast pass long side, 0 disables (default 400)
    CV_PROP_RW int tileImageSize;             //!< tile long side, 0 disables tiling (default 0)
    CV_PROP_RW float tileScoreThreshold;      //!< minimum tile score in addition to per-stride gates (default 0.01)
    CV_PROP_RW std::vector<float> tileLevelThresholds; //!< per-stride tile gates (default {0.05, 0.1, 0.1})
    CV_PROP_RW float tileOverlap;             //!< tile overlap ratio (default 0.2)
    CV_PROP_RW int cornerFastMinBoxes;        //!< use peak corners when the frame has at least this many boxes (default 1)
    CV_PROP_RW float decodeHammingGate;       //!< normalized Hamming gate, also limited by maxCorrectionBits (default 0.15)
    CV_PROP_RW int decodeCrop;                //!< single-arm bit sampling size (default 32), ignored in dual mode
    CV_PROP_RW float decodeBorderMin;         //!< additional dark border ratio gate, 0 disables this gate (default 0)
    CV_PROP_RW bool decodeDual;               //!< sample 64x64 Otsu and 32x32 adaptive bits (default true)
    CV_PROP_RW bool exactBitsForSmall;        //!< sizes 4 and 5 require exact bits (default true)
    CV_PROP_RW bool classicRefine;            //!< merge classic ROI detections and corners (default true)
    /** With classicRefine, skip neural decoding for proposals with a single
     * classic detection whose bounding-box IoU exceeds 0.5. Skip corner inference
     * only for fully resolved batches. This may suppress a conflicting neural
     * detection. Disabled by default. */
    CV_PROP_RW bool skipResolvedProposals;
    CV_PROP_RW double classicRoiExpand;       //!< classic ROI expansion per side (default 0.25)
    CV_PROP_RW float classicAssoc;            //!< classic/neural association radius in marker sides (default 0.35)
    /** Search for small markers at source resolution when the image area
     * exceeds smallMaxArea. A nonpositive smallMaxArea allows any image size.
     * Up to 16 crops of 96x96 pixels share one extra proposal pass. Accepted
     * markers are appended after the original results. This can increase
     * runtime and false positives. Disabled by default. */
    CV_PROP_RW bool recoverSmallMarkers;
    CV_PROP_RW cv::aruco::DetectorParameters detectorParams; //!< base classic parameters used by classicRefine

    CV_WRAP ArucoNNParams();
};

/** @brief Neural ArUco marker detector (YuNet proposals + neural corners/decoder).

The detector localizes markers with a small single-class YuNet model, refines the
four corners with a 64x64 heatmap regressor and decodes ids with a closed-set
neural decoder restricted to the caller-declared dictionaries. An optional classic
`cv::aruco::ArucoDetector` pass over the same proposal ROIs (classicRefine, default
on) supplies classic corners and a second decoding opinion. Overlapping detections
of the same dictionary and ID prefer the classic corners. Conflicting IDs or
dictionary indices at polygon IoU >= 0.5 are checked against the image. An
unresolved tie discards both detections.

The neural path uses binary dictionaries with payload sizes 4 through 7 and
a one-cell black border. Other dictionaries require classicRefine. A nonempty
detection call with classicRefine disabled raises an error if any dictionary
searched by that call is unsupported. The supplied indices are preserved.

For 4x4 through 7x7 binary dictionaries, both paths reject IDs with an
identical pattern at another ID or rotation in the same dictionary.
A neural match must be unique across dictionaries, IDs and rotations at the
best normalized Hamming distance and within the dictionary's correction limit.
The primary decoder applies decodeHammingGate to the top three predicted grid
sizes. It also considers a last-ranked 6x6 or 7x7 grid at half that threshold.
A 4x4 candidate also needs consistent border and payload samples. The primary
path requires more stable cells when all four edges span at least 48 pixels.
For an exact 4x4 code with weak cell support it can move a single edge inwards
by half a cell if only that edge restores a consistent grid and dark border.

@note The class does not change the global thread count of the process. Frame-level
parallelism is left to the caller, and `cv::dnn` uses the current OpenCV thread
count.
 */
class CV_EXPORTS_W ArucoDetectorYN : public Algorithm
{
public:
    /** @brief Creates the pipeline.
     * @param detectorModel path to the YuNet proposal ONNX model
     * @param cornerModel path to the 64x64 heatmap corner ONNX model
     * @param decoderModel path to the closed-set decoder ONNX model
     * @param dictionary dictionary whitelist (single dictionary)
     * @param params pipeline parameters
     */
    CV_WRAP static Ptr<ArucoDetectorYN> create(CV_WRAP_FILE_PATH const String& detectorModel,
                                               CV_WRAP_FILE_PATH const String& cornerModel,
                                               CV_WRAP_FILE_PATH const String& decoderModel,
                                               const cv::aruco::Dictionary& dictionary,
                                               const ArucoNNParams& params = ArucoNNParams());

    /** @overload */
    CV_WRAP static Ptr<ArucoDetectorYN> create(CV_WRAP_FILE_PATH const String& detectorModel,
                                               CV_WRAP_FILE_PATH const String& cornerModel,
                                               CV_WRAP_FILE_PATH const String& decoderModel,
                                               const std::vector<cv::aruco::Dictionary>& dictionaries,
                                               const ArucoNNParams& params = ArucoNNParams());

    /** @brief Detects markers using the first configured dictionary.
     *
     * @param image input image (CV_8UC1, CV_8UC3 or CV_8UC4)
     * @param corners detected marker corners (N x 4, CV_32FC2), clockwise from the marker's canonical top-left corner
     * @param ids detected marker ids (N x 1, CV_32SC1)
     * @param rejectedImgPoints proposal boxes without a successful decode before deduplication, plus border boxes
     */
    CV_WRAP virtual void detectMarkers(InputArray image, OutputArrayOfArrays corners,
                                       OutputArray ids,
                                       OutputArrayOfArrays rejectedImgPoints = noArray()) = 0;

    /** @brief Detects markers across all configured dictionaries.
     * @param dictIndices dictionary index for every detected marker
     */
    CV_WRAP virtual void detectMarkersMultiDict(InputArray image, OutputArrayOfArrays corners,
                                                OutputArray ids,
                                                OutputArrayOfArrays rejectedImgPoints = noArray(),
                                                OutputArray dictIndices = noArray()) = 0;

    /** @brief Detects markers and reports a confidence in [0, 1].
     *
     * Neural decodes report `1 - normalized Hamming distance`; markers that came
     * from classicRefine report the score of their source proposal, including
     * when the marker center lies just outside that proposal.
     */
    CV_WRAP virtual void detectMarkersWithConfidence(InputArray image,
                                                    OutputArrayOfArrays corners,
                                                    OutputArray ids,
                                                    OutputArray markersConfidence,
                                                    OutputArrayOfArrays rejectedImgPoints = noArray()) = 0;

    /** @brief Returns independent copies. Use setDictionaries() to apply changes. */
    CV_WRAP virtual std::vector<cv::aruco::Dictionary> getDictionaries() const = 0;

    /** @brief Copies the dictionaries and rebuilds the codebook. Empty input throws. */
    CV_WRAP virtual void setDictionaries(const std::vector<cv::aruco::Dictionary>& dictionaries) = 0;

    CV_WRAP virtual const cv::aruco::DetectorParameters& getDetectorParameters() const = 0;
    CV_WRAP virtual void setDetectorParameters(const cv::aruco::DetectorParameters& detectorParameters) = 0;

    CV_WRAP virtual ArucoNNParams getParams() const = 0;
    CV_WRAP virtual void setParams(const ArucoNNParams& params) = 0;
};

//! @}

}  // namespace aruco_nn
}  // namespace cv

#endif
