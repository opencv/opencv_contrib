// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <iostream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/aruco_nn.hpp>

using namespace cv;
using namespace cv::aruco;
using namespace cv::aruco_nn;

static PredefinedDictionaryType dictByName(const String& name)
{
    if (name == "DICT_4X4_50") return DICT_4X4_50;
    if (name == "DICT_5X5_50") return DICT_5X5_50;
    if (name == "DICT_6X6_250") return DICT_6X6_250;
    if (name == "DICT_7X7_50") return DICT_7X7_50;
    if (name == "DICT_ARUCO_MIP_36H12" || name == "DICT_ARUCO_MIP_36h12") return DICT_ARUCO_MIP_36h12;
    CV_Error(Error::StsBadArg, "unsupported dictionary: " + name);
}

int main(int argc, char** argv)
{
    const String keys =
        "{help h usage ? |      | print this message }"
        "{detector-model |      | path to the YuNet proposal ONNX model }"
        "{corner-model   |      | path to the 64x64 corner ONNX model }"
        "{decoder-model  |      | path to the closed-set decoder ONNX model }"
        "{image          |      | path to the input image }"
        "{recover-small  |      | look for small markers in large images at source resolution }"
        "{no-display     |      | print detections without opening a window }"
        "{dictionary     |DICT_4X4_50| marker dictionary }";

    CommandLineParser parser(argc, argv, keys);
    parser.about("Neural ArUco pipeline sample (YuNet proposals + neural corners/decoder)");
    if (parser.has("help") || !parser.has("detector-model") ||
        !parser.has("corner-model") || !parser.has("decoder-model") ||
        !parser.has("image")) {
        parser.printMessage();
        return 0;
    }

    const String detectorModel = parser.get<String>("detector-model");
    const String cornerModel = parser.get<String>("corner-model");
    const String decoderModel = parser.get<String>("decoder-model");
    const String imagePath = parser.get<String>("image");
    const String dictName = parser.get<String>("dictionary");

    Mat image = imread(imagePath);
    if (image.empty()) {
        std::cerr << "Cannot read image: " << imagePath << std::endl;
        return 2;
    }

    //! [detect_aruco_yn]
    ArucoNNParams params;
    params.recoverSmallMarkers = parser.has("recover-small");
    Ptr<cv::aruco_nn::ArucoDetectorYN> detector = cv::aruco_nn::ArucoDetectorYN::create(
        detectorModel, cornerModel, decoderModel,
        getPredefinedDictionary(dictByName(dictName)), params);

    std::vector<std::vector<Point2f>> corners;
    std::vector<int> ids;
    detector->detectMarkers(image, corners, ids);
    //! [detect_aruco_yn]

    std::cout << "detected " << ids.size() << " markers" << std::endl;
    if (parser.has("no-display")) {
        for (size_t i = 0; i < ids.size(); ++i)
            std::cout << "id " << ids[i] << " " << Mat(corners[i]) << std::endl;
        return 0;
    }
    drawDetectedMarkers(image, corners, ids);
    imshow("ArucoDetectorYN", image);
    waitKey();
    return 0;
}
