# Neural ArUco pipeline (`cv::aruco_nn`)

An optional all-neural ArUco pipeline: a small YuNet model proposes marker
boxes, a 64x64 heatmap regressor refines the four corners, and a closed-set
neural decoder produces ids restricted to the caller-declared dictionaries. An
optional classic `cv::aruco::ArucoDetector` pass over the same proposal ROIs
(`classicRefine`, default on) merges classic detections and exact classic
corners back in. The classic `cv::aruco` module and its defaults are untouched.

## Models (all downloaded by CMake `ocv_download`)

| Stage | File | Size |
|---|---|---:|
| proposal | `aruco_yunet_w32.onnx` | 122,747 B |
| corners | `aruco_corner_hm_int8.onnx` | 656,965 B |
| decoder | `aruco_decoder_md64.onnx` | 1,040,106 B |

`OPENCV_ARUCO_NN_DETECTOR_URL`, `OPENCV_ARUCO_NN_CORNER_URL` and
`OPENCV_ARUCO_NN_DECODER_URL` (cmake or env) point to mirrors; tests use the
copies in `opencv_extra` test data (`cv/dnn/onnx/models/`).

## Measured (100 images per set, 8 threads, `cv::dnn` CPU, classicRefine on)

| Set | Hit (id + mean corner error <= 10 px) | Extra/img | p50 |
|---|---:|---:|---:|
| Liu4K (4618x3464) | 0.829 | 0.15 | 54.2 ms |
| G+ArUco held-out (3840x2160) | 1.000 | 0.00 | 24.9 ms |
| FlyingArUco v2 test (640x360) | 0.948 | 0.01 | 21.7 ms |

Latency scales with the OpenCV thread count (~3x from 1 to 8 threads); on one or
two threads the classic detector is faster.

## Usage

```cpp
auto detector = cv::aruco_nn::ArucoDetectorYN::create(
    "aruco_yunet_w32.onnx", "aruco_corner_hm_int8.onnx",
    "aruco_decoder_md64.onnx",
    cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50));
detector->detectMarkers(image, corners, ids);
```

## Licensing

Weights are trained on Isaac Sim renders (ours; NVIDIA assets used for rendering
only), quick2d renders (ours; COCO/WIDER backgrounds, not redistributed), the
FlyingArUco v2 train split (CC-BY-4.0, DOI 10.5281/zenodo.14053985; attribution
required) and synthetic mixed-distractor scenes (ours). No GPL/AGPL code or data
is used. See LICENSE.
