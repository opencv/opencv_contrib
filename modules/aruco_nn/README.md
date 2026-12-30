# Neural ArUco detector (`cv::aruco_nn`)

`ArucoDetectorYN` uses YuNet proposals, a 64x64 corner heatmap model and a
decoder that searches only the supplied dictionaries. By default, the classic
ArUco detector also runs on the proposed regions. Classic corners take priority
when the two paths find overlapping markers with the same dictionary and ID.
The module leaves the classic detector and the process thread count unchanged.

## Build and models

Use matching OpenCV and opencv_contrib 5.x sources. The module requires
`core`, `geometry`, `imgproc`, `objdetect` and `dnn`. To build the sample
and download its models, configure OpenCV with these options.

```sh
cmake -S opencv -B build -DOPENCV_EXTRA_MODULES_PATH="$PWD/opencv_contrib/modules" \
  -DBUILD_EXAMPLES=ON -DOPENCV_ARUCO_NN_DOWNLOAD_MODELS=ON
cmake --build build --config Release --target example_aruco_nn_detect_aruco_yn
```

Model downloads are disabled by default. When enabled, `ocv_download` checks
the file hashes and places the models in `build/downloads/aruco_nn`. To use
mirrors, set `OPENCV_ARUCO_NN_DETECTOR_URL`, `OPENCV_ARUCO_NN_CORNER_URL`
or `OPENCV_ARUCO_NN_DECODER_URL` in CMake or the environment. Each value
must be a complete URL to the corresponding file.

| Stage | File | Size |
|---|---|---:|
| Proposal | `aruco_yunet_w32.onnx` | 122,747 B |
| Corners | `aruco_corner_hm_int8.onnx` | 656,965 B |
| Decoder | `aruco_decoder_md64.onnx` | 1,040,106 B |

## Usage

```cpp
#include <opencv2/aruco_nn.hpp>

void detect(const cv::Mat& image, const cv::String& modelDir)
{
    auto detector = cv::aruco_nn::ArucoDetectorYN::create(
        modelDir + "/aruco_yunet_w32.onnx", modelDir + "/aruco_corner_hm_int8.onnx",
        modelDir + "/aruco_decoder_md64.onnx",
        cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50));
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    detector->detectMarkers(image, corners, ids);
}
```

```python
from pathlib import Path
import cv2 as cv

models = Path("build/downloads/aruco_nn")
params = cv.aruco_nn.ArucoNNParams()
detector = cv.aruco_nn.ArucoDetectorYN.create(
    str(models / "aruco_yunet_w32.onnx"), str(models / "aruco_corner_hm_int8.onnx"),
    str(models / "aruco_decoder_md64.onnx"),
    cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50), params)
corners, ids, rejected = detector.detectMarkers(cv.imread("markers.png"))
```

Reuse a detector across frames. Use a separate instance for each concurrent
worker. Input can be 8-bit gray, BGR or BGRA. The first corner is the marker's
canonical top-left after decoding its rotation. Use `detectMarkersMultiDict`
to search all dictionaries and obtain dictionary indices. The other detection
methods search only the first dictionary.

The neural path samples a one-cell border and binary grids of sizes 4 through
7. It ranks grid sizes with the network and searches the top three sizes
among those four, then compares sampled cells against rotated codewords.
An exact bit match is required for 4x4 and 5x5 by default. The confidence
values from the two paths have different meanings. A neural hit reports one
minus normalized Hamming distance. A classic hit reports the proposal score.

- Set `classicRefine=false` to use only the neural path.
- With classic refinement enabled, `skipResolvedProposals=true` skips neural
  decoding when a crop contains a single accepted classic detection and its
  bounding box has IoU greater than 0.5 with the proposal. This can suppress
  conflicting neural IDs. The default is false.
- The corner model uses dynamic quantization. Mixed batches retain all crops
  so the quantization range stays the same. Only fully resolved batches skip
  corner inference.

### Small markers in large images

Set `params.recoverSmallMarkers = true` in C++ or
`params.recoverSmallMarkers = True` in Python before creating the detector.
The sample accepts `--recover-small`. The option is off by default. It applies
when the image has more than `smallMaxArea` pixels (2,000,000 by default).
A nonpositive limit allows the extra search at any resolution.

Downscaling a full frame can leave too few pixels per cell to find a marker.
The extra search ranks local contrast patterns in the original image and
packs up to 16 crops of 96x96 pixels into one more YuNet input. Only proposal
detection runs on that mosaic. Corners and grid samples use the original
image. These small candidates use a direct check against all configured
grid sizes, with a dark border, a unique best dictionary, ID and rotation,
and extra cell checks for 4x4 codes. They do not require another model.

The search appends non-overlapping detections after the primary results.
It adds work on large frames, can miss markers in crowded images and may
introduce false positives, especially with large 4x4 dictionaries. Check
the trade-off on representative images before enabling it.

## Verification

Set `OPENCV_TEST_DATA_PATH` to the `testdata` directory in an opencv_extra
checkout containing the three files under `cv/dnn/onnx/models/`. The build
downloads and the test data are separate. Run `opencv_test_aruco_nn` and
`opencv_perf_aruco_nn`. Check for skipped tests if the models are missing.
The perf suite exercises both settings of `skipResolvedProposals` on 1080p
and 4K canvases and both settings of `recoverSmallMarkers` on a 4K canvas
with mixed marker sizes. For a headless sample run, pass `--no-display` along with
`--image=...`, `--detector-model=...`, `--corner-model=...` and
`--decoder-model=...`.

## Licensing

Weights are trained on Isaac Sim renders (ours; NVIDIA assets used for rendering
only), quick2d renders (ours; COCO/WIDER backgrounds, not redistributed), the
FlyingArUco v2 train split (CC-BY-4.0, DOI 10.5281/zenodo.14053985; attribution
required) and synthetic mixed-distractor scenes (ours). No GPL/AGPL code or data
is used. See LICENSE.
