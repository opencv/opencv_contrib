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
methods search only the first dictionary. The detector copies each codebook.
Editing the input or the result of `getDictionaries()` cannot change an
active detector. Apply updates explicitly with `setDictionaries()`.

In Java, both `Dictionary` and `List<Dictionary>` are accepted by
`ArucoDetectorYN.create`. The classes `Dictionary` and `DetectorParameters`
come from `org.opencv.objdetect`. To change the classic parameters, modify
the value returned by `getDetectorParameters()` and pass it back with
`setDetectorParameters()`.

The neural path samples a one-cell border and binary grids of sizes 4 through
7. The decoder ranks these four grid sizes and compares sampled cells against
rotated codewords. It searches the top three sizes at the normal Hamming
threshold. Low contrast can put a valid large grid in last place. If that
grid is 6x6 or 7x7, the decoder also checks it at half the threshold (up to
two or three bit errors respectively at the default setting).
The best normalized Hamming distance must be unique across dictionaries, IDs
and rotations. The dictionary's `maxCorrectionBits` is an upper bound, even if
`decodeHammingGate` permits more corrections. The 4x4 and 5x5 grids require
exact bits by default. The adaptive threshold keeps the darkest part of each
patch black, including flat areas where a local mean minus a constant would
turn black cells white. A 4x4 match also needs a consistent black border and
agreement inside the data cells in the same threshold image that produced
the match. Each cell gets nine samples. A stable cell agrees with the
decoded bit at seven or more samples. The primary path needs 13 of the
16 cells to be stable if every edge in the input image is at least
48 pixels long, and 11 otherwise. Both cases require at least 120 of
144 samples to agree. This reduces accidental matches on textures.

When a dark line next to a marker shifts one edge outwards, the cell
centers can still give the exact code while the interior samples fail.
In this case the primary path can retry the same code with one edge
moved inwards by half a cell. It adjusts the corners only if one edge
uniquely restores all 16 stable cells, exact centers and a complete dark
border. This check reuses the threshold image and runs no additional
network inference.

For binary grids of size 4 through 7, both paths suppress an ID when
the same dictionary contains its exact pattern at another ID or rotation.
This includes rotationally symmetric patterns such as ID 1023 in
`DICT_ARUCO_ORIGINAL`. Other IDs in that dictionary remain usable.
Prefer a single dictionary when several share the same printed codes.

Only the classic path interprets cell-ratio dictionaries and grids outside
4x4 through 7x7. Keep `classicRefine` enabled for these dictionaries. When
disabled, a nonempty detection call that searches such a dictionary raises
an error. Mixed dictionaries keep their original indices.

Conflicting IDs or dictionary indices with polygon IoU of at least 0.5 are
compared against their rectified image patches. Equal evidence rejects both.
The confidence values from the two paths have different meanings. A neural hit reports one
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
