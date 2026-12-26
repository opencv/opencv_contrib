import os
import shutil
import tempfile

import cv2 as cv
import numpy as np

from tests_common import NewOpenCVTests


class ArucoNNTests(NewOpenCVTests):
    def test_params(self):
        params = cv.aruco_nn.ArucoNNParams()
        self.assertTrue(params.classicRefine)
        self.assertFalse(params.skipResolvedProposals)
        params.levelThresholds = [0.25, 0.5, 0.75]
        np.testing.assert_allclose(params.levelThresholds, [0.25, 0.5, 0.75])
        classic = cv.aruco.DetectorParameters()
        classic.markerBorderBits = 2
        params.detectorParams = classic
        self.assertEqual(params.detectorParams.markerBorderBits, 2)

    def test_multi_dictionary(self):
        models = [self.find_file('cv/dnn/onnx/models/' + name, required=False)
                  for name in ('aruco_yunet_w32.onnx', 'aruco_corner_hm_int8.onnx',
                               'aruco_decoder_md64.onnx')]
        d4 = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        d5 = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_50)
        with tempfile.TemporaryDirectory() as directory:
            models[2] = shutil.copyfile(models[2], os.path.join(directory, 'decoder.onnx'))
            detector = cv.aruco_nn.ArucoDetectorYN.create(*models, [d5, d4])
        # setDictionaries must work even if the original ONNX file is gone.
        image = np.full((400, 600), 255, dtype=np.uint8)
        image[100:240, 100:240] = cv.aruco.generateImageMarker(d4, 7, 140)
        corners, ids, _, indices = detector.detectMarkersMultiDict(image)
        self.assertEqual(ids.ravel().tolist(), [7])
        self.assertEqual(indices.ravel().tolist(), [1])
        self.assertEqual(corners[0].shape, (1, 4, 2))
        detector.setDictionaries([d4])
        self.assertEqual(detector.getDictionaries()[0].markerSize, 4)
        self.assertEqual(detector.detectMarkers(image)[1].ravel().tolist(), [7])


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
