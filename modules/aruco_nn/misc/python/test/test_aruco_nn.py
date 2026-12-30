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
        self.assertFalse(params.recoverSmallMarkers)
        params.recoverSmallMarkers = True
        self.assertTrue(params.recoverSmallMarkers)
        params.levelThresholds = [0.25, 0.5, 0.75]
        np.testing.assert_allclose(params.levelThresholds, [0.25, 0.5, 0.75])
        classic = cv.aruco.DetectorParameters()
        classic.markerBorderBits = 2
        params.detectorParams = classic
        self.assertEqual(params.detectorParams.markerBorderBits, 2)

    def model_paths(self):
        return [self.find_file('cv/dnn/onnx/models/' + name, required=False)
                for name in ('aruco_yunet_w32.onnx', 'aruco_corner_hm_int8.onnx',
                             'aruco_decoder_md64.onnx')]

    def test_recover_small(self):
        d4 = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        p = cv.aruco_nn.ArucoNNParams()
        p.smallFullSize = p.fullImageSize = p.extraImageSize = 0
        p.recoverSmallMarkers = True
        detector = cv.aruco_nn.ArucoDetectorYN.create(*self.model_paths(), d4, p)
        image = np.full((1024, 2050, 4), 255, dtype=np.uint8)[:, 1:-1]
        image[111:135, 123:147, :3] = cv.aruco.generateImageMarker(d4, 7, 24)[:, :, None]
        corners, ids, _ = detector.detectMarkers(image)
        self.assertEqual(ids.ravel().tolist(), [7])
        np.testing.assert_allclose(corners[0][0, 0], [123, 111], atol=2)
        p.recoverSmallMarkers = False
        detector.setParams(p)
        empty_corners, empty_ids, _ = detector.detectMarkers(image)
        self.assertEqual(len(empty_corners), 0)
        self.assertTrue(empty_ids is None or empty_ids.size == 0)

    def test_multi_dictionary(self):
        models = self.model_paths()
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
